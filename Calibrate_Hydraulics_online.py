#!/usr/bin/env python
"""
Calibrate_Hydraulics_online.py
==============================
Real-time calibration dashboard for Delft3D FM hydraulics of the Mississippi River.
Runs in a Delft3D FM simulation folder and updates every 5 minutes.
"""

from __future__ import annotations

import datetime
import glob
import logging
import math
import os
import re
import sys
import time
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
import netCDF4 as nc
import requests
import dataretrieval.nwis as nwis

# Suppress warnings
warnings.filterwarnings("ignore")

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s -- %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("online_calibration")

# Constants
CMS_TO_CFS = 35.314667
M_TO_FT = 3.28084

# Premium Dark Slate Theme Constants
BG_FIG = "#0d0f12"         # Deep navy slate
BG_AXES = "#13171e"        # Charcoal slate
COLOR_SPINE = "#2a3547"    # Slate border
COLOR_GRID = "#2a3547"     # Gridlines
COLOR_TEXT = "#e2e8f0"     # Off-white
COLOR_MUTED = "#94a3b8"    # Slate gray
COLOR_SIM = "#00d2ff"      # Neon cyan (Model / Sim)
COLOR_OBS = "#ff5e62"      # Neon coral (Observed / Rating Curve)
COLOR_ACCENT = "#ff8c00"   # Neon orange (Accent)

# Stage Gage Configuration (rivergages.com)
STAGE_GAGES = {
    "Carrolton": {
        "rivergages_site": "01300",
        "variable": "HG",
        "datum_adj_ft": -0.96,  # Carrollton -> NAVD88
        "label": "Carrollton",
    },
    "Empire": {
        "rivergages_site": "01440",
        "variable": "HG",
        "datum_adj_ft": -0.12,  # Empire -> NAVD88
        "label": "Empire",
    },
    "Southwest Pass East Jetty": {
        "rivergages_site": "01670",
        "variable": "HG",
        "datum_adj_ft": -1.23,  # SW Pass East Jetty -> NAVD88
        "label": "SW Pass East Jetty",
    },
}

# ---------------------------------------------------------------------------
# File Discovery & MDU Parsing
# ---------------------------------------------------------------------------

def select_mdu_file() -> Path:
    """Prompt the user to select the MDU file using a GUI or console fallback."""
    logger.info("Prompting user to select MDU file...")
    try:
        import tkinter as tk
        from tkinter import filedialog
        
        root = tk.Tk()
        root.withdraw()  # Hide main window
        root.lift()
        root.attributes("-topmost", True)
        
        mdu_path_str = filedialog.askopenfilename(
            title="Select Delft3D FM MDU File (*.mdu)",
            filetypes=[("Delft3D MDU Files", "*.mdu"), ("All Files", "*.*")]
        )
        root.destroy()
        
        if mdu_path_str:
            return Path(mdu_path_str)
    except Exception as e:
        logger.warning("Could not launch file selection GUI: %s. Falling back to console.", e)
        
    print("\nPlease enter the path to the Delft3D FM MDU file manually:")
    mdu_path_str = input("MDU file path: ").strip()
    if not mdu_path_str:
        logger.error("No file entered. Exiting.")
        sys.exit(1)
    return Path(mdu_path_str)

def resolve_simulation_files(mdu_path: Path) -> tuple[Path, Path]:
    """
    Resolve the simulation folder, base MDU prefix, and path to the history NetCDF file.
    Always uses the 'output' folder inside the simulation folder.
    """
    sim_folder = mdu_path.parent.resolve()
    output_folder = sim_folder / "output"
    
    mdu_name = mdu_path.name
    # Check if MDU name has a parallel partition suffix like FlowFM_0003.mdu (four numbers)
    match = re.search(r'^(.+)_(\d{4})\.mdu$', mdu_name, re.IGNORECASE)
    
    if match:
        base_prefix = match.group(1)
        partition = match.group(2)
        logger.info("Detected parallelized MDU file (selected partition %s). Base prefix: %s", partition, base_prefix)
        
        # Parallel simulations put results in the output folder.
        # Partition 0 contains the global cross-sections and stations.
        his_filename = f"{base_prefix}_0000_his.nc"
        his_path = output_folder / his_filename
        
        if not his_path.exists():
            # Fallback: check if there's a non-partitioned his.nc
            fallback_path = output_folder / f"{base_prefix}_his.nc"
            if fallback_path.exists():
                logger.info("Target %s not found, falling back to %s", his_path.name, fallback_path.name)
                his_path = fallback_path
    else:
        # Sequential MDU name (e.g. FlowFM.mdu)
        base_prefix = mdu_path.stem
        logger.info("Detected sequential MDU file. Base prefix: %s", base_prefix)
        
        his_filename = f"{base_prefix}_his.nc"
        his_path = output_folder / his_filename
        
        if not his_path.exists():
            # Fallback: check if partition 0 exists instead
            fallback_path = output_folder / f"{base_prefix}_0000_his.nc"
            if fallback_path.exists():
                logger.info("Target %s not found, falling back to %s", his_path.name, fallback_path.name)
                his_path = fallback_path
                
    return mdu_path, his_path

def find_simulation_files(start_dir: Path) -> tuple[Path | None, Path | None]:
    """Scan directory tree for MDU and resolve simulation files."""
    mdu_file = None
    
    # 1. Search for MDU file
    for folder in [start_dir, start_dir.parent]:
        if not folder.exists():
            continue
        mdu_files = list(folder.glob("*.mdu"))
        for mf in mdu_files:
            # Prefer non-partitioned MDU
            if not re.search(r'_\d{4}\.mdu$', mf.name):
                mdu_file = mf
                break
        if mdu_file is None and mdu_files:
            mdu_file = mdu_files[0]
            break
            
    if mdu_file:
        return resolve_simulation_files(mdu_file)
    return None, None

def parse_mdu_info(mdu_path: Path) -> dict:
    """Parse calendar period and reference dates from MDU file."""
    info = {
        'ref_date': None,
        'start_datetime': None,
        'stop_datetime': None,
        't_start': None,
        't_stop': None,
        't_unit': 'S'
    }
    
    with open(mdu_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or line.startswith(';'):
                continue
            parts = line.split('=')
            if len(parts) < 2:
                continue
            key = parts[0].strip()
            val = parts[1].split('#')[0].split(';')[0].strip()
            
            if key == 'RefDate':
                info['ref_date'] = datetime.datetime.strptime(val, '%Y%m%d')
            elif key == 'StartDateTime':
                info['start_datetime'] = datetime.datetime.strptime(val, '%Y%m%d%H%M%S')
            elif key == 'StopDateTime':
                info['stop_datetime'] = datetime.datetime.strptime(val, '%Y%m%d%H%M%S')
            elif key == 'tStart':
                info['t_start'] = float(val)
            elif key == 'tStop':
                info['t_stop'] = float(val)
            elif key == 'tUnit':
                info['t_unit'] = val.upper()
                
    # Calculate start/stop times relative to reference date if datetimes aren't explicit
    if info['ref_date'] is not None:
        unit_mult = 1.0
        if info['t_unit'] == 'D':
            unit_mult = 86400.0
        elif info['t_unit'] == 'H':
            unit_mult = 3600.0
        elif info['t_unit'] == 'M':
            unit_mult = 60.0
            
        if info['start_datetime'] is None and info['t_start'] is not None:
            info['start_datetime'] = info['ref_date'] + datetime.timedelta(seconds=info['t_start'] * unit_mult)
        if info['stop_datetime'] is None and info['t_stop'] is not None:
            info['stop_datetime'] = info['ref_date'] + datetime.timedelta(seconds=info['t_stop'] * unit_mult)
            
    return info

# ---------------------------------------------------------------------------
# Safe NetCDF Reading (Locked File Tolerance)
# ---------------------------------------------------------------------------

def open_netcdf_safe(file_path: Path, max_retries: int = 3, delay: float = 5.0) -> nc.Dataset:
    """Safely open NetCDF file that might currently be written by FlowFM simulation."""
    for attempt in range(1, max_retries + 1):
        try:
            return nc.Dataset(str(file_path), "r")
        except (OSError, PermissionError) as e:
            logger.warning("Attempt %d/%d: File %s is locked: %s. Retrying in %.1f s...",
                           attempt, max_retries, file_path.name, e, delay)
            time.sleep(delay)
    return nc.Dataset(str(file_path), "r")

# ---------------------------------------------------------------------------
# RiverGages.com API Client
# ---------------------------------------------------------------------------

def fetch_rivergages_stage(site_code: str, variable: str,
                           start_dt: str, end_dt: str,
                           datum_adj_ft: float = 0.0) -> pd.DataFrame | None:
    """Fetch hourly stage from rivergages.com and adjust datum."""
    base_url = "https://rivergages.mvr.usace.army.mil/watercontrol/webservices/rest/webserviceWaterML.cfc"
    params = {
        'method': 'RGWML',
        'meth': 'GetValues',
        'site': site_code,
        'location': site_code,
        'variable': variable,
        'beginDate': start_dt,
        'endDate': end_dt,
        'authtoken': 'RiverGages',
        'authToken': 'RiverGages',
    }
    
    try:
        resp = requests.get(base_url, params=params, timeout=30)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        
        rows = []
        for elem in root.iter():
            if 'dateTime' in elem.attrib and elem.text is not None:
                try:
                    val = float(elem.text)
                    rows.append([elem.attrib['dateTime'], val])
                except (ValueError, TypeError):
                    continue
        
        if not rows:
            return None
            
        df = pd.DataFrame(rows, columns=['DateTime', 'Stage_raw_ft'])
        df['DateTime'] = pd.to_datetime(df['DateTime'])
        df['Stage_ft_NAVD88'] = df['Stage_raw_ft'] + datum_adj_ft
        df = df.drop(columns=['Stage_raw_ft']).sort_values('DateTime').reset_index(drop=True)
        return df
    except Exception as e:
        logger.error("Failed to fetch stage from rivergages.com for site %s: %s", site_code, e)
        return None

# ---------------------------------------------------------------------------
# Fuzzy Name Matching
# ---------------------------------------------------------------------------

def match_pass_names(canonical_passes: list[str], his_names: list[str]) -> dict[str, str | None]:
    """Map canonical pass names to history file cross-sections using overrides and fuzzy matching."""
    import difflib
    
    overrides = {
        "baptiste collette": ["babcol", "baptiste collette"],
        "fort saint phillips": ["fsp", "fort saint phillips"],
        "west bay": ["wb", "west bay"],
        "southwest pass": ["swpupper", "swp upper", "swp lower"],
        "ostrica lock": ["ostrics", "ostrica"],
        "neptune": ["neptune"],
        "cubits gap": ["cubits", "cubits gap"],
        "mardi gras pass": ["mardi gras pass", "mgp", "mardi gras"],
    }
    
    mapping = {}
    for cap_pass in canonical_passes:
        p_lower = cap_pass.lower().strip()
        matched_name = None
        
        # 1. Check manual overrides
        is_override = False
        if p_lower in overrides:
            is_override = True
            for o in overrides[p_lower]:
                for hn in his_names:
                    if hn.lower() == o:
                        matched_name = hn
                        break
                if matched_name:
                    break
        
        # 2. Try fuzzy matching
        if not matched_name and not is_override:
            clean_p = p_lower.replace(" lock", "").replace(" gap", "").replace(" pass", "").strip()
            matches = difflib.get_close_matches(clean_p, [h.lower() for h in his_names], n=1, cutoff=0.4)
            if matches:
                matched_lower = matches[0]
                for hn in his_names:
                    if hn.lower() == matched_lower:
                        matched_name = hn
                        break
                        
        # 3. Fallback: simple substring
        if not matched_name and not is_override:
            for hn in his_names:
                hn_lower = hn.lower()
                if clean_p in hn_lower or hn_lower in clean_p:
                    matched_name = hn
                    break
                    
        mapping[cap_pass] = matched_name
    return mapping

# ---------------------------------------------------------------------------
# Statistics Helper
# ---------------------------------------------------------------------------

def calculate_metrics(obs: np.ndarray, sim: np.ndarray) -> dict[str, float]:
    """Compute R2, RMSE, Mean Bias, and Nash-Sutcliffe Efficiency (NSE)."""
    mask = np.isfinite(obs) & np.isfinite(sim)
    obs = obs[mask]
    sim = sim[mask]
    
    if len(obs) < 2:
        return {"R2": np.nan, "RMSE": np.nan, "Bias": np.nan, "NSE": np.nan, "N": len(obs)}
        
    mean_obs = np.mean(obs)
    ss_tot = np.sum((obs - mean_obs)**2)
    ss_res = np.sum((obs - sim)**2)
    
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else np.nan
    rmse = np.sqrt(np.mean((obs - sim)**2))
    bias = np.mean(sim - obs)
    nse = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else np.nan
    
    return {
        "R2": r2,
        "RMSE": rmse,
        "Bias": bias,
        "NSE": nse,
        "N": len(obs)
    }

def get_fsp_logarithmic_curve(x: np.ndarray, script_dir: Path) -> np.ndarray:
    """Predict Fort Saint Phillips discharge using the logarithmic rating curve."""
    log_curve_path = script_dir / "fort_saint_phillips_logarithmic_rating.txt"
    a_log, b_log = 48912.71297824471, -563862.0999211591 # defaults
    if log_curve_path.exists():
        try:
            with open(log_curve_path, "r") as f:
                for line in f:
                    if line.startswith("coeff_a:"):
                        a_log = float(line.split(":")[1].strip())
                    elif line.startswith("coeff_b:"):
                        b_log = float(line.split(":")[1].strip())
        except Exception as e:
            logger.error("Failed to parse log rating file: %s", e)
    return np.maximum(0.0, a_log * np.log(np.maximum(1e-6, x)) + b_log)

# ---------------------------------------------------------------------------
# Main Routine
# ---------------------------------------------------------------------------

def main():
    logger.info("=== Delft3D FM Online Calibration Monitor ===")
    
    # 1. Parse arguments and check for options
    once_mode = False
    args = sys.argv[1:]
    if "--once" in args:
        once_mode = True
        args.remove("--once")
        
    mdu_file = None
    his_file = None
    
    if args:
        arg_path = Path(args[0]).resolve()
        if arg_path.exists():
            if arg_path.is_file() and arg_path.suffix.lower() == ".mdu":
                mdu_file, his_file = resolve_simulation_files(arg_path)
            elif arg_path.is_dir():
                mdu_file, his_file = find_simulation_files(arg_path)
                
    if mdu_file is None or his_file is None:
        # Prompt user to select MDU interactively
        mdu_file = select_mdu_file()
        mdu_file, his_file = resolve_simulation_files(mdu_file)
        
    if not mdu_file.exists():
        logger.error("Selected MDU file does not exist: %s", mdu_file)
        sys.exit(1)
        
    logger.info("Simulation Folder: %s", mdu_file.parent.resolve())
    logger.info("Using MDU: %s", mdu_file.name)
    
    # Wait for history file if it doesn't exist yet (in non-once mode)
    if not his_file.exists():
        if once_mode:
            logger.error("History file does not exist: %s. Exiting once mode.", his_file)
            sys.exit(1)
        else:
            logger.info("History file %s does not exist yet. Waiting for simulation to start...", his_file.name)
            while not his_file.exists():
                time.sleep(10)
                
    logger.info("Using History NetCDF: %s", his_file.resolve())
    
    # 3. Parse calendar period
    mdu_info = parse_mdu_info(mdu_file)
    if not mdu_info['start_datetime'] or not mdu_info['stop_datetime']:
        logger.error("Failed to parse start and stop datetimes from MDU file.")
        sys.exit(1)
        
    start_dt = mdu_info['start_datetime']
    end_dt = mdu_info['stop_datetime']
    logger.info("Simulation Period: %s to %s", start_dt.strftime('%Y-%m-%d %H:%M:%S'), end_dt.strftime('%Y-%m-%d %H:%M:%S'))
    
    # Load observational rating curves CSV
    script_dir = Path(__file__).parent.resolve()
    obs_dir = script_dir / "Observational_data"
    rating_curves_path = obs_dir / "pass_rating_curves_for_ai.csv"
    
    df_curves = None
    if rating_curves_path.exists():
        df_curves = pd.read_csv(rating_curves_path)
        logger.info("Loaded rating curves metadata: %s", rating_curves_path.name)
    else:
        logger.warning("Rating curves metadata file not found at %s. Falling back to default expressions.", rating_curves_path)
        
    # 4. Fetch USGS and RiverGages observed data (one-time download at start)
    logger.info("Pre-fetching observed USGS and RiverGages timeseries for the run period...")
    obs_q_df = None
    obs_stages = {}
    
    # Fetch Belle Chasse USGS
    try:
        start_str = start_dt.strftime('%Y-%m-%d')
        end_str = end_dt.strftime('%Y-%m-%d')
        usgs_raw, _ = nwis.get_iv(
            sites="07374525",
            parameterCd="00060",
            start=start_str,
            end=end_str,
        )
        if not usgs_raw.empty:
            usgs_raw = usgs_raw.reset_index()
            date_col = next(c for c in usgs_raw.columns if 'datetime' in c.lower())
            q_col = next(c for c in usgs_raw.columns if '00060' in c and not c.endswith('_cd'))
            obs_q_df = usgs_raw[[date_col, q_col]].copy()
            obs_q_df.columns = ['datetime', 'Obs_Q_cfs']
            obs_q_df['datetime'] = pd.to_datetime(obs_q_df['datetime']).dt.tz_convert('US/Central').dt.tz_localize(None)
            obs_q_df = obs_q_df.dropna(subset=['Obs_Q_cfs'])
            obs_q_df['datetime'] = obs_q_df['datetime'].dt.floor('h')
            obs_q_df = obs_q_df.groupby('datetime')['Obs_Q_cfs'].mean().reset_index()
            logger.info("  USGS Belle Chasse discharge: retrieved %d hourly records.", len(obs_q_df))
    except Exception as e:
        logger.warning("  Could not fetch observed USGS discharge for Belle Chasse: %s. Continuing with model-only data.", e)
        
    # Fetch stage gages
    for name, gage_info in STAGE_GAGES.items():
        logger.info("  Fetching RiverGages for %s...", name)
        df_stg = fetch_rivergages_stage(
            site_code=gage_info['rivergages_site'],
            variable=gage_info['variable'],
            start_dt=start_dt.strftime('%Y-%m-%dT%H:%M'),
            end_dt=end_dt.strftime('%Y-%m-%dT%H:%M'),
            datum_adj_ft=gage_info['datum_adj_ft']
        )
        if df_stg is not None and not df_stg.empty:
            df_stg['DateTime'] = df_stg['DateTime'].dt.floor('h')
            df_stg = df_stg[(df_stg['Stage_ft_NAVD88'] >= -5) & (df_stg['Stage_ft_NAVD88'] <= 10)]
            obs_stages[gage_info['label']] = df_stg
            logger.info("    Retrieved %d records for %s", len(df_stg), name)
        else:
            obs_stages[gage_info['label']] = None
            
    # 5. Initialize interactive Matplotlib GUI
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(18, 11), facecolor=BG_FIG)
    gs = gridspec.GridSpec(3, 3, wspace=0.3, hspace=0.35)
    
    # Define axes
    ax_bc = fig.add_subplot(gs[0, 0], facecolor=BG_AXES)
    ax_car = fig.add_subplot(gs[0, 1], facecolor=BG_AXES)
    ax_emp = fig.add_subplot(gs[0, 2], facecolor=BG_AXES)
    ax_swp_stage = fig.add_subplot(gs[1, 0], facecolor=BG_AXES)
    ax_ost = fig.add_subplot(gs[1, 1], facecolor=BG_AXES)
    ax_nep = fig.add_subplot(gs[1, 2], facecolor=BG_AXES)
    ax_fsp = fig.add_subplot(gs[2, 0], facecolor=BG_AXES)
    ax_swp_q = fig.add_subplot(gs[2, 1], facecolor=BG_AXES)
    ax_status = fig.add_subplot(gs[2, 2], facecolor=BG_FIG)
    
    axes_list = [ax_bc, ax_car, ax_emp, ax_swp_stage, ax_ost, ax_nep, ax_fsp, ax_swp_q]
    
    # State tracking variables for ETA
    prev_real_time = None
    prev_sim_time = None
    
    is_running = True
    def on_close(event):
        global is_running
        is_running = False
        
    fig.canvas.mpl_connect('close_event', on_close)
    plt.ion()
    
    logger.info("Entering monitoring loop. Close the dashboard window to exit.")
    
    while is_running:
        # Load NetCDF variables safely
        ds_his = None
        try:
            ds_his = open_netcdf_safe(his_file)
            
            t_var = ds_his.variables["time"]
            sim_times = nc.num2date(t_var[:], t_var.units, only_use_python_datetimes=True)
            sim_times = [
                datetime.datetime(d.year, d.month, d.day, d.hour, d.minute, d.second)
                if hasattr(d, "year") else d
                for d in sim_times
            ]
            
            cs_names_raw = ds_his.variables["cross_section_name"][:]
            his_names = [b"".join(n).decode("utf-8").split("\x00")[0].strip() for n in cs_names_raw]
            modeled_discharges = ds_his.variables["cross_section_discharge"][:]
            
            sn_raw = ds_his.variables["station_name"][:]
            obs_names = [b''.join(n).decode('utf-8').split('\x00')[0].strip() for n in sn_raw]
            wl_data = ds_his.variables["waterlevel"][:]
            
            timestep_data = ds_his.variables["timestep"][:] if "timestep" in ds_his.variables else None
            
            ds_his.close()
            ds_his = None
        except Exception as e:
            logger.error("Error reading history file: %s. Retrying next iteration.", e)
            if ds_his is not None:
                try: ds_his.close()
                except: pass
            
            # Wait for next check or close
            for _ in range(300):
                if not is_running:
                    break
                plt.pause(1)
            continue
            
        if not sim_times:
            logger.warning("History file is empty. Waiting for initialization...")
            for _ in range(30):
                if not is_running:
                    break
                plt.pause(1)
            continue
            
        # Get latest simulation datetime and time step
        current_sim_time = sim_times[-1]
        current_timestep = timestep_data[-1] if timestep_data is not None else np.nan
        
        # Calculate progress
        total_seconds = (end_dt - start_dt).total_seconds()
        elapsed_seconds = (current_sim_time - start_dt).total_seconds()
        progress = min(100.0, max(0.0, (elapsed_seconds / total_seconds) * 100.0))
        
        # Calculate simulation speed and ETA
        current_real_time = time.time()
        speed_text = "Calculating..."
        eta_text = "Calculating..."
        
        if prev_real_time is not None and prev_sim_time is not None:
            real_elapsed = current_real_time - prev_real_time
            sim_elapsed = (current_sim_time - prev_sim_time).total_seconds()
            
            if real_elapsed > 0:
                speed = sim_elapsed / real_elapsed
                if speed > 0:
                    speed_text = f"{speed:.2f}x (days/day)"
                    rem_sec = (end_dt - current_sim_time).total_seconds()
                    if rem_sec > 0:
                        eta_val = current_real_time + (rem_sec / speed)
                        eta_text = datetime.datetime.fromtimestamp(eta_val).strftime('%Y-%m-%d %H:%M:%S')
                    else:
                        eta_text = "Finished"
                else:
                    speed_text = "0.00x (paused)"
                    eta_text = "Paused"
        
        prev_real_time = current_real_time
        prev_sim_time = current_sim_time
        
        # Clear plots to redraw
        for ax in axes_list:
            ax.clear()
            ax.set_facecolor(BG_AXES)
            ax.grid(True, color=COLOR_GRID, linestyle=":", alpha=0.5)
            for spine in ax.spines.values():
                spine.set_color(COLOR_SPINE)
                spine.set_linewidth(0.8)
            ax.tick_params(colors=COLOR_TEXT, labelsize=8)
            
        ax_status.clear()
        ax_status.axis("off")
        
        # Identify main river channel discharge (Belle Chasse Q or mid)
        ref_xs_name = None
        for candidate in ["mid", "Belle Chasse XS", "Baton Rouge XS"]:
            if candidate in his_names:
                ref_xs_name = candidate
                break
        
        if ref_xs_name is not None:
            mid_idx = his_names.index(ref_xs_name)
            modeled_river_cfs = np.abs(modeled_discharges[:, mid_idx]) * CMS_TO_CFS
        else:
            modeled_river_cfs = np.zeros(len(sim_times))
            
        # Dictionary to store performance metrics for display
        summary_metrics = {}
        
        # -------------------------------------------------------------------
        # PLOT 1: Mississippi River at Belle Chasse Discharge (cfs) vs Time
        # -------------------------------------------------------------------
        bc_xs_name = "Belle Chasse XS"
        if bc_xs_name in his_names:
            bc_idx = his_names.index(bc_xs_name)
            sim_bc_cfs = np.abs(modeled_discharges[:, bc_idx]) * CMS_TO_CFS
            
            # Plot simulation
            ax_bc.plot(sim_times, sim_bc_cfs / 1e3, color=COLOR_SIM, linewidth=1.5, label="Model")
            
            # Plot observed if available
            if obs_q_df is not None:
                # Merge observed on closest hour to calculate metrics
                df_sim = pd.DataFrame({'datetime': sim_times, 'sim_q': sim_bc_cfs})
                df_sim['datetime'] = df_sim['datetime'].dt.floor('h')
                df_mrg = pd.merge(df_sim, obs_q_df, on='datetime', how='inner')
                
                # Plot full observed timeseries
                ax_bc.plot(obs_q_df['datetime'], obs_q_df['Obs_Q_cfs'] / 1e3, color=COLOR_OBS, linewidth=1.2, alpha=0.7, label="Obs (USGS)")
                
                if not df_mrg.empty:
                    m = calculate_metrics(df_mrg['Obs_Q_cfs'].values, df_mrg['sim_q'].values)
                    summary_metrics["Belle Chasse Q"] = m
                    textstr = f"$R^2$: {m['R2']:.2f}\nRMSE: {m['RMSE']:,.0f} cfs"
                    ax_bc.text(0.05, 0.95, textstr, transform=ax_bc.transAxes, fontsize=8, color=COLOR_TEXT, verticalalignment="top", bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_AXES, edgecolor=COLOR_SPINE, alpha=0.85))
            
            ax_bc.set_title("Mississippi at Belle Chasse Q", color=COLOR_TEXT, fontsize=10, fontweight="bold", pad=6)
            ax_bc.set_ylabel("Discharge ($10^3$ cfs)", color=COLOR_TEXT, fontsize=8)
            ax_bc.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
            ax_bc.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
            ax_bc.legend(loc="lower left", fontsize=7.5, facecolor=BG_AXES, edgecolor=COLOR_SPINE, labelcolor=COLOR_TEXT)
            
        # -------------------------------------------------------------------
        # PLOT 2, 3, 4: Carrollton, Empire, SW Pass East Jetty Stage (ft NAVD88) vs Time
        # -------------------------------------------------------------------
        stage_axes = {
            "Carrollton": ax_car,
            "Empire": ax_emp,
            "SW Pass East Jetty": ax_swp_stage
        }
        
        for station_key, gage_info in STAGE_GAGES.items():
            ax = stage_axes[gage_info['label']]
            obs_point_name = station_key
            
            if obs_point_name in obs_names:
                obs_idx = obs_names.index(obs_point_name)
                sim_wl_ft = wl_data[:, obs_idx] * M_TO_FT
                
                ax.plot(sim_times, sim_wl_ft, color=COLOR_SIM, linewidth=1.5, label="Model")
                
                # Plot observed
                df_obs = obs_stages.get(gage_info['label'])
                if df_obs is not None:
                    ax.plot(df_obs['DateTime'], df_obs['Stage_ft_NAVD88'], color=COLOR_OBS, linewidth=1.2, alpha=0.7, label="Obs (RG)")
                    
                    # Calculate metrics
                    df_sim = pd.DataFrame({'DateTime': sim_times, 'sim_wl': sim_wl_ft})
                    df_sim['DateTime'] = df_sim['DateTime'].dt.floor('h')
                    df_mrg = pd.merge(df_sim, df_obs, on='DateTime', how='inner')
                    
                    if not df_mrg.empty:
                        m = calculate_metrics(df_mrg['Stage_ft_NAVD88'].values, df_mrg['sim_wl'].values)
                        summary_metrics[gage_info['label']] = m
                        textstr = f"$R^2$: {m['R2']:.2f}\nRMSE: {m['RMSE']:.2f} ft"
                        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=8, color=COLOR_TEXT, verticalalignment="top", bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_AXES, edgecolor=COLOR_SPINE, alpha=0.85))
                        
                ax.set_title(f"{gage_info['label']} Stage", color=COLOR_TEXT, fontsize=10, fontweight="bold", pad=6)
                ax.set_ylabel("Water Level (ft NAVD88)", color=COLOR_TEXT, fontsize=8)
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
                ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
                ax.legend(loc="lower left", fontsize=7.5, facecolor=BG_AXES, edgecolor=COLOR_SPINE, labelcolor=COLOR_TEXT)
                
        # -------------------------------------------------------------------
        # PLOT 5, 6, 7, 8: Pass Discharge Rating Curves (Ostrica, Neptune, FSP, Southwest Pass)
        # -------------------------------------------------------------------
        pass_axes_mapping = {
            "Ostrica Lock": ax_ost,
            "Neptune": ax_nep,
            "Fort Saint Phillips": ax_fsp,
            "Southwest Pass": ax_swp_q
        }
        
        pass_mapping = match_pass_names(list(pass_axes_mapping.keys()), his_names)
        
        for pass_name, ax in pass_axes_mapping.items():
            model_name = pass_mapping.get(pass_name)
            if not model_name:
                ax.text(0.5, 0.5, f"{pass_name} not found", color=COLOR_MUTED, transform=ax.transAxes, ha="center")
                continue
                
            p_idx = his_names.index(model_name)
            sim_q_cfs = np.abs(modeled_discharges[:, p_idx]) * CMS_TO_CFS
            
            # Predict observed rating curves
            if df_curves is not None:
                row = df_curves[df_curves["pass_name"] == pass_name]
                if not row.empty:
                    expr = row.iloc[0]["python_expression"]
                    try:
                        obs_q_cfs = eval(expr, {"x": modeled_river_cfs, "np": np})
                    except Exception as e:
                        logger.error("Failed to eval rating curve for %s: %s", pass_name, e)
                        obs_q_cfs = np.zeros_like(modeled_river_cfs)
                else:
                    obs_q_cfs = np.zeros_like(modeled_river_cfs)
            else:
                obs_q_cfs = np.zeros_like(modeled_river_cfs)
                
            # Sort by river discharge for clean line plots
            sort_idx = np.argsort(modeled_river_cfs)
            x_sorted = modeled_river_cfs[sort_idx]
            obs_sorted = obs_q_cfs[sort_idx]
            
            # Plot Obs
            if pass_name == "Fort Saint Phillips":
                # Plot logarithmic curve too
                obs_log_cfs = get_fsp_logarithmic_curve(modeled_river_cfs, script_dir)
                obs_log_sorted = obs_log_cfs[sort_idx]
                ax.plot(x_sorted / 1e3, obs_sorted / 1e3, color=COLOR_OBS, linewidth=1.5, label="Obs (Exp)")
                ax.plot(x_sorted / 1e3, obs_log_sorted / 1e3, color=COLOR_ACCENT, linewidth=1.5, linestyle="--", label="Obs (Log)")
            else:
                ax.plot(x_sorted / 1e3, obs_sorted / 1e3, color=COLOR_OBS, linewidth=1.5, label="Obs Rating")
                
            # Plot Model scatter points
            ax.scatter(modeled_river_cfs / 1e3, sim_q_cfs / 1e3, color=COLOR_SIM, s=8, alpha=0.5, zorder=3, label="Model")
            
            # Calculate metrics
            m = calculate_metrics(obs_q_cfs, sim_q_cfs)
            summary_metrics[pass_name] = m
            
            if pass_name == "Fort Saint Phillips":
                m_log = calculate_metrics(obs_log_cfs, sim_q_cfs)
                summary_metrics[pass_name + " (Log)"] = m_log
                textstr = (
                    f"Exp $R^2$: {m['R2']:.2f} | RMSE: {m['RMSE']:,.0f} cfs\n"
                    f"Log $R^2$: {m_log['R2']:.2f} | RMSE: {m_log['RMSE']:,.0f} cfs"
                )
            else:
                textstr = f"$R^2$: {m['R2']:.2f}\nRMSE: {m['RMSE']:,.0f} cfs"
                
            ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=8, color=COLOR_TEXT, verticalalignment="top", bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_AXES, edgecolor=COLOR_SPINE, alpha=0.85))
            
            ax.set_title(f"{pass_name} Pass Q", color=COLOR_TEXT, fontsize=10, fontweight="bold", pad=6)
            ax.set_xlabel("River Discharge ($10^3$ cfs)", color=COLOR_TEXT, fontsize=8)
            ax.set_ylabel("Pass Discharge ($10^3$ cfs)", color=COLOR_TEXT, fontsize=8)
            ax.set_xlim(x_sorted.min() / 1e3 * 0.9, x_sorted.max() / 1e3 * 1.1)
            ax.legend(loc="lower right", fontsize=7, facecolor=BG_AXES, edgecolor=COLOR_SPINE, labelcolor=COLOR_TEXT)
            
        # -------------------------------------------------------------------
        # Info & Status Panel (Right Column, Bottom Row)
        # -------------------------------------------------------------------
        status_text = (
            f"=== DELFT3D FM PROGRESS MONITOR ===\n"
            f"Progress:  {progress:.1f} %\n"
            f"Sim Date:  {current_sim_time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"Time Step: {current_timestep:.2f} s\n"
            f"Speed:     {speed_text}\n"
            f"ETA:       {eta_text}\n\n"
            f"=== ACCURACY STATISTICS (R² / RMSE) ===\n"
        )
        
        # Append all tracked metrics to the status panel
        for k, v in summary_metrics.items():
            if np.isnan(v['R2']):
                val_str = "N/A"
            else:
                if "Q" in k or k in pass_axes_mapping:
                    val_str = f"{v['R2']:.2f} / {v['RMSE']:,.0f} cfs"
                else:
                    val_str = f"{v['R2']:.2f} / {v['RMSE']:.2f} ft"
            status_text += f"{k:<18} : {val_str}\n"
            
        ax_status.text(
            0.02, 0.98, status_text,
            transform=ax_status.transAxes,
            fontsize=8.5,
            color=COLOR_TEXT,
            fontfamily="monospace",
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor=BG_AXES, edgecolor=COLOR_SPINE, alpha=0.9)
        )
        
        # Redraw
        fig.suptitle(f"Real-Time Delft3D FM Mississippi River Calibration Dashboard", color=COLOR_TEXT, fontsize=14, fontweight="bold", y=0.98)
        fig.canvas.draw()
        fig.canvas.flush_events()
        
        if once_mode:
            # Save the figure
            out_img = mdu_file.parent / "online_calibration_snapshot.png"
            if (mdu_file.parent / "output").exists():
                out_img = mdu_file.parent / "output" / "online_calibration_snapshot.png"
            logger.info("Saving online calibration snapshot to: %s", out_img.resolve())
            plt.savefig(out_img, facecolor=BG_FIG, edgecolor='none', dpi=150, bbox_inches='tight')
            logger.info("Once mode complete. Exiting.")
            is_running = False
            break
            
        # Sleep for 5 minutes (300 seconds), checking for window close every 1s
        logger.info("Dashboard updated successfully. Waiting 5 minutes for next refresh...")
        for _ in range(300):
            if not is_running:
                break
            plt.pause(1)
            
    logger.info("Dashboard window closed. Exiting script.")
    plt.close('all')

if __name__ == "__main__":
    main()

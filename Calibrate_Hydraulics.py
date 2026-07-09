#!/usr/bin/env python
"""
Calibrate_Hydraulics.py
=======================
Calibration tool for Delft3D FM hydraulics of the lowermost Mississippi River.

Features:
  1. Prompts user to select Delft3D FM simulation folder.
  2. Loads history (*_his.nc) and partitioned map (*_map.nc) files.
  3. Maps rating curve passes from 'pass_rating_curves_for_ai.csv' to history file
     cross-sections using a robust fuzzy matching algorithm.
  4. Evaluates simulated pass discharges against rating curve predictions,
     converting to cfs and computing hydraulic fit statistics (R2, RMSE, Bias, NSE).
  5. Matches observed Bohemia transects to model time steps by discharge (within 10%),
      prioritizing same-date daytime CST windows (07:00-17:00) when observation time is unknown.
  6. Selects low-flow Bohemia transects (lowest + 3 additional low matches)
      and projects/interpolates modeled velocity onto the observed ADCP coordinates.
  7. For each selected low-flow transect, overlays modeled velocity profiles at
      matched time, +6h, +12h, -6h, and -12h to evaluate timing/tidal influence.
  8. Compares modeled river discharge at Belle Chasse and Baton Rouge cross-sections
     against USGS daily mean discharge.
  9. Compares modeled water levels at Carrollton, Alliance, Empire, and Venice
     observation points against rivergages.com hourly stage data with datum corrections.
 10. Outputs publication-quality dashboard figures and prints a formatted summary table.
"""

from __future__ import annotations

import datetime
import glob
import logging
import math
import os
import re
import sys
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
from scipy.spatial import cKDTree
import dataretrieval.nwis as nwis

# Suppress warnings
warnings.filterwarnings("ignore")

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s -- %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("calibrate_hydraulics")

# Constants
CMS_TO_CFS = 35.314667
M_TO_FT = 3.28084
M_PER_RIVERMILE = 1609.344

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

# ---------------------------------------------------------------------------
# USGS River Discharge Gage Configuration
# ---------------------------------------------------------------------------

USGS_DISCHARGE_GAGES = {
    "Belle Chasse XS": {
        "usgs_site": "07374525",
        "usgs_param": "00060",  # Discharge, cfs
        "label": "Belle Chasse",
    },
    "Baton Rouge XS": {
        "usgs_site": "07374000",
        "usgs_param": "00060",
        "label": "Baton Rouge",
    },
}

# ---------------------------------------------------------------------------
# Stage Gage Configuration (rivergages.com)
# ---------------------------------------------------------------------------
# Datum adjustments convert raw gage reading (ft) to NAVD88 (ft).
# These values were extracted from the GageNotes PDF datasheets.
# Each entry includes the adjustment factor and validity period.

STAGE_GAGES = {
    "Carrolton": {
        "rivergages_site": "01300",
        "variable": "HG",
        "datum_adj_ft": -0.96,  # Gage datum -> NAVD88 (2009.55), active since 8/10/2017
        "label": "Carrollton",
    },
    "Alliance": {
        "rivergages_site": "01390",
        "variable": "HG",
        "datum_adj_ft": 0.0,    # Gage reads NAVD88 (2009.55) directly since 10/9/2013
        "label": "Alliance",
    },
    "Empire": {
        "rivergages_site": "01440",
        "variable": "HG",
        "datum_adj_ft": -0.12,  # Divergence found 9/25/2018, active until 11/21/2024
        "label": "Empire",
    },
    "Venice": {
        "rivergages_site": "01480",
        "variable": "HG",
        "datum_adj_ft": 0.0,    # Gage reads NAVD88 (2009.55) directly since 6/28/2015
        "label": "Venice",
    },
    "Southwest Pass East Jetty": {
        "rivergages_site": "01670",
        "variable": "HG",
        "datum_adj_ft": -1.23,  # Shift to NAVD88 (2009.55), active since 6/29/2015
        "label": "SW Pass East Jetty",
    },
}

# ---------------------------------------------------------------------------
# Directory Selection
# ---------------------------------------------------------------------------

def select_simulation_folder() -> Path:
    """Prompt the user to select the simulation folder with GUI or console fallback."""
    # First check if folder is provided as command-line argument
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
        if folder.exists():
            return folder

    logger.info("Requesting simulation folder...")
    try:
        import tkinter as tk
        from tkinter import filedialog
        
        root = tk.Tk()
        root.withdraw()  # Hide main window
        root.lift()
        root.attributes("-topmost", True)
        
        folder = filedialog.askdirectory(
            title="Select Delft3D-FM Simulation Folder (containing output/ or MDU)"
        )
        root.destroy()
        
        if folder:
            return Path(folder)
    except Exception as e:
        logger.warning("Could not launch folder selection GUI: %s. Falling back to console.", e)
        
    print("\nPlease enter the path to the Delft3D FM simulation folder manually:")
    folder_str = input("Folder path: ").strip()
    if not folder_str:
        logger.error("No folder entered. Exiting.")
        sys.exit(1)
    return Path(folder_str)

# ---------------------------------------------------------------------------
# MDU Parsing (Calendar Mapping)
# ---------------------------------------------------------------------------

def parse_mdu_dates(sim_folder: Path) -> tuple[datetime.datetime, datetime.datetime]:
    """Parse RefDate and StartDateTime from the MDU file to compute calendar offset.
    
    Returns:
        (ref_date, start_datetime): The model reference date and real-world start datetime.
    """
    mdu_files = list(sim_folder.glob("*.mdu"))
    # Prefer non-partitioned MDU (without _NNNN suffix)
    mdu_file = None
    for mf in mdu_files:
        if not re.search(r'_\d{4}\.mdu$', mf.name):
            mdu_file = mf
            break
    if mdu_file is None and mdu_files:
        mdu_file = mdu_files[0]
    if mdu_file is None:
        raise FileNotFoundError(f"No MDU file found in {sim_folder}")
    
    ref_date = None
    start_dt = None
    
    with open(mdu_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('RefDate'):
                val = line.split('=')[1].strip().split()[0]
                ref_date = datetime.datetime.strptime(val, '%Y%m%d')
            elif line.startswith('StartDateTime'):
                val = line.split('=')[1].strip().split()[0]
                start_dt = datetime.datetime.strptime(val, '%Y%m%d%H%M%S')
    
    if ref_date is None:
        raise ValueError(f"RefDate not found in {mdu_file.name}")
    if start_dt is None:
        raise ValueError(f"StartDateTime not found in {mdu_file.name}")
    
    logger.info("MDU calendar mapping: RefDate=%s, StartDateTime=%s",
                ref_date.strftime('%Y-%m-%d'), start_dt.strftime('%Y-%m-%d %H:%M:%S'))
    return ref_date, start_dt


def model_to_real_datetime(model_dt: datetime.datetime,
                           ref_date: datetime.datetime,
                           start_dt: datetime.datetime) -> datetime.datetime:
    """Convert a model datetime to the corresponding real-world datetime."""
    offset = start_dt - ref_date
    return model_dt + offset


# ---------------------------------------------------------------------------
# RiverGages.com API Helper
# ---------------------------------------------------------------------------

def fetch_rivergages_stage(site_code: str, variable: str,
                           start_dt: str, end_dt: str,
                           datum_adj_ft: float = 0.0) -> pd.DataFrame | None:
    """Fetch hourly stage from rivergages.com and apply datum adjustment.
    
    Args:
        site_code: RiverGages site code (e.g., '01300')
        variable: Variable code (e.g., 'HG' for river stage)
        start_dt: Start datetime string 'YYYY-MM-DDTHH:MM'
        end_dt: End datetime string 'YYYY-MM-DDTHH:MM'
        datum_adj_ft: Adjustment factor to convert gage reading to NAVD88 (ft)
    
    Returns:
        DataFrame with columns ['DateTime', 'Stage_ft_NAVD88'] or None on failure.
    """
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
        resp = requests.get(base_url, params=params, timeout=60)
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
            logger.warning("No stage data returned for site %s", site_code)
            return None
        
        df = pd.DataFrame(rows, columns=['DateTime', 'Stage_raw_ft'])
        df['DateTime'] = pd.to_datetime(df['DateTime'])
        df['Stage_ft_NAVD88'] = df['Stage_raw_ft'] + datum_adj_ft
        df = df.drop(columns=['Stage_raw_ft']).sort_values('DateTime').reset_index(drop=True)
        
        logger.info("  Retrieved %d hourly stage records for site %s (datum adj = %+.2f ft)",
                    len(df), site_code, datum_adj_ft)
        return df
    
    except Exception as e:
        logger.error("Failed to fetch stage from rivergages.com for site %s: %s", site_code, e)
        return None


# ---------------------------------------------------------------------------
# File Discovery
# ---------------------------------------------------------------------------

def find_netcdf_files(folder: Path) -> tuple[str, list[str]]:
    """Scan the selected folder and its subdirectories for his.nc and map.nc files."""
    his_patterns = [
        folder / "*_his.nc",
        folder / "output" / "*_his.nc"
    ]
    map_patterns = [
        folder / "*_map.nc",
        folder / "output" / "*_map.nc"
    ]
    
    his_files = []
    for pat in his_patterns:
        his_files.extend(glob.glob(str(pat)))
        
    map_files = []
    for pat in map_patterns:
        map_files.extend(glob.glob(str(pat)))
        
    his_files = sorted(list(set(his_files)))
    map_files = sorted(list(set(map_files)))
    
    if not his_files:
        raise FileNotFoundError(f"No history NetCDF files (*_his.nc) found in {folder}.")
    if not map_files:
        raise FileNotFoundError(f"No map NetCDF files (*_map.nc) found in {folder}.")
        
    # Pick the first history file (partition 0 contains all cross-sections)
    his_file = his_files[0]
    logger.info("Found history file: %s", Path(his_file).name)
    logger.info("Found %d map files (partitions)", len(map_files))
    
    return his_file, map_files

# ---------------------------------------------------------------------------
# Fuzzy Name Matching
# ---------------------------------------------------------------------------

def match_pass_names(canonical_passes: list[str], his_names: list[str]) -> dict[str, str | None]:
    """Map canonical pass names to history file cross-section names using fuzzy string matching."""
    import difflib
    
    # Custom override mappings for abbreviations and specific cases.
    # Lists multiple candidates to handle different model versions:
    #   V7 uses abbreviated names (e.g., 'BabCol', 'FSP', 'Ostrics')
    #   boundary_test_6_XLong uses full names (e.g., 'Baptiste Collette', 'Fort Saint Phillips')
    overrides = {
        "baptiste collette": ["babcol", "baptiste collette"],
        "fort saint phillips": ["fsp", "fort saint phillips"],
        "west bay": ["wb", "west bay"],
        "southwest pass": ["swpupper", "swp upper", "swp lower"],
        "ostrica lock": ["ostrics", "ostrica"],
        "neptune": ["neptune"],
        "cubits gap": ["cubits", "cubits gap"],
        "mardi gras pass": ["mardi gras pass", "mgp", "mardi gras"],  # Typically not resolved/present in history file
    }
    
    mapping = {}
    for cap_pass in canonical_passes:
        p_lower = cap_pass.lower().strip()
        matched_name = None
        
        # 1. Check manual overrides first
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
        
        # 2. Try fuzzy string distance matching (difflib)
        if not matched_name and not is_override:
            # Clean common suffixes to improve matching quality
            clean_p = p_lower.replace(" lock", "").replace(" gap", "").replace(" pass", "").strip()
            matches = difflib.get_close_matches(clean_p, [h.lower() for h in his_names], n=1, cutoff=0.4)
            if matches:
                matched_lower = matches[0]
                for hn in his_names:
                    if hn.lower() == matched_lower:
                        matched_name = hn
                        break
                        
        # 3. Fallback: simple substring checks
        if not matched_name and not is_override:
            for hn in his_names:
                hn_lower = hn.lower()
                if clean_p in hn_lower or hn_lower in clean_p:
                    matched_name = hn
                    break
                    
        mapping[cap_pass] = matched_name
        if matched_name:
            logger.info("Matched pass: '%s' -> '%s' in model history", cap_pass, matched_name)
        else:
            logger.warning("Could not match pass '%s' in model history cross-sections", cap_pass)
            
    return mapping

# ---------------------------------------------------------------------------
# Coordinate Projection (UTM Zone 15N)
# ---------------------------------------------------------------------------

def lonlat_to_utm15n(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Project WGS84 geographic coordinates (longitude, latitude) to UTM Zone 15N meters.
    Vectorized implementation avoiding pyproj dependency.
    """
    lon0 = np.radians(-93.0)  # Central meridian Zone 15
    k0 = 0.9996
    E0 = 500000.0
    N0 = 0.0
    
    a = 6378137.0  # WGS-84 ellipsoid semi-major axis
    f = 1.0 / 298.257223563
    b = a * (1.0 - f)
    e2 = 1.0 - (b/a)**2
    e = np.sqrt(e2)
    
    lon_r = np.radians(lon)
    lat_r = np.radians(lat)
    
    dlon = lon_r - lon0
    N = a / np.sqrt(1.0 - e2 * np.sin(lat_r)**2)
    T = np.tan(lat_r)**2
    C = (e2 / (1.0 - e2)) * np.cos(lat_r)**2
    A = np.cos(lat_r) * dlon
    
    M = a * (
        (1.0 - e2/4.0 - 3.0*e2**2/64.0 - 5.0*e2**3/256.0) * lat_r
        - (3.0*e2/8.0 + 3.0*e2**2/32.0 + 45.0*e2**3/1024.0) * np.sin(2.0*lat_r)
        + (15.0*e2**2/256.0 + 45.0*e2**3/1024.0) * np.sin(4.0*lat_r)
        - (35.0*e2**3/3072.0) * np.sin(6.0*lat_r)
    )
    
    easting = E0 + k0 * N * (
        A + (1.0 - T + C) * A**3 / 6.0
        + (5.0 - 18.0 * T + T**2 + 72.0 * C - 58.0 * (e2 / (1.0 - e2))) * A**5 / 120.0
    )
    northing = N0 + k0 * (
        M + N * np.tan(lat_r) * (
            A**2 / 2.0 + (5.0 - T + 9.0 * C + 4.0 * C**2) * A**4 / 24.0
            + (61.0 - 58.0 * T + T**2 + 600.0 * C - 330.0 * (e2 / (1.0 - e2))) * A**6 / 720.0
        )
    )
    return easting, northing

# ---------------------------------------------------------------------------
# Goodness of Fit Statistics
# ---------------------------------------------------------------------------

def calculate_metrics(obs: np.ndarray, sim: np.ndarray) -> dict[str, float]:
    """Compute R2, RMSE, Mean Bias, Percent Bias, and Nash-Sutcliffe Efficiency (NSE)."""
    mask = np.isfinite(obs) & np.isfinite(sim)
    obs = obs[mask]
    sim = sim[mask]
    
    if len(obs) < 2:
        return {"R2": np.nan, "RMSE": np.nan, "Bias": np.nan, "PBias": np.nan, "NSE": np.nan, "N": len(obs)}
        
    mean_obs = np.mean(obs)
    ss_tot = np.sum((obs - mean_obs)**2)
    ss_res = np.sum((obs - sim)**2)
    
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else np.nan
    rmse = np.sqrt(np.mean((obs - sim)**2))
    bias = np.mean(sim - obs)
    pbias = (np.sum(sim - obs) / np.sum(obs)) * 100.0 if np.sum(obs) > 0 else np.nan
    nse = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else np.nan
    
    # Correlation coefficient squared can serve as alternative R2 if model fits poorly
    if r2 < -10:
        # cap negative R2 for display purposes
        pass
        
    return {
        "R2": r2,
        "RMSE": rmse,
        "Bias": bias,
        "PBias": pbias,
        "NSE": nse,
        "N": len(obs)
    }

# ---------------------------------------------------------------------------
# Map Grid Merging
# ---------------------------------------------------------------------------

def load_global_map_grid(map_files: list[str]) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Merge face centers from all partition map files and return global coordinate lists and indexing mapping."""
    logger.info("Merging grid coordinates from all partitioned map files...")
    global_x = []
    global_y = []
    part_indices = []
    
    for pi, mf in enumerate(map_files):
        try:
            ds = nc.Dataset(mf, "r")
            x = ds.variables["mesh2d_face_x"][:]
            y = ds.variables["mesh2d_face_y"][:]
            global_x.append(x)
            global_y.append(y)
            part_indices.extend([(pi, idx) for idx in range(len(x))])
            ds.close()
        except Exception as e:
            logger.error("Failed to read grid from %s: %s", Path(mf).name, e)
            
    global_x = np.concatenate(global_x)
    global_y = np.concatenate(global_y)
    
    return global_x, global_y, part_indices


def nearest_map_tidx(map_times: list[datetime.datetime], target_dt: datetime.datetime) -> int:
    """Return index of map time closest to target datetime."""
    return int(np.argmin([abs((mt - target_dt).total_seconds()) for mt in map_times]))

# ---------------------------------------------------------------------------
# Main Calibration Pipeline
# ---------------------------------------------------------------------------

def main():
    logger.info("=== Delft3D FM Mississippi Delta Hydraulics Calibration ===")
    
    # Set directories
    script_dir = Path(__file__).parent.resolve()
    obs_dir = script_dir / "Observational_data"
    
    rating_curves_path = obs_dir / "pass_rating_curves_for_ai.csv"
    bohemia_discharge_path = obs_dir / "Bohemia_Mean_Discharge.csv"
    
    # Verify observational files exist
    if not rating_curves_path.exists():
        logger.error("Required rating curves file not found: %s", rating_curves_path)
        return
    if not bohemia_discharge_path.exists():
        logger.error("Required Bohemia discharge file not found: %s", bohemia_discharge_path)
        return
        
    # 1. Ask user to select simulation folder
    sim_folder = select_simulation_folder()
    logger.info("Selected simulation folder: %s", sim_folder)
    
    # 2. Locate NetCDF files
    try:
        his_file, map_files = find_netcdf_files(sim_folder)
    except Exception as e:
        logger.error(str(e))
        return
        
    # 3. Read history file data
    logger.info("Reading history file cross-sections...")
    try:
        ds_his = nc.Dataset(his_file, "r")
        t_var = ds_his.variables["time"]
        sim_times = nc.num2date(t_var[:], t_var.units, only_use_python_datetimes=True)
        # Normalize to standard Python datetime objects for robust date/hour filtering.
        sim_times = [
            datetime.datetime(d.year, d.month, d.day, d.hour, d.minute, d.second)
            if hasattr(d, "year") else d
            for d in sim_times
        ]
        
        # Extract cross section names and clean them
        cs_names_raw = ds_his.variables["cross_section_name"][:]
        his_names = [b"".join(n).decode("utf-8").split("\x00")[0].strip() for n in cs_names_raw]
        
        # Read modeled cross section discharges (time x nCrossSections)
        modeled_discharges = ds_his.variables["cross_section_discharge"][:]
        ds_his.close()
    except Exception as e:
        logger.error("Failed to read data from history file %s: %s", Path(his_file).name, e)
        return
        
    logger.info("Loaded %d time steps from history file.", len(sim_times))
    
    # Identify reference main-channel discharge
    # Try 'mid' first (V7 models), then fall back to 'Belle Chasse XS' or upstream XS
    ref_xs_candidates = ["mid", "Belle Chasse XS", "Baton Rouge XS"]
    ref_xs_name = None
    for candidate in ref_xs_candidates:
        if candidate in his_names:
            ref_xs_name = candidate
            break
    if ref_xs_name is None:
        logger.error("No reference main-channel cross-section found. Tried: %s. Available: %s",
                      ref_xs_candidates, his_names)
        return
    logger.info("Using '%s' as reference main-channel cross-section.", ref_xs_name)
    mid_idx = his_names.index(ref_xs_name)
    modeled_river_cms = np.abs(modeled_discharges[:, mid_idx])
    modeled_river_cfs = modeled_river_cms * CMS_TO_CFS
    
    # 4. Load rating curves and map pass names
    df_curves = pd.read_csv(rating_curves_path)
    canonical_passes = df_curves["pass_name"].tolist()
    pass_mapping = match_pass_names(canonical_passes, his_names)
    
    # 5. Evaluate pass discharge rating curves and compute metrics
    logger.info("Evaluating pass discharges against rating curves...")
    pass_stats = []
    pass_plot_data = {}
    
    for _, row in df_curves.iterrows():
        pass_name = row["pass_name"]
        model_type = row["model_type"]
        expr = row["python_expression"]
        
        model_name = pass_mapping.get(pass_name)
        if not model_name:
            # Skip Mardi Gras Pass and other unmapped passes
            logger.info("Skipping '%s' (not present in model history)", pass_name)
            continue
            
        # Get simulated discharge for this pass (absolute cfs)
        pass_idx = his_names.index(model_name)
        sim_q_cms = np.abs(modeled_discharges[:, pass_idx])
        sim_q_cfs = sim_q_cms * CMS_TO_CFS
        
        # Evaluate rating curve predicted flow (which is in cfs)
        # Note: x is Q_miss_net_cfs, which corresponds to modeled_river_cfs
        try:
            obs_q_cfs = eval(expr, {"x": modeled_river_cfs, "np": np})
        except Exception as e:
            logger.error("Failed to evaluate expression for '%s': %s", pass_name, e)
            continue
            
        # Compute metrics
        metrics = calculate_metrics(obs_q_cfs, sim_q_cfs)
        pass_stats.append({
            "Pass": pass_name,
            "Model Name": model_name,
            "Type": model_type,
            "N": metrics["N"],
            "R2": metrics["R2"],
            "RMSE (cfs)": metrics["RMSE"],
            "Bias (cfs)": metrics["Bias"],
            "NSE": metrics["NSE"]
        })
        
        # Save data for plotting
        pass_plot_data[pass_name] = {
            "river_cfs": modeled_river_cfs,
            "sim_cfs": sim_q_cfs,
            "obs_cfs": obs_q_cfs,
            "metrics": metrics
        }
        
        # For Fort Saint Phillips, also load and evaluate the logarithmic curve
        if pass_name == "Fort Saint Phillips":
            try:
                log_curve_path = script_dir / "fort_saint_phillips_logarithmic_rating.txt"
                a_log, b_log = None, None
                if log_curve_path.exists():
                    with open(log_curve_path, "r") as f:
                        for line in f:
                            if line.startswith("coeff_a:"):
                                a_log = float(line.split(":")[1].strip())
                            elif line.startswith("coeff_b:"):
                                b_log = float(line.split(":")[1].strip())
                if a_log is not None and b_log is not None:
                    # Q = a * ln(x) + b
                    # Limit x to positive values to avoid domain errors
                    obs_q_cfs_log = np.maximum(0.0, a_log * np.log(np.maximum(1e-6, modeled_river_cfs)) + b_log)
                    metrics_log = calculate_metrics(obs_q_cfs_log, sim_q_cfs)
                    
                    # Store logarithmic metrics and curves
                    pass_plot_data[pass_name]["obs_log_cfs"] = obs_q_cfs_log
                    pass_plot_data[pass_name]["metrics_log"] = metrics_log
                    
                    # Append logarithmic metrics to pass_stats
                    pass_stats.append({
                        "Pass": "Fort Saint Phillips (Log)",
                        "Model Name": model_name,
                        "Type": "logarithmic",
                        "N": metrics_log["N"],
                        "R2": metrics_log["R2"],
                        "RMSE (cfs)": metrics_log["RMSE"],
                        "Bias (cfs)": metrics_log["Bias"],
                        "NSE": metrics_log["NSE"]
                    })
            except Exception as e:
                logger.error("Failed to evaluate logarithmic curve for Fort Saint Phillips: %s", e)
        
    df_pass_stats = pd.DataFrame(pass_stats)
    
    # 6. Match observed Bohemia velocity transects to model time steps by discharge
    logger.info("Reading map file time array to resolve output intervals...")
    try:
        ds_map0 = nc.Dataset(map_files[0], "r")
        map_t_var = ds_map0.variables["time"]
        map_times = nc.num2date(map_t_var[:], map_t_var.units, only_use_python_datetimes=True)
        # Convert map_times to standard python datetimes for comparability
        map_times = [datetime.datetime(d.year, d.month, d.day, d.hour, d.minute, d.second) if hasattr(d, "year") else d for d in map_times]
        ds_map0.close()
        logger.info("Loaded %d time steps from map files.", len(map_times))
    except Exception as e:
        logger.error("Failed to read time from map file %s: %s", Path(map_files[0]).name, e)
        return

    logger.info("Matching observed Bohemia transect measurements...")
    logger.info("Observation timestamps are not present in transect CSVs; assuming observations were collected between 07:00 and 17:00 CST on survey date.")
    df_discharge = pd.read_csv(bohemia_discharge_path)
    
    matched_transects = []
    
    for _, row in df_discharge.iterrows():
        obs_date_str = row["Date"]  # YYYY-MM-DD
        obs_q_cms = row["Mean_Discharge_cms"]
        obs_date = datetime.datetime.strptime(obs_date_str, "%Y-%m-%d").date()
        
        date_clean = obs_date_str.replace("-", "")
        transect_file = obs_dir / f"Bohemia_DAVTransect_{date_clean}.csv"
        
        if not transect_file.exists():
            continue
            
        # Find nearest model time step based on discharge at mid (history file),
        # preferring daytime CST on the same survey date.
        same_day_daytime_idx = [
            i for i, dt in enumerate(sim_times)
            if dt.date() == obs_date and 7 <= dt.hour <= 17
        ]
        same_day_all_idx = [
            i for i, dt in enumerate(sim_times)
            if dt.date() == obs_date
        ]

        daytime_all_idx = [
            i for i, dt in enumerate(sim_times)
            if 7 <= dt.hour <= 17
        ]

        if same_day_daytime_idx:
            candidate_idx = np.array(same_day_daytime_idx, dtype=int)
            time_match_label = "same-day daytime CST (07:00-17:00)"
        elif same_day_all_idx:
            candidate_idx = np.array(same_day_all_idx, dtype=int)
            time_match_label = "same-day CST (all hours)"
        elif daytime_all_idx:
            candidate_idx = np.array(daytime_all_idx, dtype=int)
            time_match_label = "daytime CST fallback (07:00-17:00, calendar mismatch)"
        else:
            candidate_idx = np.arange(len(sim_times), dtype=int)
            time_match_label = "global fallback (all hours, calendar mismatch)"

        candidate_diffs = np.abs(modeled_river_cms[candidate_idx] - obs_q_cms)
        best_local = int(np.argmin(candidate_diffs))
        best_his_tidx = int(candidate_idx[best_local])
        best_diff_cms = float(candidate_diffs[best_local])
        pct_diff = (best_diff_cms / obs_q_cms) * 100.0
        
        # Check if match is within 10%
        if pct_diff <= 10.0:
            # Map history time step to nearest map time step
            matched_dt = sim_times[best_his_tidx]
            # Convert matched_dt to standard datetime if needed
            if hasattr(matched_dt, "year"):
                matched_dt = datetime.datetime(matched_dt.year, matched_dt.month, matched_dt.day,
                                               matched_dt.hour, matched_dt.minute, matched_dt.second)
            map_tidx = int(np.argmin([abs((mt - matched_dt).total_seconds()) for mt in map_times]))
            
            matched_transects.append({
                "date": date_clean,
                "obs_q_cms": obs_q_cms,
                "model_q_cms": modeled_river_cms[best_his_tidx],
                "pct_diff": pct_diff,
                "matched_model_dt": matched_dt,
                "time_match_mode": time_match_label,
                "model_tidx": map_tidx,
                "file_path": transect_file
            })
            logger.info(
                "Matched transect for %s: Obs Q = %.1f cms, Model Q = %.1f cms (Diff = %.1f%%, Mode = %s, Model time = %s, Map step = %d)",
                obs_date_str,
                obs_q_cms,
                modeled_river_cms[best_his_tidx],
                pct_diff,
                time_match_label,
                matched_dt.strftime("%Y-%m-%d %H:%M CST"),
                map_tidx,
            )
            
    if len(matched_transects) < 3:
        logger.error("Found only %d matched transects within 10%% discharge limit. Need at least 3.", len(matched_transects))
        return
        
    # Sort by observed discharge to select low-flow transects
    matched_transects.sort(key=lambda x: x["obs_q_cms"])

    n_low = min(8, len(matched_transects))
    if n_low < 8:
        logger.warning("Only %d low-flow matched transects available; plotting all available low-flow matches.", n_low)

    # Lowest plus 7 additional relative low-flow transects
    selected_matches = matched_transects[:n_low]

    logger.info("Selected %d low-flow matched discharges for transect comparison:", len(selected_matches))
    for sm in selected_matches:
        logger.info("  - Date: %s | Obs Q = %.1f cms | Model Q = %.1f cms | Diff = %.1f%%",
                    sm["date"], sm["obs_q_cms"], sm["model_q_cms"], sm["pct_diff"])
        
    # 7. Merge face coordinates from map files and query nearest cells
    global_x, global_y, part_indices = load_global_map_grid(map_files)
    grid_tree = cKDTree(np.column_stack([global_x, global_y]))
    
    transect_comparisons = []
    
    for match in selected_matches:
        df_obs = pd.read_csv(match["file_path"])
        
        # Project observed coordinates (lon_deg, lat_deg) to UTM Zone 15N
        obs_x, obs_y = lonlat_to_utm15n(df_obs["lon_deg"].values, df_obs["lat_deg"].values)
        
        # Query nearest face center in model grid
        distances, nearest_faces = grid_tree.query(np.column_stack([obs_x, obs_y]))
        
        target_dt = map_times[match["model_tidx"]]
        profile_specs = [
            ("best", 0),
            ("plus6", 6),
            ("plus12", 12),
            ("minus6", -6),
            ("minus12", -12),
        ]
        profile_tidx = {}
        for key, hours_offset in profile_specs:
            if hours_offset == 0:
                profile_tidx[key] = match["model_tidx"]
            else:
                profile_tidx[key] = nearest_map_tidx(
                    map_times,
                    target_dt + datetime.timedelta(hours=hours_offset),
                )

        # Pull model velocities at matched time and +/-6h, +/-12h.
        time_indices = [profile_tidx[key] for key, _ in profile_specs]
        sim_vel_by_part_by_time = []
        for mf in map_files:
            ds = nc.Dataset(mf, "r")
            part_vels = []
            for tidx in time_indices:
                sim_vel = ds.variables["mesh2d_ucmag"][tidx, :]
                sim_vel = np.array(sim_vel, dtype=float)
                sim_vel[sim_vel == -999.0] = np.nan
                part_vels.append(sim_vel)
            sim_vel_by_part_by_time.append(part_vels)
            ds.close()
            
        # Map nearest model cell velocities
        modeled_profiles = []
        for prof_idx, _ in enumerate(time_indices):
            modeled_vels = []
            for face_idx in nearest_faces:
                part_idx, local_face_idx = part_indices[face_idx]
                modeled_vels.append(sim_vel_by_part_by_time[part_idx][prof_idx][local_face_idx])
            modeled_profiles.append(np.array(modeled_vels))

        profile_arrays = {key: modeled_profiles[i] for i, (key, _) in enumerate(profile_specs)}
        modeled_vels = profile_arrays["best"]
        observed_vels = df_obs["dav_mag_mps"].values
        
        # Compute transect profile metrics
        profile_metrics = calculate_metrics(observed_vels, modeled_vels)
        
        transect_comparisons.append({
            "match": match,
            "dist_m": df_obs["dist_m"].values,
            "obs_vel": observed_vels,
            "model_profiles": profile_arrays,
            "profile_tidx": profile_tidx,
            "metrics": profile_metrics
        })
        logger.info("Bohemia Transect %s profile metrics: RMSE = %.3f m/s, Bias = %.3f m/s",
                    match["date"], profile_metrics["RMSE"], profile_metrics["Bias"])

    # 8. Premium Visualization - Figure 1 (Pass Discharge Calibration)
    logger.info("Constructing pass discharge calibration figure...")
    plt.style.use("dark_background")

    fig_discharge = plt.figure(figsize=(20, 10), facecolor=BG_FIG)
    gs_discharge = gridspec.GridSpec(2, 4, wspace=0.3, hspace=0.35)

    # Subplots for pass discharges
    pass_axes = [
        fig_discharge.add_subplot(gs_discharge[0, 0], facecolor=BG_AXES),
        fig_discharge.add_subplot(gs_discharge[0, 1], facecolor=BG_AXES),
        fig_discharge.add_subplot(gs_discharge[0, 2], facecolor=BG_AXES),
        fig_discharge.add_subplot(gs_discharge[0, 3], facecolor=BG_AXES),
        fig_discharge.add_subplot(gs_discharge[1, 0], facecolor=BG_AXES),
        fig_discharge.add_subplot(gs_discharge[1, 1], facecolor=BG_AXES),
        fig_discharge.add_subplot(gs_discharge[1, 2], facecolor=BG_AXES),
    ]
    
    # Plot Pass discharges
    for ax, pass_name in zip(pass_axes, pass_plot_data.keys()):
        data = pass_plot_data[pass_name]
        
        # Sort values by river discharge for clean line plots
        sort_idx = np.argsort(data["river_cfs"])
        x_sorted = data["river_cfs"][sort_idx]
        obs_sorted = data["obs_cfs"][sort_idx]
        sim_sorted = data["sim_cfs"][sort_idx]
        
        # Plot rating curve and simulated values
        if pass_name == "Fort Saint Phillips" and "obs_log_cfs" in data:
            ax.plot(x_sorted / 1e3, obs_sorted / 1e3, color=COLOR_OBS, linewidth=2.0, label="Obs Rating Curve (Exp)")
            obs_log_sorted = data["obs_log_cfs"][sort_idx]
            ax.plot(x_sorted / 1e3, obs_log_sorted / 1e3, color=COLOR_ACCENT, linewidth=2.0, linestyle="--", label="Obs Rating Curve (Log)")
        else:
            ax.plot(x_sorted / 1e3, obs_sorted / 1e3, color=COLOR_OBS, linewidth=2.0, label="Obs Rating Curve")
            
        ax.scatter(x_sorted / 1e3, sim_sorted / 1e3, color=COLOR_SIM, s=15, alpha=0.6, label="Model Output", zorder=3)
        
        # Style subplot
        ax.set_title(f"{pass_name}", color=COLOR_TEXT, fontsize=11, fontweight="bold", pad=6)
        ax.set_xlabel("River Discharge ($10^3$ cfs)", color=COLOR_TEXT, fontsize=8.5)
        ax.set_ylabel("Pass Discharge ($10^3$ cfs)", color=COLOR_TEXT, fontsize=8.5)
        ax.tick_params(colors=COLOR_TEXT, labelsize=8)
        ax.grid(True, color=COLOR_GRID, linestyle=":", alpha=0.5)
        for spine in ax.spines.values():
            spine.set_color(COLOR_SPINE)
            spine.set_linewidth(0.8)
            
        # Display metrics in text box
        m = data["metrics"]
        if pass_name == "Fort Saint Phillips" and "metrics_log" in data:
            m_log = data["metrics_log"]
            textstr = (
                f"Exp:\n"
                f"  $R^2$: {m['R2']:.3f} | RMSE: {m['RMSE']:,.0f} cfs\n"
                f"  NSE: {m['NSE']:.3f}\n"
                f"Log:\n"
                f"  $R^2$: {m_log['R2']:.3f} | RMSE: {m_log['RMSE']:,.0f} cfs\n"
                f"  NSE: {m_log['NSE']:.3f}"
            )
        else:
            textstr = (
                f"$R^2$: {m['R2']:.3f}\n"
                f"RMSE: {m['RMSE']:,.0f} cfs\n"
                f"Bias: {m['Bias']:+,.0f} cfs\n"
                f"NSE: {m['NSE']:.3f}"
            )
        props = dict(boxstyle="round,pad=0.3", facecolor=BG_AXES, edgecolor=COLOR_SPINE, alpha=0.85)
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=8, color=COLOR_TEXT,
                verticalalignment="top", bbox=props)
        
        # Set limits with standard margins
        ax.set_xlim(x_sorted.min() / 1e3 * 0.9, x_sorted.max() / 1e3 * 1.1)
        if pass_name == "Fort Saint Phillips" and "obs_log_cfs" in data:
            ymax_obs = max(obs_sorted.max(), obs_log_sorted.max())
        else:
            ymax_obs = obs_sorted.max()
        ax.set_ylim(0, max(ymax_obs, sim_sorted.max()) / 1e3 * 1.15)
        
        if pass_name == list(pass_plot_data.keys())[0] or pass_name == "Fort Saint Phillips":
            ax.legend(loc="lower right", facecolor=BG_AXES, edgecolor=COLOR_SPINE, fontsize=7.5, labelcolor=COLOR_TEXT)

    # Summary Statistics Table
    ax_table = fig_discharge.add_subplot(gs_discharge[1, 3])
    ax_table.axis("off")
    ax_table.set_title("Pass Discharge Fit Metrics", color=COLOR_TEXT, fontsize=12, fontweight="bold", pad=8)
    
    # Build clean matrix for table
    table_data = []
    for _, row in df_pass_stats.iterrows():
        table_data.append([
            row["Pass"],
            f"{row['R2']:.3f}" if not np.isnan(row["R2"]) else "N/A",
            f"{row['RMSE (cfs)']:,.0f}",
            f"{row['Bias (cfs)']:+,.0f}",
            f"{row['NSE']:.3f}" if not np.isnan(row["NSE"]) else "N/A"
        ])
        
    cols = ["Pass Name", "R²", "RMSE (cfs)", "Bias (cfs)", "NSE"]
    
    tab = ax_table.table(
        cellText=table_data,
        colLabels=cols,
        cellLoc="center",
        loc="center",
        bbox=[0, 0.05, 1, 0.9]
    )
    tab.auto_set_font_size(False)
    tab.set_fontsize(7.5)
    
    # Custom format table cells
    for (row_idx, col_idx), cell in tab.get_celld().items():
        cell.set_text_props(color=COLOR_TEXT)
        if row_idx == 0:
            cell.set_facecolor(COLOR_SPINE)
            cell.set_text_props(fontweight="bold")
        else:
            cell.set_facecolor(BG_AXES)
        cell.set_edgecolor(COLOR_GRID)

    fig_discharge.suptitle("Mississippi River Delft3D FM Pass Discharge Calibration",
                           color=COLOR_TEXT, fontsize=16, fontweight="bold", y=0.97)

    out_img_discharge = sim_folder / "calibration_discharge_results.png"
    if "output" in [p.name for p in sim_folder.parents] or sim_folder.name == "output":
        out_img_discharge = sim_folder / "calibration_discharge_results.png"
    elif (sim_folder / "output").exists():
        out_img_discharge = sim_folder / "output" / "calibration_discharge_results.png"

    logger.info("Saving pass discharge figure to %s", out_img_discharge.resolve())
    plt.figure(fig_discharge.number)
    plt.savefig(out_img_discharge, facecolor=BG_FIG, edgecolor="none", dpi=150)
    plt.close(fig_discharge)

    # 9. Premium Visualization - Figure 2 (Low-Flow Velocity Transects)
    logger.info("Constructing low-flow velocity transect figure...")
    n_cols = 4
    n_rows = max(1, math.ceil(len(transect_comparisons) / n_cols))
    fig_velocity = plt.figure(figsize=(20, 4.8 * n_rows), facecolor=BG_FIG)
    gs_velocity = gridspec.GridSpec(n_rows, n_cols, wspace=0.3, hspace=0.35)

    transect_axes = [
        fig_velocity.add_subplot(gs_velocity[r, c], facecolor=BG_AXES)
        for r in range(n_rows)
        for c in range(n_cols)
    ]

    # Low-flow velocity transects
    for ax, comp in zip(transect_axes, transect_comparisons):
        match = comp["match"]
        dist = comp["dist_m"]
        obs_vel = comp["obs_vel"]
        model_profiles = comp["model_profiles"]
        profile_tidx = comp["profile_tidx"]
        model_vel = model_profiles["best"]
        model_vel_plus6 = model_profiles["plus6"]
        model_vel_plus12 = model_profiles["plus12"]
        model_vel_minus6 = model_profiles["minus6"]
        model_vel_minus12 = model_profiles["minus12"]
        m = comp["metrics"]

        t_best = map_times[profile_tidx["best"]].strftime("%m-%d %H:%M")
        t_plus6 = map_times[profile_tidx["plus6"]].strftime("%m-%d %H:%M")
        t_plus12 = map_times[profile_tidx["plus12"]].strftime("%m-%d %H:%M")
        t_minus6 = map_times[profile_tidx["minus6"]].strftime("%m-%d %H:%M")
        t_minus12 = map_times[profile_tidx["minus12"]].strftime("%m-%d %H:%M")
        
        # Plot Profiles
        ax.plot(dist, model_vel, color=COLOR_SIM, linewidth=2.0, label="Model (best)", zorder=4)
        ax.plot(dist, model_vel_plus6, color="#38bdf8", linewidth=1.4, linestyle="--", alpha=0.95,
            label="Model +6 h", zorder=3)
        ax.plot(dist, model_vel_plus12, color="#0ea5e9", linewidth=1.4, linestyle=":", alpha=0.95,
            label="Model +12 h", zorder=3)
        ax.plot(dist, model_vel_minus6, color="#f59e0b", linewidth=1.4, linestyle="--", alpha=0.95,
            label="Model -6 h", zorder=3)
        ax.plot(dist, model_vel_minus12, color="#f97316", linewidth=1.4, linestyle=":", alpha=0.95,
            label="Model -12 h", zorder=3)
        ax.scatter(dist, obs_vel, color=COLOR_OBS, s=15, alpha=0.7, label="Observed", zorder=4)
        
        # Style subplot
        date_formatted = f"{match['date'][:4]}-{match['date'][4:6]}-{match['date'][6:]}"
        ax.set_title(f"Bohemia Transect: {date_formatted}\nQ ~ {match['obs_q_cms']:,.0f} cms",
                     color=COLOR_TEXT, fontsize=10.5, fontweight="bold", pad=6)
        ax.set_xlabel("Distance along transect (m)", color=COLOR_TEXT, fontsize=8.5)
        ax.set_ylabel("Depth-Avg Velocity (m/s)", color=COLOR_TEXT, fontsize=8.5)
        ax.tick_params(colors=COLOR_TEXT, labelsize=8)
        ax.grid(True, color=COLOR_GRID, linestyle=":", alpha=0.5)
        for spine in ax.spines.values():
            spine.set_color(COLOR_SPINE)
            spine.set_linewidth(0.8)
            
        # Display fit statistics
        textstr = (
            f"Model t: {match['matched_model_dt'].strftime('%Y-%m-%d %H:%M')} CST\n"
            f"+6h: {t_plus6} | +12h: {t_plus12} CST\n"
            f"-6h: {t_minus6} | -12h: {t_minus12} CST\n"
            f"RMSE: {m['RMSE']:.3f} m/s\n"
            f"Bias: {m['Bias']:.3f} m/s\n"
            f"Diff: {match['pct_diff']:.1f}%"
        )
        textstr += "\nModel shown at t, +6h, +12h, -6h, -12h"
        props = dict(boxstyle="round,pad=0.3", facecolor=BG_AXES, edgecolor=COLOR_SPINE, alpha=0.85)
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=8.5, color=COLOR_TEXT,
                verticalalignment="top", bbox=props)
        
        combined_model = np.concatenate([
            model_vel,
            model_vel_plus6,
            model_vel_plus12,
            model_vel_minus6,
            model_vel_minus12,
        ])
        finite_model = combined_model[np.isfinite(combined_model)]
        max_model = np.max(finite_model) if finite_model.size > 0 else 0.0
        max_obs = np.max(obs_vel[np.isfinite(obs_vel)]) if np.isfinite(obs_vel).any() else 0.0
        ymax = max(max_obs, max_model)
        ax.set_ylim(0, ymax * 1.2 if ymax > 0 else 1.0)
        if match == selected_matches[0]:
            ax.legend(loc="lower right", facecolor=BG_AXES, edgecolor=COLOR_SPINE, fontsize=7.0, labelcolor=COLOR_TEXT)

    # Hide any unused low-flow transect panels
    for ax in transect_axes[len(transect_comparisons):]:
        ax.axis("off")

    fig_velocity.suptitle("Mississippi River Delft3D FM Low-Flow Velocity Transects",
                          color=COLOR_TEXT, fontsize=16, fontweight="bold", y=0.97)

    out_img_velocity = sim_folder / "calibration_velocity_transects.png"
    if "output" in [p.name for p in sim_folder.parents] or sim_folder.name == "output":
        out_img_velocity = sim_folder / "calibration_velocity_transects.png"
    elif (sim_folder / "output").exists():
        out_img_velocity = sim_folder / "output" / "calibration_velocity_transects.png"

    logger.info("Saving low-flow velocity figure to %s", out_img_velocity.resolve())
    plt.figure(fig_velocity.number)
    plt.savefig(out_img_velocity, facecolor=BG_FIG, edgecolor="none", dpi=150)
    plt.close(fig_velocity)

    # =====================================================================
    # 10. RIVER DISCHARGE CALIBRATION (USGS vs Model Cross-Sections)
    # =====================================================================
    logger.info("=== River Discharge Calibration ===")
    
    discharge_stats = []
    discharge_plot_data = {}
    stage_stats = []
    stage_plot_data = {}
    out_img_river_discharge = None
    out_img_stage = None
    out_img_refraction = None

    # Use decoded NetCDF times directly as they already reflect the real-world calendar period
    real_times = sim_times
    real_start_dt = real_times[0]
    real_end_dt = real_times[-1]
    
    if real_start_dt.year < 2010:
        logger.warning("Simulation starts in year %d (before 2010). Skipping USGS river discharge and RiverGages stage calibration.", real_start_dt.year)
    else:
        # --- 10a. River Discharge at Belle Chasse and Baton Rouge ---
        for xs_name, gage_info in USGS_DISCHARGE_GAGES.items():
            if xs_name not in his_names:
                logger.warning("Cross-section '%s' not found in history file. Skipping.", xs_name)
                continue
            
            xs_idx = his_names.index(xs_name)
            sim_q_cms = np.abs(modeled_discharges[:, xs_idx])
            sim_q_cfs = sim_q_cms * CMS_TO_CFS
            
            # Build hourly model discharge DataFrame
            df_model = pd.DataFrame({
                'datetime': real_times,
                'Model_Q_cfs': sim_q_cfs,
            })
            df_model['datetime'] = df_model['datetime'].dt.floor('h')
            
            # Fetch observed USGS instantaneous discharge
            real_start_str = real_start_dt.strftime('%Y-%m-%d')
            real_end_str = real_end_dt.strftime('%Y-%m-%d')
            
            try:
                # Fetch instantaneous (sub-daily) observations to capture tidal influence
                usgs_raw, _ = nwis.get_iv(
                    sites=gage_info['usgs_site'],
                    parameterCd=gage_info['usgs_param'],
                    start=real_start_str,
                    end=real_end_str,
                )
                usgs_raw = usgs_raw.reset_index()
                date_col = next(c for c in usgs_raw.columns if 'datetime' in c.lower())
                q_col = next(c for c in usgs_raw.columns if gage_info['usgs_param'] in c and not c.endswith('_cd'))
                
                df_usgs = usgs_raw[[date_col, q_col]].copy()
                df_usgs.columns = ['datetime', 'Obs_Q_cfs']
                df_usgs['datetime'] = pd.to_datetime(df_usgs['datetime']).dt.tz_convert('US/Central').dt.tz_localize(None)
                df_usgs = df_usgs.dropna(subset=['Obs_Q_cfs'])
                
                # Resample USGS 15-minute data to hourly mean values to match model output
                df_usgs['datetime_hourly'] = df_usgs['datetime'].dt.floor('h')
                df_usgs_hourly = df_usgs.groupby('datetime_hourly')['Obs_Q_cfs'].mean().reset_index()
                df_usgs_hourly.columns = ['datetime', 'Obs_Q_cfs']
                
                logger.info("  USGS %s (%s): %d instantaneous records retrieved.",
                            gage_info['label'], gage_info['usgs_site'], len(df_usgs))
            except Exception as e:
                logger.error("  Failed to fetch USGS IV data for %s: %s", gage_info['label'], e)
                continue
            
            # Merge model and observed at hourly resolution
            df_merged_hourly = pd.merge(df_model, df_usgs_hourly, on='datetime', how='inner')
            if len(df_merged_hourly) < 12:
                logger.warning("  Only %d overlapping hours for %s. Skipping.", len(df_merged_hourly), xs_name)
                continue
            
            # Compute hourly (tidal influence) metrics
            metrics_hourly = calculate_metrics(df_merged_hourly['Obs_Q_cfs'].values, df_merged_hourly['Model_Q_cfs'].values)
            
            # Aggregate to daily averages for daily trend analysis
            df_merged_hourly['date'] = df_merged_hourly['datetime'].dt.date
            df_merged_daily = df_merged_hourly.groupby('date')[['Obs_Q_cfs', 'Model_Q_cfs']].mean().reset_index()
            metrics_daily = calculate_metrics(df_merged_daily['Obs_Q_cfs'].values, df_merged_daily['Model_Q_cfs'].values)
            
            discharge_stats.append({
                'Station': gage_info['label'],
                'XS Name': xs_name,
                'N': metrics_hourly['N'],
                'R2 (Hourly)': metrics_hourly['R2'],
                'RMSE Hr (cfs)': metrics_hourly['RMSE'],
                'Bias Hr (cfs)': metrics_hourly['Bias'],
                'NSE (Hourly)': metrics_hourly['NSE'],
                'R2 (Daily)': metrics_daily['R2'],
                'RMSE Day (cfs)': metrics_daily['RMSE'],
                'Bias Day (cfs)': metrics_daily['Bias'],
                'NSE (Daily)': metrics_daily['NSE'],
            })
            
            discharge_plot_data[gage_info['label']] = {
                'hourly_dts': df_merged_hourly['datetime'].values,
                'hourly_obs': df_merged_hourly['Obs_Q_cfs'].values,
                'hourly_model': df_merged_hourly['Model_Q_cfs'].values,
                'daily_dates': [datetime.datetime.combine(d, datetime.time()) for d in df_merged_daily['date'].values],
                'daily_obs': df_merged_daily['Obs_Q_cfs'].values,
                'daily_model': df_merged_daily['Model_Q_cfs'].values,
                'metrics_hourly': metrics_hourly,
                'metrics_daily': metrics_daily,
            }
            logger.info("  %s hourly (tidal): R2=%.3f, RMSE=%.0f cfs, NSE=%.3f",
                        gage_info['label'], metrics_hourly['R2'], metrics_hourly['RMSE'], metrics_hourly['NSE'])
            logger.info("  %s daily (trend): R2=%.3f, RMSE=%.0f cfs, NSE=%.3f",
                        gage_info['label'], metrics_daily['R2'], metrics_daily['RMSE'], metrics_daily['NSE'])

        # --- 10b. Generate River Discharge Figure ---
        if discharge_plot_data:
            logger.info("Constructing river discharge calibration figure...")
            n_stations = len(discharge_plot_data)
            fig_rivq = plt.figure(figsize=(10 * n_stations, 5), facecolor=BG_FIG)
            gs_rivq = gridspec.GridSpec(1, n_stations, wspace=0.25)
            
            for col_idx, (label, data) in enumerate(discharge_plot_data.items()):
                ax = fig_rivq.add_subplot(gs_rivq[0, col_idx], facecolor=BG_AXES)
                
                # Plot hourly timeseries with increased opacity and solid lines to show tidal oscillations clearly
                ax.plot(data['hourly_dts'], data['hourly_obs'] / 1e3, color=COLOR_OBS, linewidth=1.2,
                        alpha=0.6, label='Observed Hourly (Tidal)', zorder=2)
                ax.plot(data['hourly_dts'], data['hourly_model'] / 1e3, color=COLOR_SIM, linewidth=1.2,
                        alpha=0.6, label='Model Hourly (Tidal)', zorder=2)
                
                # Plot daily average trends in the foreground as thicker lines
                ax.plot(data['daily_dates'], data['daily_obs'] / 1e3, color=COLOR_OBS, linewidth=2.5,
                        label='Observed Daily Mean', zorder=4)
                ax.plot(data['daily_dates'], data['daily_model'] / 1e3, color=COLOR_SIM, linewidth=2.5,
                        linestyle='--', label='Model Daily Mean', zorder=5)
                
                ax.set_title(f"Mississippi River at {label}",
                             color=COLOR_TEXT, fontsize=13, fontweight='bold', pad=8)
                ax.set_xlabel('Date', color=COLOR_MUTED, fontsize=10)
                ax.set_ylabel('Discharge ($10^3$ cfs)', color=COLOR_MUTED, fontsize=10)
                ax.tick_params(colors=COLOR_TEXT, labelsize=9)
                ax.grid(True, color=COLOR_GRID, linestyle=':', alpha=0.5)
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
                ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
                plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
                for spine in ax.spines.values():
                    spine.set_color(COLOR_SPINE)
                    spine.set_linewidth(0.8)
                
                mh = data['metrics_hourly']
                md = data['metrics_daily']
                textstr = (
                    f"Hourly (Tidal):\n"
                    f"  $R^2$: {mh['R2']:.3f} | NSE: {mh['NSE']:.3f}\n"
                    f"  RMSE: {mh['RMSE']:,.0f} cfs\n"
                    f"Daily Mean:\n"
                    f"  $R^2$: {md['R2']:.3f} | NSE: {md['NSE']:.3f}\n"
                    f"  RMSE: {md['RMSE']:,.0f} cfs\n"
                    f"  Bias: {md['Bias']:+,.0f} cfs"
                )
                props = dict(boxstyle='round,pad=0.3', facecolor=BG_AXES,
                             edgecolor=COLOR_SPINE, alpha=0.85)
                ax.text(0.03, 0.97, textstr, transform=ax.transAxes, fontsize=8.5,
                        color=COLOR_TEXT, verticalalignment='top', bbox=props)
                ax.legend(loc='lower right', facecolor=BG_AXES, edgecolor=COLOR_SPINE,
                          fontsize=8, labelcolor=COLOR_TEXT)
            
            fig_rivq.suptitle('Mississippi River Discharge Calibration (USGS vs. Model)',
                              color=COLOR_TEXT, fontsize=15, fontweight='bold', y=0.98)
            
            out_img_river_discharge = sim_folder / 'calibration_river_discharge.png'
            if (sim_folder / 'output').exists():
                out_img_river_discharge = sim_folder / 'output' / 'calibration_river_discharge.png'
            
            logger.info("Saving river discharge figure to %s", out_img_river_discharge.resolve())
            plt.savefig(out_img_river_discharge, facecolor=BG_FIG, edgecolor='none', dpi=150,
                        bbox_inches='tight')
            plt.close(fig_rivq)

        # =================================================================
        # 11. STAGE CALIBRATION (RiverGages.com vs Model Observation Points)
        # =================================================================
        logger.info("=== Stage Calibration ===")
        
        # Read observation point names and water levels from history file
        try:
            ds_his2 = nc.Dataset(his_file, 'r')
            sn_raw = ds_his2.variables['station_name'][:]
            obs_names = [b''.join(n).decode('utf-8').split('\x00')[0].strip() for n in sn_raw]
            wl_data = ds_his2.variables['waterlevel'][:]  # (time, n_stations), meters NAVD88
            ds_his2.close()
            logger.info("Loaded %d observation points with water level data.", len(obs_names))
        except Exception as e:
            logger.error("Failed to read observation point data: %s", e)
            obs_names = []
            wl_data = None
        
        if wl_data is not None:
            real_start_fmt = real_start_dt.strftime('%Y-%m-%dT%H:%M')
            real_end_fmt = real_end_dt.strftime('%Y-%m-%dT%H:%M')
            
            for obs_name, gage_info in STAGE_GAGES.items():
                if obs_name not in obs_names:
                    logger.warning("Observation point '%s' not in history file. Skipping.", obs_name)
                    continue
                
                obs_idx = obs_names.index(obs_name)
                model_wl_m = wl_data[:, obs_idx]
                model_wl_ft = np.array(model_wl_m, dtype=float) * M_TO_FT
                
                # Fetch observed stage from rivergages.com
                logger.info("Fetching observed stage for %s (site %s)...",
                            gage_info['label'], gage_info['rivergages_site'])
                df_obs_stage = fetch_rivergages_stage(
                    site_code=gage_info['rivergages_site'],
                    variable=gage_info['variable'],
                    start_dt=real_start_fmt,
                    end_dt=real_end_fmt,
                    datum_adj_ft=gage_info['datum_adj_ft'],
                )
                
                if df_obs_stage is None or len(df_obs_stage) < 3:
                    logger.warning("  Insufficient observed stage data for %s.", obs_name)
                    continue
                
                # Build model time series with real-world datetimes
                df_model_wl = pd.DataFrame({
                    'DateTime': real_times,
                    'Model_WL_ft': model_wl_ft,
                })
                df_model_wl = df_model_wl.dropna(subset=['Model_WL_ft'])
                # Filter out obviously bad values (e.g., near-zero initialization)
                df_model_wl = df_model_wl[df_model_wl['Model_WL_ft'].abs() > 1e-6]
                
                # Merge on nearest hour
                df_model_wl['DateTime'] = df_model_wl['DateTime'].dt.floor('h')
                df_obs_stage['DateTime'] = df_obs_stage['DateTime'].dt.floor('h')
                
                df_merged_wl = pd.merge(df_model_wl, df_obs_stage, on='DateTime', how='inner')
                
                # Filter out anomalous stage values outside the physically plausible range
                df_merged_wl = df_merged_wl[
                    (df_merged_wl['Stage_ft_NAVD88'] >= -5) & (df_merged_wl['Stage_ft_NAVD88'] <= 10) &
                    (df_merged_wl['Model_WL_ft'] >= -5) & (df_merged_wl['Model_WL_ft'] <= 10)
                ]
                
                if len(df_merged_wl) < 3:
                    logger.warning("  Only %d overlapping hours for %s. Skipping.", len(df_merged_wl), obs_name)
                    continue
                
                metrics_wl = calculate_metrics(
                    df_merged_wl['Stage_ft_NAVD88'].values,
                    df_merged_wl['Model_WL_ft'].values,
                )
                stage_stats.append({
                    'Station': gage_info['label'],
                    'Obs Point': obs_name,
                    'N': metrics_wl['N'],
                    'R2': metrics_wl['R2'],
                    'RMSE (ft)': metrics_wl['RMSE'],
                    'Bias (ft)': metrics_wl['Bias'],
                    'NSE': metrics_wl['NSE'],
                })
                stage_plot_data[gage_info['label']] = {
                    'datetimes': df_merged_wl['DateTime'].values,
                    'obs_ft': df_merged_wl['Stage_ft_NAVD88'].values,
                    'model_ft': df_merged_wl['Model_WL_ft'].values,
                    'metrics': metrics_wl,
                }
                logger.info("  %s stage: R2=%.3f, RMSE=%.2f ft, Bias=%+.2f ft, NSE=%.3f",
                            gage_info['label'], metrics_wl['R2'], metrics_wl['RMSE'],
                            metrics_wl['Bias'], metrics_wl['NSE'])

        # --- 11b. Generate Stage Calibration Figure ---
        if stage_plot_data:
            logger.info("Constructing stage calibration figure...")
            n_stage = len(stage_plot_data)
            n_cols_stage = min(2, n_stage)
            n_rows_stage = math.ceil(n_stage / n_cols_stage)
            fig_stage = plt.figure(figsize=(10 * n_cols_stage, 5 * n_rows_stage), facecolor=BG_FIG)
            gs_stage = gridspec.GridSpec(n_rows_stage, n_cols_stage, wspace=0.25, hspace=0.35)
            
            for idx, (label, data) in enumerate(stage_plot_data.items()):
                row_s = idx // n_cols_stage
                col_s = idx % n_cols_stage
                ax = fig_stage.add_subplot(gs_stage[row_s, col_s], facecolor=BG_AXES)
                
                dts = pd.to_datetime(data['datetimes'])
                ax.plot(dts, data['obs_ft'], color=COLOR_OBS, linewidth=1.5,
                        alpha=0.8, label='Observed (NAVD88)', zorder=3)
                ax.plot(dts, data['model_ft'], color=COLOR_SIM, linewidth=1.5,
                        alpha=0.8, label='Model', zorder=4)
                
                ax.set_title(f"Stage: Mississippi River at {label}",
                             color=COLOR_TEXT, fontsize=13, fontweight='bold', pad=8)
                ax.set_xlabel('Date', color=COLOR_MUTED, fontsize=10)
                ax.set_ylabel('Water Level (ft NAVD88)', color=COLOR_MUTED, fontsize=10)
                ax.tick_params(colors=COLOR_TEXT, labelsize=9)
                ax.grid(True, color=COLOR_GRID, linestyle=':', alpha=0.5)
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
                ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
                plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
                for spine in ax.spines.values():
                    spine.set_color(COLOR_SPINE)
                    spine.set_linewidth(0.8)
                
                m = data['metrics']
                textstr = (
                    f"$R^2$: {m['R2']:.3f}\n"
                    f"RMSE: {m['RMSE']:.2f} ft\n"
                    f"Bias: {m['Bias']:+.2f} ft\n"
                    f"NSE: {m['NSE']:.3f}\n"
                    f"N: {m['N']}"
                )
                props = dict(boxstyle='round,pad=0.3', facecolor=BG_AXES,
                             edgecolor=COLOR_SPINE, alpha=0.85)
                ax.text(0.03, 0.97, textstr, transform=ax.transAxes, fontsize=9.5,
                        color=COLOR_TEXT, verticalalignment='top', bbox=props)
                ax.legend(loc='lower right', facecolor=BG_AXES, edgecolor=COLOR_SPINE,
                          fontsize=9, labelcolor=COLOR_TEXT)
            
            fig_stage.suptitle('Mississippi River Stage Calibration (RiverGages.com vs. Model)',
                               color=COLOR_TEXT, fontsize=15, fontweight='bold', y=0.98)
            
            out_img_stage = sim_folder / 'calibration_stage.png'
            if (sim_folder / 'output').exists():
                out_img_stage = sim_folder / 'output' / 'calibration_stage.png'
            
            logger.info("Saving stage calibration figure to %s", out_img_stage.resolve())
            plt.savefig(out_img_stage, facecolor=BG_FIG, edgecolor='none', dpi=150,
                        bbox_inches='tight')
            plt.close(fig_stage)

        # --- 11c. Wave Refraction Test Plot ('US_refraction_test') ---
        refraction_xs = ["Belle Chasse XS", "Baton Rouge XS", "Upper 1", "Upper 2", "Upper 3", "Upper 4"]
        missing_xs = [xs for xs in refraction_xs if xs not in his_names]
        if missing_xs:
            logger.warning("Skipping wave refraction test plot. Missing cross-sections in history: %s", missing_xs)
        else:
            logger.info("Constructing wave refraction test plot ('US_refraction_test')...")
            fig_refraction = plt.figure(figsize=(12, 6), facecolor="#ffffff")
            ax = fig_refraction.add_subplot(1, 1, 1, facecolor="#ffffff")
            
            # Grayscale transition: light gray -> black
            colors = ["#cccccc", "#a3a3a3", "#7c7c7c", "#565656", "#2f2f2f", "#000000"]
            
            for xs_name, color in zip(refraction_xs, colors):
                idx = his_names.index(xs_name)
                # Take absolute value of discharge and convert to cfs
                sim_q_cms = np.abs(modeled_discharges[:, idx])
                sim_q_cfs = sim_q_cms * CMS_TO_CFS
                ax.plot(real_times, sim_q_cfs / 1e3, color=color, linewidth=2.0, label=xs_name)
                
            ax.set_title("Wave Refraction Approaching Upstream River Boundary", color="#000000", fontsize=14, fontweight="bold", pad=12)
            ax.set_xlabel("Date", color="#000000", fontsize=11)
            ax.set_ylabel("Discharge ($10^3$ cfs)", color="#000000", fontsize=11)
            ax.tick_params(colors="#000000", labelsize=10)
            ax.grid(True, color="#e2e8f0", linestyle=":", alpha=0.8)
            
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d %H:%M'))
            ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
            
            for spine in ax.spines.values():
                spine.set_color("#a0aec0")
                spine.set_linewidth(1.0)
                
            ax.legend(loc="upper right", facecolor="#ffffff", edgecolor="#a0aec0", fontsize=10, labelcolor="#000000")
            
            out_img_refraction = sim_folder / 'US_refraction_test.png'
            if (sim_folder / 'output').exists():
                out_img_refraction = sim_folder / 'output' / 'US_refraction_test.png'
                
            logger.info("Saving wave refraction test figure to %s", out_img_refraction.resolve())
            plt.savefig(out_img_refraction, facecolor="#ffffff", edgecolor='none', dpi=150,
                        bbox_inches='tight')
            plt.close(fig_refraction)

    # =====================================================================
    # 12. Output Statistics to Console
    # =====================================================================
    print("\n" + "=" * 100)
    print("                     DELFT3D FM HYDRAULICS CALIBRATION STATISTICS")
    print("=" * 100)
    
    # Pass Discharge Statistics
    print("\n--- Pass Discharge Rating Curves ---")
    print(df_pass_stats.to_string(index=False, formatters={
        "R2": lambda x: f"{x:.3f}" if not np.isnan(x) else "N/A",
        "RMSE (cfs)": lambda x: f"{x:,.0f}",
        "Bias (cfs)": lambda x: f"{x:+,.0f}",
        "NSE": lambda x: f"{x:.3f}" if not np.isnan(x) else "N/A"
    }))
    
    # River Discharge Statistics
    if discharge_stats:
        df_discharge_stats = pd.DataFrame(discharge_stats)
        print("\n--- River Discharge (USGS vs. Model) ---")
        print(df_discharge_stats.to_string(index=False, formatters={
            "R2 (Hourly)": lambda x: f"{x:.3f}" if not np.isnan(x) else "N/A",
            "RMSE Hr (cfs)": lambda x: f"{x:,.0f}",
            "Bias Hr (cfs)": lambda x: f"{x:+,.0f}",
            "NSE (Hourly)": lambda x: f"{x:.3f}" if not np.isnan(x) else "N/A",
            "R2 (Daily)": lambda x: f"{x:.3f}" if not np.isnan(x) else "N/A",
            "RMSE Day (cfs)": lambda x: f"{x:,.0f}",
            "Bias Day (cfs)": lambda x: f"{x:+,.0f}",
            "NSE (Daily)": lambda x: f"{x:.3f}" if not np.isnan(x) else "N/A"
        }))
    
    # Stage Statistics
    if stage_stats:
        df_stage_stats = pd.DataFrame(stage_stats)
        print("\n--- Stage Calibration (RiverGages.com vs. Model) ---")
        print(df_stage_stats.to_string(index=False, formatters={
            "R2": lambda x: f"{x:.3f}" if not np.isnan(x) else "N/A",
            "RMSE (ft)": lambda x: f"{x:.2f}",
            "Bias (ft)": lambda x: f"{x:+.2f}",
            "NSE": lambda x: f"{x:.3f}" if not np.isnan(x) else "N/A"
        }))
    
    print("\n" + "=" * 100)
    print("Output figures saved to:")
    print(f"  Pass discharges:    {out_img_discharge.resolve()}")
    print(f"  Velocity transects: {out_img_velocity.resolve()}")
    if out_img_river_discharge:
        print(f"  River discharge:    {out_img_river_discharge.resolve()}")
    if out_img_stage:
        print(f"  Stage calibration:  {out_img_stage.resolve()}")
    if out_img_refraction:
        print(f"  Wave refraction:    {out_img_refraction.resolve()}")
    print()

if __name__ == "__main__":
    main()

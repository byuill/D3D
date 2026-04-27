"""
FlowFM QuickPlot - Python
=========================
Lightweight visualizer for Delft3D-FM (D-Flow FM) output files.
Supports multi-partition map files and history files.

Vertical coordinate types handled automatically:
  2D          – depth-averaged only, no salinity layers
  sigma       – all layers follow the free surface (sigma-coordinates)
  z           – fixed z-level layers
  sigma-z     – z-layers in the deep, sigma layers near the surface

Map products:
  - Water level
  - Depth-averaged velocity magnitude (+ optional quiver overlay)
  - Depth-averaged salinity   (3D models only)
  - Maximum salinity in the water column  (3D models only)
  - Elevation of the 1 ppt isohaline      (3D models only)
  - Elevation of the 9 ppt isohaline      (3D models only)

Time display:
  - Simulation datetime (from file time variable)
  - Morphodynamic datetime (simulation time * MORFAC)

MDU workflow (optional but recommended):
  Open MDU → reads MORFAC, layer type, output-directory path.
  Then open a map / history file — the code already knows what to expect.

General tab: plot any variable at any time step / layer index.
History tab: plot water-balance timeseries.
"""

import re
import os
import glob
import traceback
import configparser
import csv
import threading
from datetime import datetime, timedelta

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import netCDF4 as nc
import numpy as np
import rasterio
from rasterio.transform import rowcol
from scipy import ndimage
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestRegressor
import xarray as xr
import xugrid as xu
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

# ---------------------------------------------------------------------------
# Vertical layer type constants
# ---------------------------------------------------------------------------

LAYER_2D      = "2D"       # depth-averaged only
LAYER_SIGMA   = "sigma"    # all layers are sigma (follow free surface)
LAYER_Z       = "z"        # all layers are fixed z-levels
LAYER_SIGMA_Z = "sigma-z"  # z-layers deep, sigma layers near surface


# ---------------------------------------------------------------------------
# MDU file parser
# ---------------------------------------------------------------------------

def parse_mdu_file(path):
    """
    Parse a D-Flow FM .mdu file (Windows INI format) and return:
      (nested_dict, flat_dict)
    where nested_dict is {section: {key: value}} and flat_dict is
    {key_lower: value} searching all sections.

    Values are stripped of inline comments (after '#' outside quotes).
    Duplicate keys within a section take the last value (strict=False).
    """
    cfg = configparser.RawConfigParser(strict=False)
    cfg.optionxform = str  # preserve original case
    try:
        cfg.read(path, encoding="utf-8-sig")  # handles BOM
    except Exception:
        cfg.read(path, encoding="latin-1")

    nested = {}
    flat   = {}
    for section in cfg.sections():
        nested[section] = {}
        for key, val in cfg.items(section):
            # Strip inline comments
            val = val.split("#")[0].strip()
            nested[section][key] = val
            flat[key.lower()] = val

    return nested, flat


# ---------------------------------------------------------------------------
# Derived-field computation helpers
# ---------------------------------------------------------------------------

def _as_float(arr):
    """Return a plain float64 ndarray, replacing masked values with NaN."""
    arr = np.asarray(arr, dtype=float)
    if hasattr(arr, "filled"):
        arr = arr.filled(np.nan)
    return arr


def compute_layer_elevations(bed_level, water_level, layer_type, layer_geom):
    """
    Compute the elevation of each layer *centre* for every cell.

    Handles all four D-Flow FM vertical coordinate types:

    LAYER_SIGMA
        All interfaces are sigma-coordinates: z = wl + sigma*(wl - bed)
        layer_geom must contain: 'interface_sigma' array (nInterfaces,)

    LAYER_Z
        All interfaces are fixed z-levels, clamped to [bed, wl].
        layer_geom must contain: 'interface_z' array (nInterfaces,)

    LAYER_SIGMA_Z  (mixed)
        Deep layers are fixed z; near-surface layers are sigma.
        layer_geom must contain:
          'interface_sigma_z' (nInterfaces,)  – reference z for all interfaces
          'interface_sigma'   masked array    – sigma values; masked where z

    LAYER_2D
        Returns None (no layers).

    Parameters
    ----------
    bed_level   : (nFaces,)
    water_level : (nFaces,)
    layer_type  : one of LAYER_2D, LAYER_SIGMA, LAYER_Z, LAYER_SIGMA_Z
    layer_geom  : dict with the appropriate arrays (see above)

    Returns
    -------
    z_centers : (nFaces, nLayers)  layer centre elevations [m MSL],
                or None for LAYER_2D.
    """
    if layer_type == LAYER_2D:
        return None

    nFaces = len(bed_level)

    if layer_type == LAYER_SIGMA:
        sigma_int = np.asarray(layer_geom["interface_sigma"], dtype=float)
        n_int = len(sigma_int)
        z_int = np.empty((nFaces, n_int), dtype=float)
        for k in range(n_int):
            z_int[:, k] = water_level + sigma_int[k] * (water_level - bed_level)

    elif layer_type == LAYER_Z:
        z_fix = np.asarray(layer_geom["interface_z"], dtype=float)
        n_int = len(z_fix)
        z_int = np.empty((nFaces, n_int), dtype=float)
        for k in range(n_int):
            z_int[:, k] = np.clip(z_fix[k], bed_level, water_level)

    elif layer_type == LAYER_SIGMA_Z:
        iz    = np.asarray(layer_geom["interface_sigma_z"], dtype=float)
        sigma = np.ma.asarray(layer_geom["interface_sigma"])
        n_int = len(iz)
        sigma_valid = ~np.ma.getmaskarray(sigma)
        z_int = np.empty((nFaces, n_int), dtype=float)
        for k in range(n_int):
            if sigma_valid[k]:
                z_int[:, k] = water_level + float(sigma[k]) * (water_level - bed_level)
            else:
                z_int[:, k] = np.clip(float(iz[k]), bed_level, water_level)

    else:
        raise ValueError(f"Unknown layer_type: {layer_type!r}")

    # Layer centres are mid-points of adjacent interfaces
    return 0.5 * (z_int[:, :-1] + z_int[:, 1:])


def compute_depth_avg_salinity(salinity, water_level, bed_level):
    """
    Depth-averaged salinity (simple vertical mean over active layers).

    Parameters
    ----------
    salinity    : (nFaces, nLayers)
    water_level : (nFaces,)
    bed_level   : (nFaces,)

    Returns
    -------
    da_sal : (nFaces,)  – NaN for dry cells
    """
    sal = _as_float(salinity)
    water_depth = np.maximum(water_level - bed_level, 0.0)

    with np.errstate(all="ignore"):
        da_sal = np.nanmean(sal, axis=-1)

    da_sal[water_depth <= 0] = np.nan
    return da_sal


def compute_isohaline_elevation(salinity, z_centers, threshold,
                                 bed_level, water_level):
    """
    Vectorised computation of the elevation of a salinity isohaline.

    Assumes a salt-wedge structure (high salinity at the bottom).
    For each cell the function locates the *uppermost* crossing where
    salinity drops below `threshold` going from bottom to top, and
    interpolates the elevation of that crossing.

    Parameters
    ----------
    salinity    : (nFaces, nLayers)  – may contain NaN for inactive layers
    z_centers   : (nFaces, nLayers)  – layer centre elevations [m MSL]
    threshold   : float              – isohaline salinity value [ppt]
    bed_level   : (nFaces,)
    water_level : (nFaces,)

    Returns
    -------
    iso_elev : (nFaces,)  – NaN where isohaline is absent
    """
    sal = _as_float(salinity)
    nFaces, nLayers = sal.shape

    result = np.full(nFaces, np.nan, dtype=float)

    # Boolean: salinity >= threshold at each layer
    above = sal >= threshold  # NaN comparisons give False → treated as fresh

    # Iterate from bottom (k=0) to just below top (k=nLayers-2)
    # A crossing is: above at k  AND  below at k+1
    for k in range(nLayers - 1):
        crossing = above[:, k] & ~above[:, k + 1]
        if not np.any(crossing):
            continue
        s1 = sal[:, k]
        s2 = sal[:, k + 1]
        z1 = z_centers[:, k]
        z2 = z_centers[:, k + 1]
        ds = s2 - s1
        safe_ds = np.where(np.abs(ds) > 1e-12, ds, 1.0)
        frac = np.clip((threshold - s1) / safe_ds, 0.0, 1.0)
        z_iso = z1 + frac * (z2 - z1)
        result = np.where(crossing, z_iso, result)

    # Cells where the entire column is saline: isohaline at the surface
    all_above = np.all(above, axis=1)
    result = np.where(all_above, water_level, result)

    # Dry cells get NaN
    dry = water_level <= bed_level
    result[dry] = np.nan
    return result


# ---------------------------------------------------------------------------
# Layer type detection from a NetCDF4 Dataset object
# ---------------------------------------------------------------------------

def _detect_layer_type_from_nc(ds0):
    """
    Inspect an open netCDF4.Dataset and return (layer_type, layer_geom).

    Detection logic
    ---------------
    1. No mesh2d_nLayers dimension  → LAYER_2D
    2. mesh2d_interface_sigma_z present:
         - mesh2d_interface_sigma has NO masked values → LAYER_SIGMA
         - mesh2d_interface_sigma has ALL masked values → LAYER_Z
         - mixed (some masked, some not)              → LAYER_SIGMA_Z
    3. Only mesh2d_interface_sigma present            → LAYER_SIGMA
    4. Only mesh2d_interface_z present               → LAYER_Z
    5. Fallback                                       → LAYER_2D
    """
    vkeys = set(ds0.variables.keys())
    dkeys = set(ds0.dimensions.keys())

    if "mesh2d_nLayers" not in dkeys:
        return LAYER_2D, {}

    # Case: sigma-z (mixed) reference variable is present
    if "mesh2d_interface_sigma_z" in vkeys:
        iz  = ds0.variables["mesh2d_interface_sigma_z"][:]
        iz  = np.asarray(iz.data if hasattr(iz, "data") else iz, dtype=float)

        if "mesh2d_interface_sigma" in vkeys:
            sig = np.ma.asarray(ds0.variables["mesh2d_interface_sigma"][:])
            mask = np.ma.getmaskarray(sig)
            n_masked = int(np.sum(mask))
            n_total  = len(sig)

            if n_masked == 0:
                # All sigma, no z
                return LAYER_SIGMA, {
                    "interface_sigma": np.asarray(
                        sig.data if hasattr(sig, "data") else sig, dtype=float
                    )
                }
            elif n_masked == n_total:
                # All z, no sigma
                return LAYER_Z, {"interface_z": iz}
            else:
                # Genuine sigma-z mix
                return LAYER_SIGMA_Z, {
                    "interface_sigma_z": iz,
                    "interface_sigma":   sig,
                }
        else:
            # sigma_z present but no sigma → treat as z-only
            return LAYER_Z, {"interface_z": iz}

    # Case: only pure sigma
    if "mesh2d_interface_sigma" in vkeys:
        sig = ds0.variables["mesh2d_interface_sigma"][:]
        sig = np.asarray(sig.data if hasattr(sig, "data") else sig, dtype=float)
        return LAYER_SIGMA, {"interface_sigma": sig}

    # Case: only pure z
    if "mesh2d_interface_z" in vkeys:
        iz = ds0.variables["mesh2d_interface_z"][:]
        iz = np.asarray(iz.data if hasattr(iz, "data") else iz, dtype=float)
        return LAYER_Z, {"interface_z": iz}

    # Fallback: treat as 2D even if nLayers exists
    return LAYER_2D, {}


# ---------------------------------------------------------------------------
# Profile Interaction & Window
# ---------------------------------------------------------------------------
class ProfileInteraction:
    """Handles interactive polyline drawing on the matplotlib canvas."""
    def __init__(self, ax, canvas, callback):
        self.ax = ax
        self.canvas = canvas
        self.callback = callback
        self.xs = []
        self.ys = []
        self.line, = ax.plot([], [], 'r--o', lw=2, color="magenta", zorder=100)
        self.cid_press = canvas.mpl_connect('button_press_event', self.on_press)

    def on_press(self, event):
        if event.inaxes != self.ax: return
        if event.button == 1:  # Left click
            if event.dblclick:
                self.finish()
            else:
                self.xs.append(event.xdata)
                self.ys.append(event.ydata)
                self.line.set_data(self.xs, self.ys)
                self.canvas.draw()
        elif event.button == 3:  # Right click
            self.finish()

    def finish(self):
        self.canvas.mpl_disconnect(self.cid_press)
        self.line.remove()
        self.canvas.draw()
        if len(self.xs) >= 2:
            self.callback(self.xs, self.ys)

class ProfileWindow(tk.Toplevel):
    def __init__(self, parent, distances, xs, ys, data, z_centers, z_interfaces, var_name, bed_levels, water_levels, time_str):
        super().__init__(parent)
        self.title(f"Profile: {var_name} ({time_str})")
        self.geometry("900x600")

        self.distances = distances
        self.xs = xs
        self.ys = ys
        self.data = data
        self.z_centers = z_centers
        self.z_interfaces = z_interfaces
        self.var_name = var_name
        self.bed_levels = bed_levels
        self.water_levels = water_levels

        top = ttk.Frame(self)
        top.pack(fill=tk.X, padx=5, pady=5)
        ttk.Button(top, text="Export to CSV...", command=self.export_csv).pack(side=tk.LEFT)

        self.fig = plt.Figure(figsize=(8, 5), tight_layout=True)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        tb_frame = ttk.Frame(self)
        tb_frame.pack(fill=tk.X)
        NavigationToolbar2Tk(self.canvas, tb_frame).update()

        self._plot()

    def _plot(self):
        ax = self.fig.add_subplot(111)
        if self.z_centers is None or self.data.ndim == 1:
            ax.plot(self.distances, self.data, 'b-', lw=2)
            ax.set_ylabel(self.var_name)
        else:
            n_pts, n_layers = self.data.shape
            S_2d = np.tile(self.distances, (n_layers, 1)).T
            Z_2d = self.z_centers
            V_masked = np.ma.masked_invalid(self.data)

            cm = ax.pcolormesh(S_2d.T, Z_2d.T, V_masked.T, shading='nearest', cmap='viridis')
            self.fig.colorbar(cm, ax=ax, label=self.var_name)

            # Draw layer interfaces boundaries
            if self.z_interfaces is not None:
                for k in range(self.z_interfaces.shape[1]):
                    ax.plot(self.distances, self.z_interfaces[:, k], color='black', linewidth=0.5, alpha=0.4)

            ax.plot(self.distances, self.bed_levels, 'k-', linewidth=2, label="Bed Level")
            ax.plot(self.distances, self.water_levels, 'c-', linewidth=2, label="Water Level")
            ax.legend(loc="upper right")
            ax.set_ylabel("Elevation [m MSL]")

        ax.set_xlabel("Distance along profile [m]")
        ax.set_title(f"Profile: {self.var_name}")
        self.canvas.draw()

    def export_csv(self):
        fp = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
        if fp:
            try:
                with open(fp, 'w', newline='') as f:
                    writer = csv.writer(f)
                    if self.z_centers is None or self.data.ndim == 1:
                        writer.writerow(["X_Lon", "Y_Lat", "Distance_m", "BedLevel_m", "WaterLevel_m", f"{self.var_name}"])
                        for i in range(len(self.distances)):
                            writer.writerow([self.xs[i], self.ys[i], self.distances[i], self.bed_levels[i], self.water_levels[i], self.data[i]])
                    else:
                        writer.writerow(["X_Lon", "Y_Lat", "Distance_m", "Layer_Index", "Elevation_m", f"{self.var_name}"])
                        for i in range(len(self.distances)):
                            for k in range(self.data.shape[1]):
                                writer.writerow([self.xs[i], self.ys[i], self.distances[i], k, self.z_centers[i, k], self.data[i, k]])
                messagebox.showinfo("Exported", f"Data exported to {fp}")
            except Exception as e:
                messagebox.showerror("Export Error", str(e))

# ---------------------------------------------------------------------------
# Sample Map Dialog
# ---------------------------------------------------------------------------
class SampleMapDialog(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.title("Sample Map Time Series")
        self.geometry("350x200")
        self.resizable(False, False)
        self.result = None
        self.keep_keys = True
        
        self.transient(parent)
        self.grab_set()

        self.scheme_var = tk.StringVar(value="first_last")
        self.reduce_var = tk.IntVar(value=10)
        self.keep_keys_var = tk.BooleanVar(value=True)

        f1 = ttk.Frame(self, padding=10)
        f1.pack(fill=tk.BOTH, expand=True)

        ttk.Radiobutton(f1, text="First and Last only", variable=self.scheme_var, value="first_last").pack(anchor=tk.W, pady=5)
        
        f2 = ttk.Frame(f1)
        f2.pack(anchor=tk.W, pady=5)
        ttk.Radiobutton(f2, text="Reduce to:", variable=self.scheme_var, value="reduce").pack(side=tk.LEFT)
        ttk.Entry(f2, textvariable=self.reduce_var, width=6).pack(side=tk.LEFT, padx=5)
        ttk.Label(f2, text="time steps").pack(side=tk.LEFT)

        f3 = ttk.Frame(f1)
        f3.pack(anchor=tk.W, pady=5)
        ttk.Checkbutton(f3, text="Keep only key variables (WL, Velocity, Salinity)", variable=self.keep_keys_var).pack(side=tk.LEFT)

        btn_f = ttk.Frame(f1)
        btn_f.pack(fill=tk.X, pady=(15, 0))
        ttk.Button(btn_f, text="Cancel", command=self.destroy).pack(side=tk.RIGHT, padx=5)
        ttk.Button(btn_f, text="OK", command=self.on_ok).pack(side=tk.RIGHT)

    def on_ok(self):
        self.keep_keys = self.keep_keys_var.get()
        if self.scheme_var.get() == "first_last":
            self.result = 2
        else:
            try:
                val = self.reduce_var.get()
                if val < 2:
                    messagebox.showerror("Error", "Number of time steps must be at least 2.")
                    return
                self.result = val
            except ValueError:
                messagebox.showerror("Error", "Please enter a valid integer.")
                return
        self.destroy()


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

class QuickPlotApp:
    """FlowFM visualisation tool."""

    DEFAULT_MORFAC = 1.0

    def __init__(self, root):
        self.root = root
        self.root.title("FlowFM QuickPlot")
        self.root.geometry("1450x900")

        # ── Data state ───────────────────────────────────────────────────────
        self.map_ds = None          # xugrid UgridDataset (merged partitions)
        self.map_files = []
        self.his_ds = None          # xarray Dataset for history file

        # MDU / model configuration
        self.mdu_path        = None    # path to loaded .mdu file
        self.mdu_nested      = {}      # {section: {key: value}}
        self.mdu_flat        = {}      # {key_lower: value} across all sections
        self.mdu_output_dir  = None    # resolved output directory from MDU
        self._mdu_layer_hint = None    # LAYER_* constant parsed from MDU

        # Time
        self.time_values = []       # list[datetime]  – simulation time steps
        self.n_times = 0
        self.t0 = None              # reference epoch (first time step)

        # Vertical coordinate geometry (populated on map load)
        self.layer_type = LAYER_2D  # one of the LAYER_* constants
        self.layer_geom = {}        # dict of geometry arrays for the layer type
        self.n_layers   = 0         # number of layers (0 for 2D)
        self.bed_level  = None      # (nFaces,)

        # ── Tkinter variables ────────────────────────────────────────────────
        self.morfac = tk.DoubleVar(value=self.DEFAULT_MORFAC)
        self.current_tidx = tk.IntVar(value=0)
        self.cmap_var = tk.StringVar(value="viridis")
        self.vmin_var = tk.StringVar(value="auto")
        self.vmax_var = tk.StringVar(value="auto")
        self.show_quiver = tk.BooleanVar(value=False)
        self.quiver_skip = tk.IntVar(value=5)
        self.gen_layer_var = tk.StringVar(value="0")
        self.map_layer_var = tk.IntVar(value=0)

        # Presentation View
        self.presentation_var = tk.StringVar()
        self.presentation_layer = tk.StringVar(value="mean")
        self.presentation_terrain_path = tk.StringVar()
        self.presentation_export_path = tk.StringVar()
        self.presentation_show_hillshade = tk.BooleanVar(value=True)
        self.presentation_use_residuals = tk.BooleanVar(value=True)
        self.presentation_rf_trees = tk.IntVar(value=300)

        self._build_gui()

    def _set_status(self, text, foreground="black"):
        self.lbl_file.config(text=text, foreground=foreground)
        self.root.update_idletasks()

    # =========================================================================
    # GUI construction
    # =========================================================================

    def _build_gui(self):
        # ── Menu bar ─────────────────────────────────────────────────────────
        menubar = tk.Menu(self.root)
        fm = tk.Menu(menubar, tearoff=0)
        fm.add_command(label="Open MDU File…",     command=self.open_mdu)
        fm.add_command(label="Open Map File(s)…",   command=self.open_map)
        fm.add_command(label="Open Map Sampled…",   command=self.open_map_sampled)
        fm.add_command(label="Open History File…",  command=self.open_his)
        fm.add_separator()
        fm.add_command(label="Save Current Plot…",  command=self.save_plot)
        fm.add_separator()
        fm.add_command(label="Exit",                command=self.root.quit)
        menubar.add_cascade(label="File", menu=fm)
        self.root.config(menu=menubar)

        # ── Top toolbar ──────────────────────────────────────────────────────
        top = ttk.Frame(self.root, padding=(5, 3))
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(top, text="Open MDU…",    command=self.open_mdu).pack(side=tk.LEFT, padx=3)
        ttk.Button(top, text="Open Map…",     command=self.open_map).pack(side=tk.LEFT, padx=3)
        ttk.Button(top, text="Open Map Sampled…", command=self.open_map_sampled).pack(side=tk.LEFT, padx=3)
        ttk.Button(top, text="Open History…", command=self.open_his).pack(side=tk.LEFT, padx=3)
        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)

        ttk.Button(top, text="Draw Profile…", command=self.start_profile_draw).pack(side=tk.LEFT, padx=3)

        ttk.Label(top, text="MORFAC:").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.morfac, width=7).pack(side=tk.LEFT, padx=(2, 10))
        ttk.Button(top, text="Save Plot…", command=self.save_plot).pack(side=tk.LEFT, padx=3)

        self.lbl_file = ttk.Label(top, text="No file loaded", foreground="gray")
        self.lbl_file.pack(side=tk.LEFT, padx=12)

        # ── Horizontal paned window (left controls | right plot) ──────────────
        paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        left = ttk.Frame(paned, width=330)
        paned.add(left, weight=0)

        right = ttk.Frame(paned)
        paned.add(right, weight=1)

        # Left: notebook tabs + time panel at bottom
        nb = ttk.Notebook(left)
        nb.pack(fill=tk.BOTH, expand=True)
        self._build_products_tab(nb)
        self._build_presentation_tab(nb)
        self._build_general_tab(nb)
        self._build_his_tab(nb)
        self._build_time_panel(left)

        # Right: matplotlib canvas + toolbar
        self._build_plot_area(right)

    # ── Tab: Map Products ─────────────────────────────────────────────────────

    def _build_products_tab(self, nb):
        frame = ttk.Frame(nb, padding=6)
        nb.add(frame, text="Map Products")

        # Color settings
        cs = ttk.LabelFrame(frame, text="Color settings", padding=5)
        cs.pack(fill=tk.X, pady=(0, 6))

        CMAPS = ["viridis", "plasma", "turbo", "jet", "RdBu_r",
                 "coolwarm", "bwr", "Blues", "Reds", "Greens",
                 "YlGnBu", "magma", "cividis"]
        ttk.Label(cs, text="Colormap:").grid(row=0, column=0, sticky=tk.W)
        ttk.Combobox(cs, textvariable=self.cmap_var, values=CMAPS,
                     width=11, state="readonly").grid(row=0, column=1, padx=4, sticky=tk.W)
        ttk.Label(cs, text="Min:").grid(row=1, column=0, sticky=tk.W)
        ttk.Entry(cs, textvariable=self.vmin_var, width=9).grid(row=1, column=1, padx=4, sticky=tk.W)
        ttk.Label(cs, text="Max:").grid(row=2, column=0, sticky=tk.W)
        ttk.Entry(cs, textvariable=self.vmax_var, width=9).grid(row=2, column=1, padx=4, sticky=tk.W)
        ttk.Button(cs, text="Reset limits",
                   command=lambda: [self.vmin_var.set("auto"),
                                    self.vmax_var.set("auto")]
                   ).grid(row=3, columnspan=2, pady=3)

        # Velocity quiver overlay
        qf = ttk.LabelFrame(frame, text="Velocity vectors", padding=5)
        qf.pack(fill=tk.X, pady=(0, 6))
        ttk.Checkbutton(qf, text="Overlay velocity vectors",
                        variable=self.show_quiver).pack(anchor=tk.W)
        skip_row = ttk.Frame(qf)
        skip_row.pack(fill=tk.X)
        ttk.Label(skip_row, text="Skip every N cells:").pack(side=tk.LEFT)
        ttk.Spinbox(skip_row, textvariable=self.quiver_skip,
                    from_=1, to=100, width=5).pack(side=tk.LEFT, padx=4)

        # Product buttons
        pf = ttk.LabelFrame(frame, text="Plot product at current time step", padding=5)
        pf.pack(fill=tk.X, pady=(0, 4))

        PRODUCTS = [
            ("Water Level  [m MSL]",                    self.plot_water_level),
            ("Depth-Avg Velocity Magnitude  [m/s]",     self.plot_dav),
            ("Depth-Avg Salinity  [ppt]",               self.plot_da_salinity),
            ("Max Salinity in Water Column  [ppt]",     self.plot_max_salinity),
            ("Elevation of 1 ppt Isohaline  [m MSL]",  lambda: self.plot_isohaline(1.0)),
            ("Elevation of 9 ppt Isohaline  [m MSL]",  lambda: self.plot_isohaline(9.0)),
        ]
        for label, cmd in PRODUCTS:
            ttk.Button(pf, text=label, command=cmd).pack(fill=tk.X, pady=2)

        # Layer-specific products
        lf = ttk.LabelFrame(frame, text="Layer-specific Products (3D)", padding=5)
        lf.pack(fill=tk.X, pady=(0, 4))
        
        ttk.Label(lf, text="Layer index (0 = bottom):").pack(anchor=tk.W)
        ttk.Entry(lf, textvariable=self.map_layer_var, width=10).pack(anchor=tk.W, pady=2)
        ttk.Button(lf, text="Velocity Magnitude  [m/s]", command=self.plot_layer_velocity).pack(fill=tk.X, pady=2)
        ttk.Button(lf, text="Salinity  [ppt]", command=self.plot_layer_salinity).pack(fill=tk.X, pady=2)

    # ── Tab: Presentation View ────────────────────────────────────────────────

    def _build_presentation_tab(self, nb):
        frame = ttk.Frame(nb, padding=6)
        nb.add(frame, text="Presentation View")

        info = ttk.LabelFrame(frame, text="Technique", padding=5)
        info.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(
            info,
            text=(
                "Terrain-aware Random Forest + residual IDW correction. "
                "The RF learns nonlinear relationships between model output and terrain, "
                "then residual interpolation preserves local model-consistent patterns."
            ),
            wraplength=280,
            justify=tk.LEFT,
        ).pack(anchor=tk.W)

        select = ttk.LabelFrame(frame, text="Inputs", padding=5)
        select.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(select, text="Variable:").grid(row=0, column=0, sticky=tk.W)
        self.presentation_var_combo = ttk.Combobox(
            select,
            textvariable=self.presentation_var,
            values=[],
            state="readonly",
            width=24,
        )
        self.presentation_var_combo.grid(row=0, column=1, sticky=tk.EW, padx=4, pady=2)
        ttk.Label(select, text="Layer:").grid(row=1, column=0, sticky=tk.W)
        ttk.Entry(select, textvariable=self.presentation_layer, width=10).grid(row=1, column=1, sticky=tk.W, padx=4, pady=2)
        ttk.Label(select, text="Current time step from slider is used.").grid(row=2, column=0, columnspan=2, sticky=tk.W, pady=(2, 0))
        select.columnconfigure(1, weight=1)

        terrain = ttk.LabelFrame(frame, text="Terrain and output raster", padding=5)
        terrain.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(terrain, text="Terrain .tif:").grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(terrain, textvariable=self.presentation_terrain_path).grid(row=0, column=1, sticky=tk.EW, padx=4, pady=2)
        ttk.Button(terrain, text="Browse...", command=self._browse_presentation_terrain).grid(row=0, column=2, padx=2)
        ttk.Label(terrain, text="Export GeoTIFF:").grid(row=1, column=0, sticky=tk.W)
        ttk.Entry(terrain, textvariable=self.presentation_export_path).grid(row=1, column=1, sticky=tk.EW, padx=4, pady=2)
        ttk.Button(terrain, text="Save As...", command=self._browse_presentation_export).grid(row=1, column=2, padx=2)
        terrain.columnconfigure(1, weight=1)

        opts = ttk.LabelFrame(frame, text="Options", padding=5)
        opts.pack(fill=tk.X, pady=(0, 6))
        ttk.Checkbutton(opts, text="Residual IDW correction", variable=self.presentation_use_residuals).grid(row=0, column=0, columnspan=2, sticky=tk.W)
        ttk.Checkbutton(opts, text="Show hillshade underlay", variable=self.presentation_show_hillshade).grid(row=1, column=0, columnspan=2, sticky=tk.W)
        ttk.Label(opts, text="Random forest trees:").grid(row=2, column=0, sticky=tk.W)
        ttk.Spinbox(opts, from_=50, to=1000, increment=50, textvariable=self.presentation_rf_trees, width=8).grid(row=2, column=1, sticky=tk.W, padx=4)

        actions = ttk.LabelFrame(frame, text="Run", padding=5)
        actions.pack(fill=tk.X)
        ttk.Button(actions, text="Generate Presentation View", command=self.run_presentation_view).pack(fill=tk.X, pady=2)
        ttk.Label(
            actions,
            text="Produces a high-resolution raster prediction over the terrain and displays it in the main figure.",
            wraplength=280,
            justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(4, 0))

    # ── Tab: General variable ─────────────────────────────────────────────────

    def _build_general_tab(self, nb):
        frame = ttk.Frame(nb, padding=6)
        nb.add(frame, text="General")

        ttk.Label(frame, text="Variables (map file):").pack(anchor=tk.W)
        listbox_frame = ttk.Frame(frame)
        listbox_frame.pack(fill=tk.BOTH, expand=True)
        self.var_listbox = tk.Listbox(listbox_frame, exportselection=False, height=18)
        vsb = ttk.Scrollbar(listbox_frame, orient=tk.VERTICAL,
                            command=self.var_listbox.yview)
        self.var_listbox.config(yscrollcommand=vsb.set)
        self.var_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.LEFT, fill=tk.Y)

        bottom = ttk.Frame(frame)
        bottom.pack(fill=tk.X, side=tk.BOTTOM, pady=6)
        ttk.Label(bottom, text="Layer index  (integer | 'mean' | 'max'):").pack(anchor=tk.W)
        ttk.Entry(bottom, textvariable=self.gen_layer_var, width=10).pack(anchor=tk.W, pady=2)
        ttk.Button(bottom, text="Plot Selected Variable",
                   command=self.plot_general).pack(fill=tk.X, pady=4)
        ttk.Button(bottom, text="Extract Profile (Draw on Map)",
                   command=self.start_profile_draw).pack(fill=tk.X, pady=2)

    # ── Tab: History ──────────────────────────────────────────────────────────

    def _build_his_tab(self, nb):
        frame = ttk.Frame(nb, padding=6)
        nb.add(frame, text="History")

        ttk.Label(frame, text="Variables (history file):").pack(anchor=tk.W)
        listbox_frame = ttk.Frame(frame)
        listbox_frame.pack(fill=tk.BOTH, expand=True)
        self.his_listbox = tk.Listbox(listbox_frame, exportselection=False, height=18)
        hsb = ttk.Scrollbar(listbox_frame, orient=tk.VERTICAL,
                            command=self.his_listbox.yview)
        self.his_listbox.config(yscrollcommand=hsb.set)
        self.his_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        hsb.pack(side=tk.LEFT, fill=tk.Y)

        bottom = ttk.Frame(frame)
        bottom.pack(fill=tk.X, side=tk.BOTTOM, pady=6)
        ttk.Button(bottom, text="Plot Timeseries",
                   command=self.plot_his_timeseries).pack(fill=tk.X, pady=4)

    # ── Time control panel (bottom of left pane) ──────────────────────────────

    def _build_time_panel(self, parent):
        tf = ttk.LabelFrame(parent, text="Time Control", padding=5)
        tf.pack(fill=tk.X, side=tk.BOTTOM, pady=5)

        self.time_slider = ttk.Scale(tf, from_=0, to=0, orient=tk.HORIZONTAL,
                                     variable=self.current_tidx,
                                     command=self._on_slider_move)
        self.time_slider.pack(fill=tk.X, pady=3)

        nav = ttk.Frame(tf)
        nav.pack(fill=tk.X)
        ttk.Button(nav, text="|<",  width=3,
                   command=lambda: self._jump_to(0)).pack(side=tk.LEFT)
        ttk.Button(nav, text="<",   width=3,
                   command=lambda: self._step(-1)).pack(side=tk.LEFT)
        ttk.Button(nav, text=">",   width=3,
                   command=lambda: self._step(+1)).pack(side=tk.LEFT)
        ttk.Button(nav, text=">|",  width=3,
                   command=lambda: self._jump_to(max(0, self.n_times - 1))).pack(side=tk.LEFT)
        ttk.Label(nav, text="  Step:").pack(side=tk.LEFT)
        self.tidx_entry = ttk.Entry(nav, width=6)
        self.tidx_entry.insert(0, "0")
        self.tidx_entry.pack(side=tk.LEFT, padx=3)
        ttk.Button(nav, text="Go", width=3,
                   command=self._jump_from_entry).pack(side=tk.LEFT)

        self.lbl_simtime   = ttk.Label(tf, text="Sim time:   --",  foreground="navy")
        self.lbl_morphtime = ttk.Label(tf, text="Morph time: --",  foreground="darkgreen")
        self.lbl_simtime.pack(anchor=tk.W)
        self.lbl_morphtime.pack(anchor=tk.W)

    # ── Plot area (right pane) ────────────────────────────────────────────────

    def _build_plot_area(self, parent):
        self.fig = plt.Figure(figsize=(9, 7), tight_layout=True)
        self.ax  = self.fig.add_subplot(111)

        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        tb_frame = ttk.Frame(parent)
        tb_frame.pack(fill=tk.X)
        NavigationToolbar2Tk(self.canvas, tb_frame).update()

    # =========================================================================
    # File loading
    # =========================================================================

    def open_mdu(self):
        fp = filedialog.askopenfilename(
            title="Select MDU File",
            filetypes=[("MDU files", "*.mdu"), ("All files", "*.*")]
        )
        if fp:
            self._load_mdu(fp)

    def _load_mdu(self, path):
        """Parse an MDU file and extract MORFAC, layer type hint, and output dir."""
        try:
            nested, flat = parse_mdu_file(path)
            self.mdu_path   = path
            self.mdu_nested = nested
            self.mdu_flat   = flat

            mdu_dir = os.path.dirname(os.path.abspath(path))

            # ── MORFAC ────────────────────────────────────────────────────
            # D-Flow FM key is MorFac or morfac inside [morphology] section
            morfac_val = 1.0
            for key in ("MorFac", "morfac", "Morfac"):
                if key.lower() in flat:
                    try:
                        morfac_val = float(flat[key.lower()])
                        break
                    except ValueError:
                        pass
            self.morfac.set(morfac_val)

            # ── Output directory ──────────────────────────────────────────
            out_dir_rel = flat.get("outputdir", "output")
            self.mdu_output_dir = os.path.normpath(
                os.path.join(mdu_dir, out_dir_rel)
            )

            # ── Layer type hint ───────────────────────────────────────────
            # Layertype 1=sigma, 2=sigma-z, 3=z  (D-Flow FM convention)
            lt_val = flat.get("layertype", "").strip()
            lt_map = {"1": LAYER_SIGMA, "2": LAYER_SIGMA_Z, "3": LAYER_Z, "0": LAYER_2D}
            self._mdu_layer_hint = lt_map.get(lt_val, None)

            kmx = flat.get("kmx", "0").strip()
            kmx_int = int(kmx) if kmx.isdigit() else 0
            if kmx_int == 0:
                self._mdu_layer_hint = LAYER_2D

            # ── Update status label ───────────────────────────────────────
            info_parts = [
                f"MDU: {os.path.basename(path)}",
                f"MORFAC={morfac_val:.2f}",
                f"Kmx={kmx_int}",
                f"OutputDir={out_dir_rel}",
            ]
            if lt_val:
                info_parts.append(f"Layertype={lt_val}")
            self.lbl_file.config(
                text="  |  ".join(info_parts),
                foreground="darkgreen"
            )

            # Offer to auto-open the output map files
            if self.mdu_output_dir and os.path.isdir(self.mdu_output_dir):
                maps = sorted(glob.glob(
                    os.path.join(self.mdu_output_dir, "*_map.nc")
                ))
                if maps and messagebox.askyesno(
                    "Map files found",
                    f"Found {len(maps)} map file(s) in output directory.\n"
                    f"Open them now?"
                ):
                    self._start_map_load(maps)

        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Error loading MDU", str(e))

    def open_map(self):
        filepaths = filedialog.askopenfilenames(
            title="Select Map File(s)",
            filetypes=[("NetCDF files", "*.nc"), ("All files", "*.*")]
        )
        if filepaths:
            self._start_map_load(list(filepaths))

    def open_map_sampled(self):
        filepaths = filedialog.askopenfilenames(
            title="Select Map File(s)",
            filetypes=[("NetCDF files", "*.nc"), ("All files", "*.*")]
        )
        if filepaths:
            dialog = SampleMapDialog(self.root)
            self.root.wait_window(dialog)
            if dialog.result is not None:
                self._start_map_load(list(filepaths), sample_n=dialog.result, keep_keys=dialog.keep_keys)

    def open_his(self):
        fp = filedialog.askopenfilename(
            title="Select History File",
            filetypes=[("NetCDF files", "*.nc"), ("All files", "*.*")]
        )
        if fp:
            self._load_his(fp)

    def _normalize_map_selection(self, filepaths):
        """Return map files only; auto-expand sibling partitions for one file."""
        map_files = [
            fp for fp in filepaths
            if re.search(r"(_map|_sampled)\.nc$", os.path.basename(fp), flags=re.IGNORECASE)
        ]
        if not map_files:
            raise ValueError("No map files selected. Please select one or more '*_map.nc' or '*_sampled.nc' files.")

        # If exactly one partition is selected, auto-include sibling partitions.
        if len(map_files) == 1:
            fp = map_files[0]
            m = re.search(r"_(\d{4})(_map\.nc|_map_sampled\.nc|_sampled\.nc)$", fp, flags=re.IGNORECASE)
            if m:
                base = fp[:m.start()]
                suffix = m.group(2)
                sibs = sorted(glob.glob(f"{base}_*{suffix}"))
                if len(sibs) > 1:
                    map_files = sibs

        return sorted(map_files)

    def _start_map_load(self, filepaths, sample_n=None, keep_keys=False):
        """Start map loading in a worker thread to keep the GUI responsive."""
        self._set_status("Loading map files: preparing selection...", "orange")
        worker = threading.Thread(
            target=self._load_map_worker,
            args=(list(filepaths), sample_n, keep_keys),
            daemon=True,
        )
        worker.start()

    def _load_map_worker(self, filepaths, sample_n=None, keep_keys=False):
        """Background worker for map loading; all Tk updates run via root.after."""
        try:
            self.root.after(0, lambda: self._set_status("Loading map files: filtering selection...", "orange"))
            map_files = self._normalize_map_selection(filepaths)

            if sample_n is not None:
                self.root.after(0, lambda: self._set_status("Sampling: finding time dimension...", "orange"))
                with nc.Dataset(map_files[0]) as ds0:
                    n_total_times = len(ds0.dimensions["time"]) if "time" in ds0.dimensions else 1

                if n_total_times > sample_n:
                    # Create index array ensuring equal spacing and including exactly first & last
                    indices = np.unique(np.linspace(0, n_total_times - 1, sample_n).round().astype(int))
                    sampled_files = []
                    for i, fp in enumerate(map_files):
                        self.root.after(0, lambda i=i, num=len(map_files): self._set_status(
                            f"Sampling: subsetting file {i+1}/{num}...", "orange"
                        ))
                        
                        # Define output sampled filepath
                        dirname, basename = os.path.split(fp)
                        name, ext = os.path.splitext(basename)
                        new_fp = os.path.join(dirname, f"{name}_sampled{ext}")
                        
                        # Load, subset along time, and save back to netcdf
                        with xr.open_dataset(fp, decode_times=False) as ds_part:
                            ds_part_sub = ds_part.isel(time=indices)
                            
                            if keep_keys:
                                key_vars = {
                                    "mesh2d_s1", "mesh2d_ucxa", "mesh2d_ucya",
                                    "mesh2d_ucmaga", "mesh2d_sa1", "mesh2d_salinity",
                                    "mesh2d_flowelem_bl"
                                }
                                to_drop = [
                                    v for v in ds_part_sub.data_vars
                                    if "time" in ds_part_sub[v].dims and v not in key_vars
                                ]
                                ds_part_sub = ds_part_sub.drop_vars(to_drop)
                                
                            ds_part_sub.to_netcdf(new_fp)
                            
                        sampled_files.append(new_fp)
                    
                    map_files = sampled_files

            self.root.after(0, lambda: self._set_status("Loading map files: opening dataset(s)...", "orange"))
            if len(map_files) > 1:
                parts = [xu.open_dataset(fp, engine="netcdf4") for fp in map_files]
                self.root.after(0, lambda: self._set_status("Loading map files: merging partitions...", "orange"))
                map_ds = xu.merge_partitions(parts)
            else:
                map_ds = xu.open_dataset(map_files[0], engine="netcdf4")

            self.root.after(0, lambda: self._set_status("Loading map files: reading metadata...", "orange"))
            with nc.Dataset(map_files[0]) as ds0:
                t_var = ds0.variables["time"]
                raw = nc.num2date(t_var[:], t_var.units, calendar="proleptic_gregorian")
                time_values = [
                    datetime(t.year, t.month, t.day, t.hour, t.minute, t.second)
                    for t in raw
                ]
                t0 = time_values[0]
                n_times = len(time_values)

                layer_type, layer_geom = _detect_layer_type_from_nc(ds0)
                n_layers = (
                    len(ds0.dimensions["mesh2d_nLayers"])
                    if "mesh2d_nLayers" in ds0.dimensions
                    else 0
                )

            bed_level = np.array(map_ds["mesh2d_flowelem_bl"].values, dtype=float)
            data_vars = sorted(str(k) for k in map_ds.data_vars)

            payload = {
                "map_files": map_files,
                "map_ds": map_ds,
                "time_values": time_values,
                "t0": t0,
                "n_times": n_times,
                "layer_type": layer_type,
                "layer_geom": layer_geom,
                "n_layers": n_layers,
                "bed_level": bed_level,
                "data_vars": data_vars,
            }
            self.root.after(0, lambda p=payload: self._on_map_loaded(p))
        except Exception as e:
            traceback.print_exc()
            self.root.after(0, lambda msg=str(e): self._on_map_load_failed(msg))

    def _update_map_status(self):
        if not self.map_ds:
            return
        self._set_status(
            text=(f"{len(self.map_files)} partition(s)  |  "
                  f"{self.n_times} time steps  |  "
                  f"{len(self.bed_level):,} cells  |  "
                  f"layer type: {self.layer_type}  "
                  f"({'2D' if self.n_layers == 0 else str(self.n_layers) + ' layers'})"),
            foreground="black",
        )

    def _on_map_loaded(self, payload):
        """Apply worker results to app state and refresh widgets."""
        self.map_files = payload["map_files"]
        self.map_ds = payload["map_ds"]
        self.time_values = payload["time_values"]
        self.t0 = payload["t0"]
        self.n_times = payload["n_times"]
        self.layer_type = payload["layer_type"]
        self.layer_geom = payload["layer_geom"]
        self.n_layers = payload["n_layers"]
        self.bed_level = payload["bed_level"]

        self.time_slider.config(from_=0, to=max(0, self.n_times - 1))
        self._jump_to(0)

        self.var_listbox.delete(0, tk.END)
        for v in payload["data_vars"]:
            self.var_listbox.insert(tk.END, v)

        self._refresh_variable_selectors(payload["data_vars"])
        self._update_map_status()

    def _on_map_load_failed(self, msg):
        messagebox.showerror("Error loading map", msg)
        self._set_status("Load failed", "red")

    def _refresh_variable_selectors(self, data_vars):
        values = list(data_vars)
        if hasattr(self, "presentation_var_combo"):
            self.presentation_var_combo["values"] = values
            if values and self.presentation_var.get() not in values:
                preferred = "mesh2d_s1" if "mesh2d_s1" in values else values[0]
                self.presentation_var.set(preferred)

    def _browse_presentation_terrain(self):
        fp = filedialog.askopenfilename(
            title="Select terrain raster",
            filetypes=[("GeoTIFF", "*.tif *.tiff"), ("All files", "*.*")],
        )
        if fp:
            self.presentation_terrain_path.set(fp)
            if not self.presentation_export_path.get().strip():
                stem = os.path.splitext(os.path.basename(fp))[0]
                default_out = os.path.join(
                    os.path.dirname(fp),
                    f"{stem}_presentation.tif",
                )
                self.presentation_export_path.set(default_out)

    def _browse_presentation_export(self):
        fp = filedialog.asksaveasfilename(
            title="Save presentation raster as",
            defaultextension=".tif",
            filetypes=[("GeoTIFF", "*.tif"), ("All files", "*.*")],
        )
        if fp:
            self.presentation_export_path.set(fp)

    def _load_his(self, fp):
        """Load a history NetCDF file."""
        try:
            self.his_ds = xr.open_dataset(fp, engine="netcdf4")
            self.his_listbox.delete(0, tk.END)
            for v in sorted(str(k) for k in self.his_ds.data_vars):
                self.his_listbox.insert(tk.END, v)
            messagebox.showinfo("History loaded", os.path.basename(fp))
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Error loading history", str(e))

    # =========================================================================
    # Time navigation
    # =========================================================================

    def _on_slider_move(self, val):
        self._update_time_labels(int(float(val)))

    def _step(self, delta):
        new = max(0, min(self.n_times - 1, self.current_tidx.get() + delta))
        self._jump_to(new)

    def _jump_to(self, idx):
        idx = int(max(0, min(self.n_times - 1, idx)))
        self.current_tidx.set(idx)
        self.tidx_entry.delete(0, tk.END)
        self.tidx_entry.insert(0, str(idx))
        self._update_time_labels(idx)

    def _jump_from_entry(self):
        try:
            self._jump_to(int(self.tidx_entry.get()))
        except ValueError:
            messagebox.showerror("Bad input", "Enter an integer time step index.")

    def _update_time_labels(self, tidx):
        if not self.time_values:
            return
        tidx    = int(tidx)
        sim_t   = self.time_values[tidx]
        morfac  = self.morfac.get()
        elapsed = (sim_t - self.t0).total_seconds()
        morph_t = self.t0 + timedelta(seconds=elapsed * morfac)

        self.lbl_simtime.config(
            text=f"Sim time:   {sim_t.strftime('%Y-%m-%d  %H:%M')}"
                 f"  (step {tidx}/{self.n_times - 1})"
        )
        self.lbl_morphtime.config(
            text=f"Morph time: {morph_t.strftime('%Y-%m-%d  %H:%M')}"
                 f"  (MORFAC={morfac:.2f})"
        )

    def _get_tidx(self):
        return int(self.current_tidx.get())

    def _time_title(self):
        """One-line title string with sim + morph time."""
        if not self.time_values:
            return ""
        tidx    = self._get_tidx()
        sim_t   = self.time_values[tidx]
        morfac  = self.morfac.get()
        elapsed = (sim_t - self.t0).total_seconds()
        morph_t = self.t0 + timedelta(seconds=elapsed * morfac)
        return (f"Sim: {sim_t.strftime('%Y-%m-%d %H:%M')}"
                f"  |  Morph: {morph_t.strftime('%Y-%m-%d %H:%M')}"
                f"  (MORFAC={morfac:.2f})")

    # =========================================================================
    # Data access helpers
    # =========================================================================

    def _check_map(self):
        if self.map_ds is None:
            messagebox.showwarning("No map data", "Open a map file first.")
            return False
        return True

    def _get_face_field(self, var_name, tidx=None):
        """Return numpy (nFaces,) or (nFaces, nLayers) array for one time step."""
        if tidx is None:
            tidx = self._get_tidx()
        return np.array(self.map_ds[var_name].isel(time=tidx).values, dtype=float)

    def _color_args(self, default_cmap=None):
        """Return (cmap, vmin, vmax) from the UI, with None for 'auto'."""
        cmap = self.cmap_var.get() if default_cmap is None else default_cmap
        if self.cmap_var.get() != "viridis":   # user changed the default
            cmap = self.cmap_var.get()
        try:
            vmin = float(self.vmin_var.get())
        except ValueError:
            vmin = None
        try:
            vmax = float(self.vmax_var.get())
        except ValueError:
            vmax = None
        return cmap, vmin, vmax

    def _get_salinity_var(self):
        for v in ["mesh2d_sa1", "mesh2d_salinity", "sa1", "salinity"]:
            if v in self.map_ds:
                return v
        return None

    def _to_face_data_array(self, da):
        """Convert a variable to face-based data when possible."""
        grid = self.map_ds.ugrid.grid
        if not da.dims:
            raise ValueError("Selected variable has no dimensions.")

        if grid.face_dimension in da.dims:
            return da

        if hasattr(da, "ugrid") and hasattr(da.ugrid, "to_face"):
            return da.ugrid.to_face()

        if grid.node_dimension in da.dims:
            node_axis = da.dims.index(grid.node_dimension)
            moved = np.moveaxis(np.asarray(da.values, dtype=float), node_axis, 0)
            fn_conn = grid.face_node_connectivity
            fill_val = grid.fill_value
            face_shape = (fn_conn.shape[0],) + moved.shape[1:]
            face_data = np.full(face_shape, np.nan, dtype=float)
            for i, nodes in enumerate(fn_conn):
                valid = nodes[nodes != fill_val]
                if len(valid) > 0:
                    face_data[i] = np.nanmean(moved[valid], axis=0)
            dims = [grid.face_dimension] + [d for d in da.dims if d != grid.node_dimension]
            return xr.DataArray(face_data, dims=dims, attrs=da.attrs, name=da.name)

        raise ValueError(
            f"Variable '{da.name or 'unknown'}' is not face-based and could not be converted automatically."
        )

    def _extract_face_field_from_var(self, var_name, tidx=None, layer_spec="0"):
        """Return (data_1d, title) for a selected variable/time/layer on faces."""
        if tidx is None:
            tidx = self._get_tidx()

        da = self.map_ds[var_name]
        if "time" in da.dims:
            da = da.isel(time=tidx)

        layer_dim = next(
            (d for d in da.dims if "layer" in d.lower() or d.endswith("nLayers")),
            None,
        )
        if layer_dim is not None:
            spec = str(layer_spec).strip().lower()
            if spec == "mean":
                da = da.mean(dim=layer_dim)
            elif spec == "max":
                da = da.max(dim=layer_dim)
            else:
                try:
                    lidx = int(spec)
                except ValueError:
                    lidx = 0
                lidx = max(0, min(da.sizes[layer_dim] - 1, lidx))
                da = da.isel({layer_dim: lidx})

        da = self._to_face_data_array(da)
        data = np.asarray(da.values, dtype=float)
        if data.ndim != 1:
            raise ValueError(
                f"Variable '{var_name}' is still {data.ndim}D after selection. Choose a single layer or use 'mean'/'max'."
            )

        long_name = da.attrs.get("long_name", var_name)
        units = da.attrs.get("units", "")
        title = f"{long_name}  [{units}]" if units else long_name
        return data, title

    def _compute_terrain_feature_stack(self, dem, transform):
        """Return feature cube [elev, slope, gx, gy, curvature, tpi, aspect_sin, aspect_cos]."""
        valid = np.isfinite(dem)
        if not np.any(valid):
            raise ValueError("Terrain raster does not contain any valid elevation values.")

        dem_work = dem.astype(float).copy()
        dem_work[~valid] = float(np.nanmedian(dem_work[valid]))
        dx = abs(transform.a) if transform.a else 1.0
        dy = abs(transform.e) if transform.e else 1.0

        gy, gx = np.gradient(dem_work, dy, dx)
        slope = np.hypot(gx, gy)
        aspect = np.arctan2(gy, gx)
        curvature = ndimage.laplace(dem_work)
        smooth = ndimage.gaussian_filter(dem_work, sigma=3)
        tpi = dem_work - smooth

        feats = np.stack(
            [
                dem_work,
                slope,
                gx,
                gy,
                curvature,
                tpi,
                np.sin(aspect),
                np.cos(aspect),
            ],
            axis=-1,
        )
        feats[~valid] = np.nan
        return feats

    def _compute_hillshade(self, dem, transform, azdeg=315.0, altdeg=45.0):
        valid = np.isfinite(dem)
        if not np.any(valid):
            return np.zeros_like(dem, dtype=float)
        dem_work = dem.astype(float).copy()
        dem_work[~valid] = float(np.nanmedian(dem_work[valid]))
        dx = abs(transform.a) if transform.a else 1.0
        dy = abs(transform.e) if transform.e else 1.0
        gy, gx = np.gradient(dem_work, dy, dx)
        slope = np.pi / 2.0 - np.arctan(np.hypot(gx, gy))
        aspect = np.arctan2(-gx, gy)
        az = np.deg2rad(azdeg)
        alt = np.deg2rad(altdeg)
        hs = np.sin(alt) * np.sin(slope) + np.cos(alt) * np.cos(slope) * np.cos(az - aspect)
        hs = np.clip(hs, 0.0, 1.0)
        hs[~valid] = np.nan
        return hs

    def _predict_residual_idw(self, sample_xy, residuals, target_xy, k=8, power=2.0):
        tree = cKDTree(sample_xy)
        k = min(k, len(sample_xy))
        dist, idx = tree.query(target_xy, k=k)
        if k == 1:
            dist = dist[:, None]
            idx = idx[:, None]
        weights = 1.0 / np.maximum(dist, 1.0e-6) ** power
        weighted = np.sum(weights * residuals[idx], axis=1) / np.sum(weights, axis=1)
        return weighted

    def run_presentation_view(self):
        if not self._check_map():
            return
        terrain_path = self.presentation_terrain_path.get().strip()
        if not terrain_path:
            messagebox.showwarning("Missing input", "Select a terrain .tif file first.")
            return
        var_name = self.presentation_var.get().strip()
        if not var_name:
            messagebox.showwarning("Missing variable", "Select a map variable for Presentation View.")
            return

        config = {
            "var_name": var_name,
            "layer_spec": self.presentation_layer.get().strip() or "0",
            "tidx": self._get_tidx(),
            "terrain_path": terrain_path,
            "export_path": self.presentation_export_path.get().strip(),
            "use_residuals": bool(self.presentation_use_residuals.get()),
            "n_trees": max(50, int(self.presentation_rf_trees.get())),
        }

        worker = threading.Thread(target=self._presentation_worker, args=(config,), daemon=True)
        worker.start()

    def _presentation_worker(self, config):
        try:
            var_name = config["var_name"]
            layer_spec = config["layer_spec"]
            tidx = config["tidx"]
            terrain_path = config["terrain_path"]
            export_path = config["export_path"]
            use_residuals = config["use_residuals"]
            n_trees = config["n_trees"]

            self.root.after(0, lambda: self._set_status("Presentation View: extracting model field...", "orange"))
            face_values, field_title = self._extract_face_field_from_var(var_name, tidx=tidx, layer_spec=layer_spec)
            face_x = np.asarray(self.map_ds["mesh2d_face_x"].values, dtype=float)
            face_y = np.asarray(self.map_ds["mesh2d_face_y"].values, dtype=float)

            self.root.after(0, lambda: self._set_status("Presentation View: reading terrain raster...", "orange"))
            with rasterio.open(terrain_path) as src:
                dem = src.read(1, masked=True).filled(np.nan).astype(float)
                transform = src.transform
                crs = src.crs
                bounds = src.bounds
                profile = src.profile.copy()

            self.root.after(0, lambda: self._set_status("Presentation View: deriving terrain features...", "orange"))
            feat_stack = self._compute_terrain_feature_stack(dem, transform)
            hillshade = self._compute_hillshade(dem, transform)

            rows, cols = rowcol(transform, face_x, face_y)
            rows = np.asarray(rows)
            cols = np.asarray(cols)
            in_bounds = (
                (rows >= 0) & (rows < dem.shape[0]) &
                (cols >= 0) & (cols < dem.shape[1])
            )
            if not np.any(in_bounds):
                raise ValueError("Model face centers do not overlap the selected terrain raster.")

            sample_feats = feat_stack[rows[in_bounds], cols[in_bounds], :]
            sample_vals = face_values[in_bounds]
            sample_xy = np.column_stack([face_x[in_bounds], face_y[in_bounds]])
            finite_mask = np.isfinite(sample_feats).all(axis=1) & np.isfinite(sample_vals)
            if np.sum(finite_mask) < 20:
                raise ValueError("Not enough valid overlapping terrain/model samples to build a presentation view.")

            X_train = sample_feats[finite_mask]
            y_train = sample_vals[finite_mask]
            train_xy = sample_xy[finite_mask]

            self.root.after(0, lambda: self._set_status("Presentation View: training terrain-aware model...", "orange"))
            model = RandomForestRegressor(
                n_estimators=n_trees,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1,
            )
            model.fit(X_train, y_train)
            resid = y_train - model.predict(X_train)

            valid_raster = np.isfinite(feat_stack).all(axis=2)
            rr, cc = np.where(valid_raster)
            X_pred = feat_stack[rr, cc, :]

            self.root.after(0, lambda: self._set_status("Presentation View: predicting high-resolution raster...", "orange"))
            pred = np.empty(len(rr), dtype=float)
            chunk = 200000
            for start in range(0, len(rr), chunk):
                stop = min(start + chunk, len(rr))
                pred[start:stop] = model.predict(X_pred[start:stop])

            if use_residuals and len(train_xy) >= 3:
                xs, ys = rasterio.transform.xy(transform, rr, cc)
                target_xy = np.column_stack([np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)])
                self.root.after(0, lambda: self._set_status("Presentation View: interpolating residuals...", "orange"))
                resid_corr = np.empty(len(rr), dtype=float)
                for start in range(0, len(rr), chunk):
                    stop = min(start + chunk, len(rr))
                    resid_corr[start:stop] = self._predict_residual_idw(
                        train_xy,
                        resid,
                        target_xy[start:stop],
                    )
                pred = pred + resid_corr

            result = np.full(dem.shape, np.nan, dtype=float)
            result[rr, cc] = pred

            if export_path:
                out_profile = profile.copy()
                out_profile.update(dtype="float32", count=1, nodata=np.nan, compress="deflate")
                with rasterio.open(export_path, "w", **out_profile) as dst:
                    dst.write(result.astype(np.float32), 1)

            payload = {
                "result": result,
                "hillshade": hillshade,
                "bounds": bounds,
                "title": field_title,
                "terrain_path": terrain_path,
                "export_path": export_path,
                "method": "Terrain-aware RF + residual IDW",
                "feature_importance": getattr(model, "feature_importances_", None),
            }
            self.root.after(0, lambda p=payload: self._on_presentation_ready(p))
        except Exception as e:
            traceback.print_exc()
            self.root.after(0, lambda msg=str(e): self._on_presentation_failed(msg))

    def _on_presentation_ready(self, payload):
        self.fig.clf()
        self.ax = self.fig.add_subplot(111)
        bounds = payload["bounds"]
        extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]

        if self.presentation_show_hillshade.get():
            self.ax.imshow(payload["hillshade"], extent=extent, origin="upper", cmap="gray", alpha=0.45)

        cmap, vmin, vmax = self._color_args()
        im = self.ax.imshow(
            payload["result"],
            extent=extent,
            origin="upper",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            alpha=0.92,
        )
        self.fig.colorbar(im, ax=self.ax, label=payload["title"])
        self.ax.set_title(
            f"Presentation View: {payload['title']}\n{self._time_title()}\n{payload['method']}",
            fontsize=9,
        )
        self.ax.set_xlabel("X [m]")
        self.ax.set_ylabel("Y [m]")
        self.ax.set_aspect("equal", adjustable="box")
        self.canvas.draw()

        msg = "Presentation View ready"
        if payload["export_path"]:
            msg += f" | saved: {os.path.basename(payload['export_path'])}"
        self._set_status(msg, "darkgreen")

    def _on_presentation_failed(self, msg):
        messagebox.showerror("Presentation View error", msg)
        self._set_status("Presentation View failed", "red")

    # =========================================================================
    # Plotting core
    # =========================================================================

    def _make_ugrid_da(self, data, name="field"):
        """Wrap a (nFaces,) numpy array in a UgridDataArray using the map grid."""
        grid     = self.map_ds.ugrid.grids[0]
        face_dim = grid.face_dimension
        xr_da    = xr.DataArray(
            np.asarray(data, dtype=float), dims=[face_dim], name=name
        )
        return xu.UgridDataArray(xr_da, grid)

    def _plot_face_field(self, data, title, cmap="viridis", vmin=None, vmax=None):
        """Render a (nFaces,) field on the unstructured grid."""
        data = np.where(np.isfinite(data), data, np.nan)
        if vmin is None:
            vmin = float(np.nanmin(data))
        if vmax is None:
            vmax = float(np.nanmax(data))

        self.fig.clf()
        self.ax = self.fig.add_subplot(111)

        da = self._make_ugrid_da(data)
        da.ugrid.plot(ax=self.ax, cmap=cmap, vmin=vmin, vmax=vmax)

        self.ax.set_title(f"{title}\n{self._time_title()}", fontsize=9)
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.set_xlabel("X [m]")
        self.ax.set_ylabel("Y [m]")
        self.canvas.draw()

    def _overlay_quivers(self, tidx, layer=None):
        """Add depth-averaged (or layer-specific) velocity vectors to the current axes."""
        ucxa = self._get_face_field("mesh2d_ucxa", tidx)
        ucya = self._get_face_field("mesh2d_ucya", tidx)
        
        # If the velocity field has layers, either extract the requested layer or depth-average
        if ucxa.ndim > 1:
            if layer is not None:
                layer = max(0, min(ucxa.shape[1] - 1, layer))
                ucxa = ucxa[:, layer]
                ucya = ucya[:, layer]
            else:
                with np.errstate(all="ignore"):
                    ucxa = np.nanmean(ucxa, axis=1)
                    ucya = np.nanmean(ucya, axis=1)
                    
        x    = np.array(self.map_ds["mesh2d_face_x"].values)
        y    = np.array(self.map_ds["mesh2d_face_y"].values)
        skip = self.quiver_skip.get()
        mask = np.isfinite(ucxa) & np.isfinite(ucya)
        xs, ys = x[mask][::skip], y[mask][::skip]
        us, vs = ucxa[mask][::skip], ucya[mask][::skip]
        self.ax.quiver(xs, ys, us, vs,
                       scale=None, color="black", alpha=0.55,
                       width=0.002, headwidth=4)
        self.canvas.draw()

    # =========================================================================
    # Map product plots
    # =========================================================================

    def plot_water_level(self):
        if not self._check_map():
            return
        try:
            tidx  = self._get_tidx()
            data  = self._get_face_field("mesh2d_s1", tidx)
            cmap, vmin, vmax = self._color_args("RdBu_r")
            self._plot_face_field(data, "Water Level  [m MSL]",
                                  cmap=cmap, vmin=vmin, vmax=vmax)
            if self.show_quiver.get():
                self._overlay_quivers(tidx)
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Plot error", str(e))

    def plot_dav(self):
        if not self._check_map():
            return
        try:
            tidx  = self._get_tidx()
            data  = self._get_face_field("mesh2d_ucmaga", tidx)
            cmap, vmin, vmax = self._color_args("plasma")
            self._plot_face_field(data, "Depth-Averaged Velocity Magnitude  [m/s]",
                                  cmap=cmap, vmin=vmin, vmax=vmax)
            if self.show_quiver.get():
                self._overlay_quivers(tidx)
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Plot error", str(e))

    def plot_da_salinity(self):
        if not self._check_map():
            return
        if "mesh2d_sa1" not in self.map_ds:
            messagebox.showinfo("Missing Data", "Salinity variable ('mesh2d_sa1') not found in the output.")
            return
        try:
            tidx   = self._get_tidx()
            sal3d  = self._get_face_field("mesh2d_sa1", tidx)
            wl     = self._get_face_field("mesh2d_s1",  tidx)
            if sal3d.ndim == 1:
                # Model wrote 2D salinity despite having layers
                da_sal = sal3d
            else:
                da_sal = compute_depth_avg_salinity(sal3d, wl, self.bed_level)
            cmap, vmin, vmax = self._color_args("viridis")
            self._plot_face_field(da_sal, "Depth-Averaged Salinity  [ppt]",
                                  cmap=cmap, vmin=vmin, vmax=vmax)
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Plot error", str(e))

    def plot_max_salinity(self):
        if not self._check_map():
            return
        if "mesh2d_sa1" not in self.map_ds:
            messagebox.showinfo("Missing Data", "Salinity variable ('mesh2d_sa1') not found in the output.")
            return
        try:
            tidx  = self._get_tidx()
            sal3d = self._get_face_field("mesh2d_sa1", tidx)
            if sal3d.ndim == 1:
                max_sal = sal3d
            else:
                with np.errstate(all="ignore"):
                    max_sal = np.nanmax(sal3d, axis=-1)
            cmap, vmin, vmax = self._color_args("viridis")
            self._plot_face_field(max_sal, "Maximum Salinity in Water Column  [ppt]",
                                  cmap=cmap, vmin=vmin, vmax=vmax)
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Plot error", str(e))

    def plot_isohaline(self, threshold):
        if not self._check_map():
            return
        if "mesh2d_sa1" not in self.map_ds:
            messagebox.showinfo("Missing Data", "Salinity variable ('mesh2d_sa1') not found in the output.")
            return
        if self.layer_type == LAYER_2D:
            messagebox.showinfo("2D model",
                                "Isohaline elevation requires a 3D model "
                                "with salinity layers.")
            return
        try:
            tidx  = self._get_tidx()
            sal3d = self._get_face_field("mesh2d_sa1", tidx)
            wl    = self._get_face_field("mesh2d_s1",  tidx)

            if sal3d.ndim == 1:
                messagebox.showwarning(
                    "No layer data",
                    "Salinity is 2D in this output — cannot compute isohaline elevation."
                )
                return

            z_centers = compute_layer_elevations(
                self.bed_level, wl, self.layer_type, self.layer_geom
            )
            iso_elev = compute_isohaline_elevation(
                sal3d, z_centers, threshold, self.bed_level, wl
            )

            cmap, vmin, vmax = self._color_args("RdBu_r")
            self._plot_face_field(
                iso_elev,
                f"Elevation of {threshold} ppt Isohaline  [m MSL]",
                cmap=cmap, vmin=vmin, vmax=vmax
            )
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Plot error", str(e))

    def plot_layer_velocity(self):
        if not self._check_map():
            return
        try:
            tidx = self._get_tidx()
            layer = self.map_layer_var.get()
            ucxa = self._get_face_field("mesh2d_ucxa", tidx)
            ucya = self._get_face_field("mesh2d_ucya", tidx)
            
            if ucxa.ndim == 1:
                messagebox.showinfo("2D model", "Velocity is 2D. Showing depth-averaged velocity.")
                mag = np.hypot(ucxa, ucya)
                layer_text = "Depth-Averaged"
                layer_idx = None
            else:
                layer_idx = max(0, min(ucxa.shape[1] - 1, layer))
                mag = np.hypot(ucxa[:, layer_idx], ucya[:, layer_idx])
                layer_text = f"Layer {layer_idx}"
                
            cmap, vmin, vmax = self._color_args("plasma")
            self._plot_face_field(mag, f"Velocity Magnitude ({layer_text})  [m/s]",
                                  cmap=cmap, vmin=vmin, vmax=vmax)
            if self.show_quiver.get():
                self._overlay_quivers(tidx, layer=layer_idx)
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Plot error", str(e))

    def plot_layer_salinity(self):
        if not self._check_map():
            return
        sal_var = self._get_salinity_var()
        if not sal_var:
            messagebox.showinfo("Missing Data", "Salinity variable not found in the output.")
            return
        try:
            tidx = self._get_tidx()
            layer = self.map_layer_var.get()
            sal = self._get_face_field(sal_var, tidx)
            
            if sal.ndim == 1:
                messagebox.showinfo("2D model", "Salinity is 2D. Showing depth-averaged salinity.")
                sal_layer = sal
                layer_text = "Depth-Averaged"
            else:
                layer_idx = max(0, min(sal.shape[1] - 1, layer))
                sal_layer = sal[:, layer_idx]
                layer_text = f"Layer {layer_idx}"
                
            cmap, vmin, vmax = self._color_args("viridis")
            self._plot_face_field(sal_layer, f"Salinity ({layer_text})  [ppt]",
                                  cmap=cmap, vmin=vmin, vmax=vmax)
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Plot error", str(e))

    # =========================================================================
    # Profile Extractor logic
    # =========================================================================

    def _compute_layer_interfaces(self, bed_level, water_level):
        """Locally compute layer boundaries/interfaces for 3D visualization"""
        layer_type = self.layer_type
        layer_geom = self.layer_geom
        nFaces = len(bed_level)
        
        if layer_type == LAYER_SIGMA:
            sigma_int = np.asarray(layer_geom["interface_sigma"], dtype=float)
            n_int = len(sigma_int)
            z_int = np.empty((nFaces, n_int), dtype=float)
            for k in range(n_int):
                z_int[:, k] = water_level + sigma_int[k] * (water_level - bed_level)
            return z_int
        elif layer_type == LAYER_Z:
            z_fix = np.asarray(layer_geom["interface_z"], dtype=float)
            n_int = len(z_fix)
            z_int = np.empty((nFaces, n_int), dtype=float)
            for k in range(n_int):
                z_int[:, k] = np.clip(z_fix[k], bed_level, water_level)
            return z_int
        elif layer_type == LAYER_SIGMA_Z:
            iz = np.asarray(layer_geom["interface_sigma_z"], dtype=float)
            sigma = np.ma.asarray(layer_geom["interface_sigma"])
            n_int = len(iz)
            sigma_valid = ~np.ma.getmaskarray(sigma)
            z_int = np.empty((nFaces, n_int), dtype=float)
            for k in range(n_int):
                if sigma_valid[k]:
                    z_int[:, k] = water_level + float(sigma[k]) * (water_level - bed_level)
                else:
                    z_int[:, k] = np.clip(float(iz[k]), bed_level, water_level)
            return z_int
        return None

    def start_profile_draw(self):
        if not self._check_map():
            return
        
        var_name = None
        sel = self.var_listbox.curselection()
        if sel:
            var_name = self.var_listbox.get(sel[0])
        else:
            dialog = tk.Toplevel(self.root)
            dialog.title("Select Variable")
            dialog.geometry("320x130")
            dialog.transient(self.root)
            dialog.grab_set()
            
            ttk.Label(dialog, text="Select variable to profile:").pack(pady=10)
            var_var = tk.StringVar()
            
            valid_vars = [str(k) for k in self.map_ds.data_vars]
            cb = ttk.Combobox(dialog, textvariable=var_var, values=valid_vars, state="readonly")
            if "mesh2d_s1" in valid_vars:
                cb.set("mesh2d_s1")
            elif valid_vars:
                cb.current(0)
            cb.pack(pady=5)
            
            def on_ok():
                dialog.result = var_var.get()
                dialog.destroy()
                
            dialog.result = None
            ttk.Button(dialog, text="OK", command=on_ok).pack(pady=5)
            self.root.wait_window(dialog)
            var_name = dialog.result
            
        if not var_name:
            return

        da = self.map_ds[var_name]
        messagebox.showinfo(
            "Draw Profile",
            "1. Left-click on the map to add vertices.\n"
            "2. Double-click or Right-click to finish drawing the line."
        )
        self.profile_interaction = ProfileInteraction(self.ax, self.canvas, lambda xs, ys, v=var_name: self._on_profile_drawn(xs, ys, v))

    def _on_profile_drawn(self, xs, ys, var_name):
        try:
            grid_x = self.map_ds["mesh2d_face_x"].values
            spacing = (grid_x.max() - grid_x.min()) / 200.0
            if spacing <= 0: spacing = 10.0

            dense_x, dense_y, distances = [], [], []
            curr_d = 0.0
            for i in range(len(xs)-1):
                x0, y0, x1, y1 = xs[i], ys[i], xs[i+1], ys[i+1]
                seg_len = np.hypot(x1-x0, y1-y0)
                if seg_len == 0: continue
                n_pts = max(2, int(seg_len / spacing))
                for j in range(n_pts):
                    f = j / n_pts
                    dense_x.append(x0 + f*(x1-x0))
                    dense_y.append(y0 + f*(y1-y0))
                    distances.append(curr_d + f*seg_len)
                curr_d += seg_len
            dense_x.append(xs[-1])
            dense_y.append(ys[-1])
            distances.append(curr_d)

            dense_x, dense_y, distances = np.array(dense_x), np.array(dense_y), np.array(distances)

            # Map to nearest faces
            face_x = self.map_ds["mesh2d_face_x"].values
            face_y = self.map_ds["mesh2d_face_y"].values
            kdtree = cKDTree(np.column_stack([face_x, face_y]))
            _, face_indices = kdtree.query(np.column_stack([dense_x, dense_y]))

            tidx = self._get_tidx()
            wl = self._get_face_field("mesh2d_s1", tidx)[face_indices]
            bl = self.bed_level[face_indices]

            da_orig = self.map_ds[var_name]
            if "time" in da_orig.dims:
                da_orig = da_orig.isel(time=tidx)

            # Check location and convert to face if necessary
            grid = self.map_ds.ugrid.grid
            is_face = (da_orig.dims and da_orig.dims[0] == grid.face_dimension)
            
            if hasattr(da_orig, "ugrid") and not is_face:
                dim_name = da_orig.dims[0]
                self._set_status(f"Converting {var_name} from {dim_name} to face...", "orange")
                
                try:
                    if hasattr(da_orig.ugrid, "to_face"):
                        da_faces = da_orig.ugrid.to_face()
                    elif dim_name == grid.node_dimension:
                        # Manual node-to-face average fallback
                        fn_conn = grid.face_node_connectivity
                        fill_val = grid.fill_value
                        data_arr = da_orig.values
                        
                        face_data = np.full((fn_conn.shape[0],) + data_arr.shape[1:], np.nan, dtype=float)
                        for i, nodes in enumerate(fn_conn):
                            valid = nodes[nodes != fill_val]
                            if len(valid) > 0:
                                face_data[i] = np.nanmean(data_arr[valid], axis=0)
                                
                        da_faces = xr.DataArray(face_data, dims=[grid.face_dimension] + list(da_orig.dims)[1:])
                    else:
                        messagebox.showwarning("Unsupported Variable", f"Cannot automatically map dimension '{dim_name}' to face cells.")
                        self._update_map_status()
                        return
                except Exception as e:
                    traceback.print_exc()
                    messagebox.showerror("Conversion Error", f"Failed to map to face cells: {e}")
                    self._update_map_status()
                    return
                    
                self._update_map_status()
            else:
                da_faces = da_orig
            
            data = da_faces.values[face_indices]
            z_centers, z_interfaces = None, None
            if self.layer_type != LAYER_2D and data.ndim > 1:
                z_centers = compute_layer_elevations(bl, wl, self.layer_type, self.layer_geom)
                z_interfaces = self._compute_layer_interfaces(bl, wl)

            ProfileWindow(self.root, distances, dense_x, dense_y, data, z_centers, z_interfaces, var_name, bl, wl, self._time_title())
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Error creating profile", str(e))

    # =========================================================================
    # General variable plot
    # =========================================================================

    def plot_general(self):
        if not self._check_map():
            return
        sel = self.var_listbox.curselection()
        if not sel:
            messagebox.showwarning("No selection", "Select a variable from the list.")
            return

        var_name = self.var_listbox.get(sel[0])
        try:
            tidx = self._get_tidx()
            da   = self.map_ds[var_name]

            # Slice time
            if "time" in da.dims:
                da = da.isel(time=tidx)

            # Slice / reduce layer dimension
            layer_dim = next(
                (d for d in da.dims
                 if "layer" in d.lower() or d.endswith("nLayers")),
                None
            )
            if layer_dim is not None:
                spec = self.gen_layer_var.get().strip().lower()
                if spec == "mean":
                    da = da.mean(dim=layer_dim)
                elif spec == "max":
                    da = da.max(dim=layer_dim)
                else:
                    try:
                        lidx = int(spec)
                    except ValueError:
                        lidx = 0
                    lidx = max(0, min(da.sizes[layer_dim] - 1, lidx))
                    da = da.isel({layer_dim: lidx})

            long_name = da.attrs.get("long_name", var_name)
            units     = da.attrs.get("units", "")
            title     = f"{long_name}  [{units}]" if units else long_name

            data = np.asarray(da.values, dtype=float)

            if data.ndim == 1 and len(data) == len(self.bed_level):
                cmap, vmin, vmax = self._color_args()
                self._plot_face_field(data, title, cmap=cmap, vmin=vmin, vmax=vmax)
            else:
                # Fallback: let xugrid / xarray do its best
                self.fig.clf()
                self.ax = self.fig.add_subplot(111)
                if isinstance(da, xu.UgridDataArray):
                    da.ugrid.plot(ax=self.ax, cmap=self.cmap_var.get())
                else:
                    da.squeeze().plot(ax=self.ax)
                self.ax.set_title(f"{title}\n{self._time_title()}", fontsize=9)
                self.canvas.draw()

        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Plot error", str(e))

    # =========================================================================
    # History timeseries plot
    # =========================================================================

    def plot_his_timeseries(self):
        if self.his_ds is None:
            messagebox.showwarning("No history data", "Open a history file first.")
            return
        sel = self.his_listbox.curselection()
        if not sel:
            messagebox.showwarning("No selection", "Select a variable from the list.")
            return

        var_name = self.his_listbox.get(sel[0])
        try:
            da    = self.his_ds[var_name]
            t_var = self.his_ds["time"]
            units = t_var.attrs.get("units", "")

            raw = nc.num2date(t_var.values, units,
                              calendar="proleptic_gregorian")
            sim_times = [
                datetime(t.year, t.month, t.day, t.hour, t.minute, t.second)
                for t in raw
            ]
            t0_his  = sim_times[0]
            morfac  = self.morfac.get()
            morph_times = [
                t0_his + timedelta(
                    seconds=(t - t0_his).total_seconds() * morfac
                )
                for t in sim_times
            ]

            data      = np.asarray(da.values, dtype=float)
            long_name = da.attrs.get("long_name", var_name)
            v_units   = da.attrs.get("units", "")

            self.fig.clf()
            self.ax = self.fig.add_subplot(111)
            self.ax.plot(sim_times, data, color="steelblue", label="Simulation time")

            if morfac != 1.0:
                ax2 = self.ax.twiny()
                ax2.plot(morph_times, data, alpha=0)  # invisible – just sets axis
                ax2.set_xlabel(
                    f"Morphodynamic time  (MORFAC={morfac:.2f})", fontsize=8
                )

            self.ax.set_title(f"{long_name}  [{v_units}]", fontsize=10)
            self.ax.set_ylabel(v_units or var_name)
            self.ax.set_xlabel("Simulation datetime")
            self.ax.legend(fontsize=8)
            self.fig.autofmt_xdate()
            self.canvas.draw()

        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Plot error", str(e))

    # =========================================================================
    # Save plot
    # =========================================================================

    def save_plot(self):
        fp = filedialog.asksaveasfilename(
            title="Save current plot",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")]
        )
        if fp:
            self.fig.savefig(fp, dpi=150, bbox_inches="tight")
            messagebox.showinfo("Saved", f"Plot saved:\n{fp}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    root = tk.Tk()
    app  = QuickPlotApp(root)
    root.mainloop()

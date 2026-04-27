"""
VerticalLayerDesigner.py

Interactive GUI tool for defining vertical layers in a Delft3D-FM flexible
mesh model.

Features
--------
- Load a .mdu file and its associated _net.nc grid.
- Display an interactive map coloured by bed elevation.
- Draw a polyline transect; view the resulting cross-section with layer
  positions overlaid on bed elevation.
- Inset histogram of bed elevations with layer boundary lines.
- Configure up to three layer zones (bottom / middle / top), each zone
  being either sigma or z-type, with auto-computed equal-spacing defaults
  that the user can override per-layer.
- Write the computed layer configuration back to the .mdu file.

Dependencies
------------
    pip install netCDF4 numpy matplotlib scipy tkinter
"""

import os
import re
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import netCDF4 as nc4
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.collections import PolyCollection
from scipy.interpolate import griddata

# ─────────────────────────────────────────────────────────────────────────────
#  Colour theme
# ─────────────────────────────────────────────────────────────────────────────
BG_DARK   = "#1e1e2e"
BG_PANEL  = "#2a2a3e"
BG_ENTRY  = "#3a3a4e"
FG_TEXT   = "#cdd6f4"
FG_HEAD   = "#89b4fa"
FG_ACCENT = "#a6e3a1"
FG_WARN   = "#f38ba8"
BTN_BG    = "#45475a"
BTN_FG    = "#cdd6f4"
SEL_BG    = "#585b70"


# ═══════════════════════════════════════════════════════════════════════════════
#  Helper – MDU read / write
# ═══════════════════════════════════════════════════════════════════════════════

def _read_mdu_value(text: str, key: str, default=""):
    m = re.search(r"^\s*" + re.escape(key) + r"\s*=\s*([^#\n]*)",
                  text, re.IGNORECASE | re.MULTILINE)
    return m.group(1).strip() if m else default


def _set_mdu_value(text: str, key: str, value: str) -> str:
    """Replace or insert a key=value pair in an MDU text block. Remove if value is None."""
    if value is None:
        return re.sub(r"^\s*" + re.escape(key) + r"\s*=.*$\n?", "", text, flags=re.IGNORECASE | re.MULTILINE)
    pattern = re.compile(
        r"(^\s*" + re.escape(key) + r"\s*=\s*)([^#\n]*)(.*)",
        re.IGNORECASE | re.MULTILINE,
    )
    if pattern.search(text):
        return pattern.sub(lambda m: f"{m.group(1)}{value:<50s}{m.group(3)}", text)
    # key not present – insert after [geometry]
    return re.sub(
        r"(\[geometry\])",
        r"\1\n" + f"{key:<34s}= {value}",
        text,
        count=1,
        flags=re.IGNORECASE,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  Helper – NetCDF grid reader
# ═══════════════════════════════════════════════════════════════════════════════

def load_grid(nc_path: str):
    """
    Return dict with:
        node_x, node_y, node_z  – 1-D arrays at mesh nodes
        face_nodes              – 2-D int array (n_faces × max_nodes_per_face),
                                  padded with -1 for missing corners
        face_x, face_y          – face-centre coordinates
        face_z                  – face bed-level (mean of node_z per face)
    """
    ds = nc4.Dataset(nc_path, "r")
    try:
        # Locate the 2-D mesh topology variable
        topo_var = None
        for vname, var in ds.variables.items():
            if getattr(var, "cf_role", "") == "mesh_topology":
                topo_var = var
                break
        if topo_var is None:
            raise RuntimeError("Cannot find mesh_topology variable in NetCDF file.")

        # Node coordinates
        xname = topo_var.node_coordinates.split()[0]
        yname = topo_var.node_coordinates.split()[1]
        node_x = ds.variables[xname][:].filled(np.nan) if hasattr(ds.variables[xname][:], 'filled') else np.array(ds.variables[xname][:])
        node_y = ds.variables[yname][:].filled(np.nan) if hasattr(ds.variables[yname][:], 'filled') else np.array(ds.variables[yname][:])

        # Node depth / elevation  (try several common names)
        node_z = None
        for candidate in ["node_z", "mesh2d_node_z", "NetNode_z", "node_elevation",
                           "depth", "bed_level"]:
            if candidate in ds.variables:
                raw = ds.variables[candidate][:]
                node_z = raw.filled(np.nan) if hasattr(raw, "filled") else np.array(raw)
                break
        if node_z is None:
            node_z = np.zeros(len(node_x))

        # Face-node connectivity
        fn_name = topo_var.face_node_connectivity
        fn = ds.variables[fn_name][:]
        fn = fn.filled(-1) if hasattr(fn, "filled") else np.array(fn, dtype=int)
        # Convert to 0-based if 1-based
        start_idx = getattr(ds.variables[fn_name], "start_index", 1)
        fn = fn - int(start_idx)

        # Face centres
        face_x_arr = face_y_arr = None
        if hasattr(topo_var, "face_coordinates"):
            parts = topo_var.face_coordinates.split()
            if len(parts) >= 2:
                fx_v = ds.variables.get(parts[0])
                fy_v = ds.variables.get(parts[1])
                if fx_v is not None and fy_v is not None:
                    face_x_arr = np.array(fx_v[:])
                    face_y_arr = np.array(fy_v[:])

        if face_x_arr is None:
            # Compute face centres from node means
            n_faces, max_nodes = fn.shape
            face_x_arr = np.full(n_faces, np.nan)
            face_y_arr = np.full(n_faces, np.nan)
            for i in range(n_faces):
                valid = fn[i, fn[i] >= 0]
                if len(valid):
                    face_x_arr[i] = node_x[valid].mean()
                    face_y_arr[i] = node_y[valid].mean()

        # Face bed level = mean of corner node_z
        n_faces, max_nodes = fn.shape
        face_z = np.full(n_faces, np.nan)
        for i in range(n_faces):
            valid = fn[i, fn[i] >= 0]
            if len(valid):
                vals = node_z[valid]
                good = vals[np.isfinite(vals)]
                if len(good):
                    face_z[i] = good.mean()

    finally:
        ds.close()

    return dict(
        node_x=node_x, node_y=node_y, node_z=node_z,
        face_nodes=fn,
        face_x=face_x_arr, face_y=face_y_arr, face_z=face_z,
    )


def build_face_polygons(grid):
    """Return a list of (N×2) numpy arrays – one per face."""
    node_x, node_y = grid["node_x"], grid["node_y"]
    fn = grid["face_nodes"]
    polys = []
    for row in fn:
        idx = row[row >= 0]
        polys.append(np.column_stack([node_x[idx], node_y[idx]]))
    return polys


# ═══════════════════════════════════════════════════════════════════════════════
#  Layer maths
# ═══════════════════════════════════════════════════════════════════════════════

def compute_z_layers(zone_configs, bed_min, wl_max):
    """
    zone_configs: list of dicts, bottom → top order
        { 'type': 'z'|'sigma', 'n': int, 'boundary_top': float,
          'boundary_bottom': float, 'values': list[float] }
    Returns list of absolute z elevations for each layer interface (bottom to top).
    """
    interfaces = []
    for zone in zone_configs:
        z_bot = zone["boundary_bottom"]
        z_top = zone["boundary_top"]
        n     = zone["n"]
        vals  = zone["values"]    # len == n-1 interior boundaries
        bot   = [z_bot] + list(vals) + [z_top]
        interfaces.extend(bot)
    # deduplicate consecutive equal values
    clean = [interfaces[0]]
    for v in interfaces[1:]:
        if abs(v - clean[-1]) > 1e-9:
            clean.append(v)
    return clean


def equal_z_values(z_bot, z_top, n):
    """Return n-1 equally-spaced interior z boundaries between z_bot and z_top."""
    return list(np.linspace(z_bot, z_top, n + 1)[1:-1])


def equal_sigma_values(n):
    """Return n-1 equally-spaced fractional positions (0=bottom, 1=top)."""
    return list(np.linspace(0.0, 1.0, n + 1)[1:-1])


# ═══════════════════════════════════════════════════════════════════════════════
#  Main Application
# ═══════════════════════════════════════════════════════════════════════════════

class VerticalLayerDesigner:
    MAX_ZONES = 3

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Delft3D-FM  –  Vertical Layer Designer")
        self.root.configure(bg=BG_DARK)
        self.root.state("zoomed")  # maximised on Windows

        # ── state ──────────────────────────────────────────────────────────
        self.mdu_path   = None
        self.mdu_text   = ""
        self.nc_path    = None
        self.grid       = None          # dict from load_grid()
        self.face_polys = None          # list of N×2 arrays
        self.bed_min    = None
        self.bed_max    = None

        # histogram range (user-adjustable)
        self._hist_min_var = tk.DoubleVar(value=0.0)
        self._hist_max_var = tk.DoubleVar(value=0.0)

        # transect drawing
        self._drawing_transect = False
        self._transect_pts     = []     # list of (x, y)
        self._transect_line    = None
        self._transect_pts_plot= None
        self._cid_press        = None
        self._cid_move         = None

        # zone widgets storage  (list of dicts per zone)
        self._zone_frames  = []         # tk.LabelFrame per zone
        self._zone_vars    = []         # zone variable dicts
        self._layer_frames = []         # inner frame holding per-layer rows
        self._layer_entries= []         # list of lists of Entry widgets

        # matplotlib artists
        self._poly_coll  = None
        self._cbar       = None
        self._transect_ax_line = None

        self._build_ui()

    # ─────────────────────────────────────────────────────────────────────────
    #  UI construction
    # ─────────────────────────────────────────────────────────────────────────

    def _build_ui(self):
        # ── top toolbar ───────────────────────────────────────────────────
        toolbar = tk.Frame(self.root, bg=BG_DARK, pady=4)
        toolbar.pack(side=tk.TOP, fill=tk.X)

        self._btn(toolbar, "Load MDU / Grid", self._load_files).pack(side=tk.LEFT, padx=6)
        self._sep(toolbar).pack(side=tk.LEFT, padx=4)
        self._btn(toolbar, "Draw Transect", self._start_transect,
                  accent=True).pack(side=tk.LEFT, padx=6)
        self._btn(toolbar, "Clear Transect", self._clear_transect).pack(side=tk.LEFT, padx=4)
        self._sep(toolbar).pack(side=tk.LEFT, padx=4)
        self._btn(toolbar, "Apply Layers", self._apply_layers,
                  accent=True).pack(side=tk.LEFT, padx=6)
        self._btn(toolbar, "Write to MDU File", self._write_mdu,
                  colour=FG_ACCENT).pack(side=tk.LEFT, padx=6)

        self._status_var = tk.StringVar(value="Load a .mdu file to begin.")
        tk.Label(toolbar, textvariable=self._status_var,
                 bg=BG_DARK, fg=FG_TEXT, anchor="w").pack(side=tk.LEFT, padx=12)

        # ── main paned window ─────────────────────────────────────────────
        paned = tk.PanedWindow(self.root, orient=tk.HORIZONTAL,
                               bg=BG_DARK, sashrelief=tk.RAISED, sashwidth=5)
        paned.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # left = layer config panel (scrollable)
        self._build_layer_panel(paned)

        # right = map + profile
        self._build_map_panel(paned)

        paned.paneconfigure(self._left_outer, minsize=340)
        paned.paneconfigure(self._right_frame, minsize=600)

    def _btn(self, parent, text, cmd, accent=False, colour=None):
        c = colour or (FG_HEAD if accent else BTN_FG)
        b = tk.Button(parent, text=text, command=cmd,
                      bg=BTN_BG, fg=c, relief=tk.FLAT,
                      padx=8, pady=3, cursor="hand2",
                      activebackground=SEL_BG, activeforeground=c)
        return b

    def _sep(self, parent):
        return tk.Frame(parent, bg=BTN_BG, width=2, height=24)

    def _label(self, parent, text, **kw):
        return tk.Label(parent, text=text, bg=kw.pop("bg", BG_PANEL),
                        fg=kw.pop("fg", FG_TEXT), **kw)

    # ── left layer-config panel ──────────────────────────────────────────

    def _build_layer_panel(self, paned):
        outer = tk.Frame(paned, bg=BG_DARK)
        paned.add(outer)
        self._left_outer = outer

        canvas = tk.Canvas(outer, bg=BG_PANEL, highlightthickness=0)
        scrollbar = ttk.Scrollbar(outer, orient=tk.VERTICAL, command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._left_scroll_canvas = canvas
        inner = tk.Frame(canvas, bg=BG_PANEL)
        self._left_frame = inner
        canvas_win = canvas.create_window((0, 0), window=inner, anchor="nw")

        def _on_resize(event):
            canvas.itemconfig(canvas_win, width=event.width)
        canvas.bind("<Configure>", _on_resize)

        def _on_frame_resize(event):
            canvas.configure(scrollregion=canvas.bbox("all"))
        inner.bind("<Configure>", _on_frame_resize)

        canvas.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(
            int(-1 * (e.delta / 120)), "units"))

        self._build_global_params(inner)
        self._build_hist_range_panel(inner)
        self._build_zone_configs(inner)

    def _build_global_params(self, parent):
        f = tk.LabelFrame(parent, text=" Global Parameters ",
                          bg=BG_PANEL, fg=FG_HEAD,
                          font=("Segoe UI", 9, "bold"),
                          relief=tk.GROOVE, bd=1)
        f.pack(fill=tk.X, padx=6, pady=6)

        row = 0
        self._label(f, "Max Water Level (m):").grid(row=row, column=0, sticky="w", padx=6, pady=3)
        self._wl_var = tk.DoubleVar(value=3.0)
        tk.Entry(f, textvariable=self._wl_var, width=10,
                 bg=BG_ENTRY, fg=FG_TEXT, insertbackground=FG_TEXT).grid(
            row=row, column=1, padx=6, pady=3, sticky="w")

        row += 1
        self._label(f, "Number of Zones (1–3):").grid(row=row, column=0, sticky="w", padx=6, pady=3)
        self._n_zones_var = tk.IntVar(value=1)
        zone_cb = ttk.Combobox(f, textvariable=self._n_zones_var,
                               values=[1, 2, 3], width=4, state="readonly")
        zone_cb.grid(row=row, column=1, padx=6, pady=3, sticky="w")
        zone_cb.bind("<<ComboboxSelected>>", lambda e: self._rebuild_zones())

        row += 1
        info = ("Zones are defined bottom → top.\n"
                "Mixed sigma/z: bottom = z, top = sigma.")
        tk.Label(f, text=info, bg=BG_PANEL, fg=FG_TEXT, justify="left",
                 font=("Segoe UI", 8), wraplength=290).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=6, pady=2)


    def _build_hist_range_panel(self, parent):
        f = tk.LabelFrame(parent, text=" Histogram Range ",
                          bg=BG_PANEL, fg=FG_HEAD,
                          font=("Segoe UI", 9, "bold"),
                          relief=tk.GROOVE, bd=1)
        f.pack(fill=tk.X, padx=6, pady=(0, 4))

        row = 0
        lbl_min = "Min Elev"
        self._label(f, lbl_min + " (m):").grid(row=row, column=0, sticky="w", padx=6, pady=4)
        tk.Entry(f, textvariable=self._hist_min_var, width=10,
                 bg=BG_ENTRY, fg=FG_TEXT, insertbackground=FG_TEXT).grid(
            row=row, column=1, padx=6, pady=4, sticky="w")

        row += 1
        lbl_max = "Max Elev"
        self._label(f, lbl_max + " (m):").grid(row=row, column=0, sticky="w", padx=6, pady=4)
        tk.Entry(f, textvariable=self._hist_max_var, width=10,
                 bg=BG_ENTRY, fg=FG_TEXT, insertbackground=FG_TEXT).grid(
            row=row, column=1, padx=6, pady=4, sticky="w")

        row += 1
        btn_row = tk.Frame(f, bg=BG_PANEL)
        btn_row.grid(row=row, column=0, columnspan=2, sticky="w", padx=6, pady=(2, 6))
        self._btn(btn_row, "Apply Range", self._apply_hist_range,
                  accent=True).pack(side=tk.LEFT, padx=(0, 6))
        self._btn(btn_row, "Reset to Full", self._reset_hist_range).pack(side=tk.LEFT)

    def _build_zone_configs(self, parent):
        self._zones_container = tk.Frame(parent, bg=BG_PANEL)
        self._zones_container.pack(fill=tk.X, padx=4, pady=2)
        self._rebuild_zones()

    def _rebuild_zones(self):
        # destroy old
        for w in self._zones_container.winfo_children():
            w.destroy()
        self._zone_frames  = []
        self._zone_vars    = []
        self._layer_frames = []
        self._layer_entries= []

        n_zones = int(self._n_zones_var.get())
        zone_labels = ["Bottom Zone", "Middle Zone", "Top Zone"][:n_zones]

        bed_min = self.bed_min if self.bed_min is not None else -20.0
        bed_max = self.bed_max if self.bed_max is not None else 5.0
        wl      = self._wl_var.get()

        # Auto-split the elevation range equally among zones
        zone_bounds = np.linspace(bed_min, wl, n_zones + 1)

        for i, label in enumerate(zone_labels):
            z_bot = float(zone_bounds[i])
            z_top = float(zone_bounds[i + 1])

            zf = tk.LabelFrame(self._zones_container,
                               text=f" {label} ",
                               bg=BG_PANEL, fg=FG_HEAD,
                               font=("Segoe UI", 9, "bold"),
                               relief=tk.GROOVE, bd=1)
            zf.pack(fill=tk.X, padx=4, pady=4)
            self._zone_frames.append(zf)

            zvars = {}
            self._zone_vars.append(zvars)

            # Type
            row = 0
            self._label(zf, "Layer Type:").grid(row=row, column=0, sticky="w", padx=6, pady=2)
            zvars["type"] = tk.StringVar(value="z")
            type_cb = ttk.Combobox(zf, textvariable=zvars["type"],
                                   values=["z", "sigma"], width=8, state="readonly")
            type_cb.grid(row=row, column=1, padx=6, pady=2, sticky="w")
            type_cb.bind("<<ComboboxSelected>>",
                         lambda e, zi=i: self._rebuild_layer_rows(zi))

            # Number of layers
            row += 1
            self._label(zf, "Number of Layers:").grid(row=row, column=0, sticky="w", padx=6, pady=2)
            zvars["n"] = tk.IntVar(value=5)
            n_sb = tk.Spinbox(zf, textvariable=zvars["n"], from_=1, to=100, width=6,
                              bg=BG_ENTRY, fg=FG_TEXT, buttonbackground=BTN_BG)
            n_sb.grid(row=row, column=1, padx=6, pady=2, sticky="w")
            n_sb.bind("<FocusOut>", lambda e, zi=i: self._rebuild_layer_rows(zi))
            n_sb.bind("<Return>",   lambda e, zi=i: self._rebuild_layer_rows(zi))

            # Boundaries
            row += 1
            self._label(zf, "Bottom Elev (m):").grid(row=row, column=0, sticky="w", padx=6, pady=2)
            zvars["bot"] = tk.DoubleVar(value=round(z_bot, 3))
            tk.Entry(zf, textvariable=zvars["bot"], width=10,
                     bg=BG_ENTRY, fg=FG_TEXT, insertbackground=FG_TEXT).grid(
                row=row, column=1, padx=6, pady=2, sticky="w")

            row += 1
            self._label(zf, "Top Elev (m):").grid(row=row, column=0, sticky="w", padx=6, pady=2)
            zvars["top"] = tk.DoubleVar(value=round(z_top, 3))
            tk.Entry(zf, textvariable=zvars["top"], width=10,
                     bg=BG_ENTRY, fg=FG_TEXT, insertbackground=FG_TEXT).grid(
                row=row, column=1, padx=6, pady=2, sticky="w")

            # Inner layer values
            row += 1
            lf = tk.Frame(zf, bg=BG_PANEL)
            lf.grid(row=row, column=0, columnspan=3, sticky="ew", padx=6, pady=2)
            self._layer_frames.append(lf)
            self._layer_entries.append([])

            self._rebuild_layer_rows(i)

            row += 1
            self._btn(zf, "Auto-distribute",
                      lambda zi=i: self._auto_distribute(zi)).grid(
                row=row, column=0, columnspan=2, pady=4, padx=6, sticky="w")

    def _rebuild_layer_rows(self, zone_idx):
        lf   = self._layer_frames[zone_idx]
        zvars= self._zone_vars[zone_idx]
        for w in lf.winfo_children():
            w.destroy()
        self._layer_entries[zone_idx] = []

        n        = int(zvars["n"].get())
        ltype    = zvars["type"].get()
        z_bot    = float(zvars["bot"].get())
        z_top    = float(zvars["top"].get())

        if n <= 1:
            return

        # n-1 interior boundaries
        if ltype == "z":
            defaults = equal_z_values(z_bot, z_top, n)
            col_label = "Z elevation (m):"
        else:
            defaults = equal_sigma_values(n)
            col_label = "Sigma fraction (0–1):"

        tk.Label(lf, text=col_label, bg=BG_PANEL, fg=FG_HEAD,
                 font=("Segoe UI", 8, "bold")).grid(
            row=0, column=1, padx=4, pady=1)

        for j, val in enumerate(defaults):
            tk.Label(lf, text=f"Boundary {j+1}:",
                     bg=BG_PANEL, fg=FG_TEXT,
                     font=("Segoe UI", 8)).grid(
                row=j+1, column=0, sticky="w", padx=4, pady=1)
            var = tk.DoubleVar(value=round(val, 4))
            e = tk.Entry(lf, textvariable=var, width=12,
                         bg=BG_ENTRY, fg=FG_TEXT, insertbackground=FG_TEXT,
                         font=("Segoe UI", 8))
            e.grid(row=j+1, column=1, padx=4, pady=1, sticky="w")
            self._layer_entries[zone_idx].append(var)

    def _auto_distribute(self, zone_idx):
        zvars  = self._zone_vars[zone_idx]
        n      = int(zvars["n"].get())
        ltype  = zvars["type"].get()
        z_bot  = float(zvars["bot"].get())
        z_top  = float(zvars["top"].get())
        if ltype == "z":
            defaults = equal_z_values(z_bot, z_top, n)
        else:
            defaults = equal_sigma_values(n)
        for var, val in zip(self._layer_entries[zone_idx], defaults):
            var.set(round(val, 4))

    # ── right map + profile panel ─────────────────────────────────────────

    def _build_map_panel(self, paned):
        rf = tk.Frame(paned, bg=BG_DARK)
        paned.add(rf)
        self._right_frame = rf

        # split vertically: map on top, profile below
        vpaned = tk.PanedWindow(rf, orient=tk.VERTICAL,
                                bg=BG_DARK, sashrelief=tk.RAISED, sashwidth=5)
        vpaned.pack(fill=tk.BOTH, expand=True)

        # map frame
        map_frame = tk.Frame(vpaned, bg=BG_DARK)
        vpaned.add(map_frame, minsize=300)
        self._map_frame = map_frame

        # profile frame
        prof_frame = tk.Frame(vpaned, bg=BG_DARK)
        vpaned.add(prof_frame, minsize=200)
        self._prof_frame = prof_frame

        self._build_map_figure(map_frame)
        self._build_profile_figure(prof_frame)

    def _build_map_figure(self, parent):
        self._fig_map = Figure(figsize=(8, 5), facecolor=BG_DARK)
        self._ax_map  = self._fig_map.add_axes([0.06, 0.08, 0.62, 0.85])
        self._ax_hist = self._fig_map.add_axes([0.73, 0.08, 0.24, 0.85])

        for ax in (self._ax_map, self._ax_hist):
            ax.set_facecolor(BG_PANEL)
            for spine in ax.spines.values():
                spine.set_edgecolor(BTN_BG)
            ax.tick_params(colors=FG_TEXT, labelsize=7)

        self._ax_map.set_title("Bed Elevation Map", color=FG_HEAD, fontsize=9)
        self._ax_hist.set_title("Bed Elev.\nHistogram", color=FG_HEAD, fontsize=8)
        self._ax_hist.set_xlabel("Frequency", color=FG_TEXT, fontsize=7)
        self._ax_hist.set_ylabel("Elevation (m)", color=FG_TEXT, fontsize=7)

        self._canvas_map = FigureCanvasTkAgg(self._fig_map, master=parent)
        self._canvas_map.draw()
        toolbar = NavigationToolbar2Tk(self._canvas_map, parent)
        toolbar.config(bg=BG_DARK)
        toolbar.update()
        self._canvas_map.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        # Scroll-wheel zoom (always active, regardless of transect mode)
        self._canvas_map.mpl_connect("scroll_event", self._on_map_scroll)

    def _build_profile_figure(self, parent):
        self._fig_prof = Figure(figsize=(8, 3), facecolor=BG_DARK)
        self._ax_prof  = self._fig_prof.add_axes([0.06, 0.14, 0.90, 0.78])

        self._ax_prof.set_facecolor(BG_PANEL)
        for spine in self._ax_prof.spines.values():
            spine.set_edgecolor(BTN_BG)
        self._ax_prof.tick_params(colors=FG_TEXT, labelsize=8)
        self._ax_prof.set_title("Cross-section Profile  (draw transect on map)", 
                                color=FG_HEAD, fontsize=9)
        self._ax_prof.set_xlabel("Distance along transect (m)", color=FG_TEXT, fontsize=8)
        self._ax_prof.set_ylabel("Elevation (m)", color=FG_TEXT, fontsize=8)

        self._canvas_prof = FigureCanvasTkAgg(self._fig_prof, master=parent)
        self._canvas_prof.draw()
        self._canvas_prof.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # ─────────────────────────────────────────────────────────────────────────
    #  File loading
    # ─────────────────────────────────────────────────────────────────────────

    def _load_files(self):
        mdu = filedialog.askopenfilename(
            title="Select .mdu file",
            filetypes=[("MDU files", "*.mdu"), ("All files", "*.*")],
        )
        if not mdu:
            return
        self.mdu_path = mdu
        with open(mdu, "r", encoding="utf-8", errors="replace") as f:
            self.mdu_text = f.read()

        # get net file from MDU
        net_rel = _read_mdu_value(self.mdu_text, "NetFile")
        if not net_rel:
            messagebox.showerror("Error", "NetFile not found in MDU.")
            return
        nc_path = os.path.join(os.path.dirname(mdu), net_rel.strip())
        if not os.path.exists(nc_path):
            nc_path = filedialog.askopenfilename(
                title="Select _net.nc grid file",
                filetypes=[("NetCDF files", "*.nc"), ("All files", "*.*")],
                initialdir=os.path.dirname(mdu),
            )
        if not nc_path or not os.path.exists(nc_path):
            messagebox.showerror("Error", "Grid file not found.")
            return
        self.nc_path = nc_path

        self._status_var.set("Loading grid …")
        self.root.update_idletasks()
        try:
            self.grid = load_grid(nc_path)
        except Exception as exc:
            messagebox.showerror("Grid load error", str(exc))
            self._status_var.set("Error loading grid.")
            return

        valid_z = self.grid["face_z"][np.isfinite(self.grid["face_z"])]
        self.bed_min = float(np.nanmin(valid_z))
        self.bed_max = float(np.nanmax(valid_z))
        self._hist_min_var.set(round(self.bed_min, 3))
        self._hist_max_var.set(round(self.bed_max, 3))

        self.face_polys = build_face_polygons(self.grid)

        # seed Max Water Level field from MDU if possible
        try:
            # Try WaterLevIni (initial WL) first, then fall back to 3.0 m
            wl_ini = _read_mdu_value(self.mdu_text, "WaterLevIni")
            wl_val = float(wl_ini) if wl_ini else 3.0
            # Clamp to a plausible positive surface level
            if wl_val < 0:
                wl_val = 3.0
            self._wl_var.set(wl_val)
        except Exception:
            pass

        self._rebuild_zones()
        self._draw_map()
        self._status_var.set(
            f"Loaded: {os.path.basename(mdu)}  |  "
            f"Grid: {os.path.basename(nc_path)}  |  "
            f"Bed range: {self.bed_min:.2f} → {self.bed_max:.2f} m  |  "
            f"{len(self.face_polys):,} faces"
        )

    # ─────────────────────────────────────────────────────────────────────────
    #  Map drawing
    # ─────────────────────────────────────────────────────────────────────────

    def _draw_map(self):
        ax   = self._ax_map
        ax.clear()
        ax.set_facecolor(BG_PANEL)
        ax.set_title("Bed Elevation Map  (click 'Draw Transect' then click on map)",
                     color=FG_HEAD, fontsize=9)
        ax.tick_params(colors=FG_TEXT, labelsize=7)

        face_z = self.grid["face_z"]
        cmap   = plt.cm.terrain

        self._poly_coll = PolyCollection(
            self.face_polys, array=face_z,
            cmap=cmap, linewidths=0.1, edgecolors="none",
            clim=(np.nanpercentile(face_z, 2), np.nanpercentile(face_z, 98)),
        )
        ax.add_collection(self._poly_coll)
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.set_xlabel("Easting", color=FG_TEXT, fontsize=7)
        ax.set_ylabel("Northing", color=FG_TEXT, fontsize=7)

        if self._cbar:
            self._cbar.remove()
        self._cbar = self._fig_map.colorbar(
            self._poly_coll, ax=ax, fraction=0.03, pad=0.02,
            label="Bed Elevation (m)")
        self._cbar.ax.yaxis.label.set_color(FG_TEXT)
        self._cbar.ax.tick_params(colors=FG_TEXT, labelsize=7)

        self._draw_histogram()
        self._canvas_map.draw_idle()

    def _draw_histogram(self, layer_interfaces=None):
        ax = self._ax_hist
        ax.clear()
        ax.set_facecolor(BG_PANEL)
        ax.tick_params(colors=FG_TEXT, labelsize=7)
        ax.set_title("Bed Elev.\nHistogram", color=FG_HEAD, fontsize=8)
        ax.set_xlabel("Frequency", color=FG_TEXT, fontsize=7)
        ax.set_ylabel("Elevation (m)", color=FG_TEXT, fontsize=7)

        face_z = self.grid["face_z"]
        all_valid = face_z[np.isfinite(face_z)]

        # Apply user-defined range filter
        try:
            h_min = float(self._hist_min_var.get())
            h_max = float(self._hist_max_var.get())
            if h_min >= h_max:
                raise ValueError
        except (tk.TclError, ValueError):
            h_min = float(np.nanmin(all_valid))
            h_max = float(np.nanmax(all_valid))

        valid = all_valid[(all_valid >= h_min) & (all_valid <= h_max)]
        if len(valid) == 0:
            valid = all_valid  # fallback to full range
            h_min, h_max = float(np.nanmin(valid)), float(np.nanmax(valid))

        ax.hist(valid, bins=60, range=(h_min, h_max), orientation="horizontal",
                color="#89b4fa", alpha=0.7, edgecolor="none")

        if layer_interfaces:
            for z in layer_interfaces:
                ax.axhline(z, color=FG_WARN, linewidth=1.2, linestyle="--", alpha=0.8)

        ax.set_ylim(h_min, h_max)
        self._canvas_map.draw_idle()

    def _apply_hist_range(self):
        """Redraw histogram clipped to the user-entered min/max."""
        if self.grid is None:
            return
        try:
            h_min = float(self._hist_min_var.get())
            h_max = float(self._hist_max_var.get())
            if h_min >= h_max:
                messagebox.showwarning("Range Error",
                    "Min elevation must be less than Max elevation.")
                return
        except tk.TclError:
            messagebox.showwarning("Range Error", "Enter valid numeric values.")
            return
        # collect current layer interfaces if any
        try:
            configs    = self._collect_layer_config()
            interfaces = self._compute_interfaces(configs)
        except Exception:
            interfaces = None
        self._draw_histogram(interfaces)
        self._status_var.set(
            f"Histogram range set to {h_min:.3f} \u2192 {h_max:.3f} m")

    def _reset_hist_range(self):
        """Reset histogram min/max to the full bed elevation range and redraw."""
        if self.grid is None:
            return
        self._hist_min_var.set(round(self.bed_min, 3))
        self._hist_max_var.set(round(self.bed_max, 3))
        try:
            configs    = self._collect_layer_config()
            interfaces = self._compute_interfaces(configs)
        except Exception:
            interfaces = None
        self._draw_histogram(interfaces)
        self._status_var.set(
            f"Histogram reset to full range: {self.bed_min:.3f} \u2192 {self.bed_max:.3f} m")

    # ─────────────────────────────────────────────────────────────────────────
    #  Transect drawing
    # ─────────────────────────────────────────────────────────────────────────

    def _on_map_scroll(self, event):
        """Zoom the map in/out on mouse-wheel scroll."""
        ax = self._ax_map
        if event.inaxes != ax:
            return
        factor = 0.85 if event.button == "up" else 1.0 / 0.85
        xdata, ydata = event.xdata, event.ydata
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        new_xlim = [xdata + (x - xdata) * factor for x in xlim]
        new_ylim = [ydata + (y - ydata) * factor for y in ylim]
        ax.set_xlim(new_xlim)
        ax.set_ylim(new_ylim)
        self._canvas_map.draw_idle()

    def _start_transect(self):
        if self.grid is None:
            messagebox.showinfo("Info", "Load a grid first.")
            return
        self._drawing_transect = True
        self._transect_pts     = []
        self._status_var.set(
            "Click on the map to add transect points.  "
            "Double-click OR press Enter to finish.")
        if self._cid_press:
            self._canvas_map.mpl_disconnect(self._cid_press)
        if self._cid_move:
            self._canvas_map.mpl_disconnect(self._cid_move)
        self._cid_press = self._canvas_map.mpl_connect(
            "button_press_event", self._on_map_click)
        self.root.bind("<Return>", lambda e: self._finish_transect())

    def _on_map_click(self, event):
        if not self._drawing_transect or event.inaxes != self._ax_map:
            return
        if event.dblclick:
            self._finish_transect()
            return
        x, y = event.xdata, event.ydata
        self._transect_pts.append((x, y))
        self._redraw_transect_line()

    def _redraw_transect_line(self):
        ax = self._ax_map
        pts = self._transect_pts
        if self._transect_line:
            try:
                self._transect_line.remove()
            except Exception:
                pass
            self._transect_line = None
        if self._transect_pts_plot:
            try:
                self._transect_pts_plot.remove()
            except Exception:
                pass
            self._transect_pts_plot = None
        if len(pts) >= 2:
            xs, ys = zip(*pts)
            self._transect_line, = ax.plot(xs, ys, "-", color=FG_WARN,
                                           linewidth=2, zorder=10)
            self._transect_pts_plot, = ax.plot(xs, ys, "o", color=FG_WARN,
                                               markersize=5, zorder=11)
        elif len(pts) == 1:
            self._transect_pts_plot, = ax.plot([pts[0][0]], [pts[0][1]],
                                               "o", color=FG_WARN,
                                               markersize=5, zorder=11)
        self._canvas_map.draw_idle()

    def _finish_transect(self):
        self._drawing_transect = False
        self.root.unbind("<Return>")
        if self._cid_press:
            self._canvas_map.mpl_disconnect(self._cid_press)
            self._cid_press = None
        if len(self._transect_pts) < 2:
            self._status_var.set("Need at least 2 points for a transect.")
            return
        self._status_var.set(
            f"Transect defined ({len(self._transect_pts)} pts). "
            "Click 'Apply Layers' to update profile.")
        self._update_profile()

    def _clear_transect(self):
        self._transect_pts = []
        self._redraw_transect_line()
        self._ax_prof.clear()
        self._ax_prof.set_facecolor(BG_PANEL)
        self._ax_prof.set_title(
            "Cross-section Profile  (draw transect on map)",
            color=FG_HEAD, fontsize=9)
        self._canvas_prof.draw_idle()

    # ─────────────────────────────────────────────────────────────────────────
    #  Profile / transect interpolation
    # ─────────────────────────────────────────────────────────────────────────

    def _sample_transect(self, n_pts=200):
        """Sample bed elevation along the drawn transect using face-centre data."""
        pts   = np.array(self._transect_pts)
        segs  = np.diff(pts, axis=0)
        dists = np.concatenate([[0], np.cumsum(np.hypot(segs[:, 0], segs[:, 1]))])
        total = dists[-1]
        if total == 0:
            return None, None

        # interpolate query points along polyline
        query_d  = np.linspace(0, total, n_pts)
        query_x  = np.interp(query_d, dists, pts[:, 0])
        query_y  = np.interp(query_d, dists, pts[:, 1])

        # nearest-neighbour lookup in face centres
        fx = self.grid["face_x"]
        fy = self.grid["face_y"]
        fz = self.grid["face_z"]
        good = np.isfinite(fx) & np.isfinite(fy) & np.isfinite(fz)

        # for large meshes just use nearest face
        from scipy.spatial import cKDTree
        tree = cKDTree(np.column_stack([fx[good], fy[good]]))
        _, idx = tree.query(np.column_stack([query_x, query_y]), workers=-1)
        bed_along = fz[good][idx]

        return query_d, bed_along

    def _collect_layer_config(self):
        """Parse zone widgets → list of zone config dicts (bottom → top)."""
        configs = []
        n_zones = int(self._n_zones_var.get())
        for i in range(n_zones):
            zvars = self._zone_vars[i]
            z_bot = float(zvars["bot"].get())
            z_top = float(zvars["top"].get())
            n     = int(zvars["n"].get())
            ltype = zvars["type"].get()
            values = [float(v.get()) for v in self._layer_entries[i]]
            configs.append({
                "type": ltype,
                "n": n,
                "boundary_bottom": z_bot,
                "boundary_top": z_top,
                "values": values,
            })
        return configs

    def _compute_interfaces(self, configs):
        """Return sorted list of absolute z elevations for all layer interfaces."""
        interfaces = set()
        for zone in configs:
            interfaces.add(zone["boundary_bottom"])
            interfaces.add(zone["boundary_top"])
            ltype = zone["type"]
            z_bot = zone["boundary_bottom"]
            z_top = zone["boundary_top"]
            for v in zone["values"]:
                if ltype == "z":
                    interfaces.add(float(v))
                else:
                    # convert sigma fraction to absolute z
                    interfaces.add(z_bot + float(v) * (z_top - z_bot))
        return sorted(interfaces)

    def _update_profile(self):
        if not self._transect_pts or len(self._transect_pts) < 2:
            return
        dist, bed = self._sample_transect()
        if dist is None:
            return
        configs    = self._collect_layer_config()
        interfaces = self._compute_interfaces(configs)
        self._plot_profile(dist, bed, interfaces)
        self._draw_histogram(interfaces)

    def _plot_profile(self, dist, bed, interfaces):
        ax = self._ax_prof
        ax.clear()
        ax.set_facecolor(BG_PANEL)
        for spine in ax.spines.values():
            spine.set_edgecolor(BTN_BG)
        ax.tick_params(colors=FG_TEXT, labelsize=8)
        ax.set_title("Cross-section Profile", color=FG_HEAD, fontsize=9)
        ax.set_xlabel("Distance along transect (m)", color=FG_TEXT, fontsize=8)
        ax.set_ylabel("Elevation (m)", color=FG_TEXT, fontsize=8)

        # fill bed
        ax.fill_between(dist, bed, np.nanmin(bed) - 1, color="#585b70", alpha=0.8, label="Bed")
        ax.plot(dist, bed, color=FG_TEXT, linewidth=1.2, label="Bed elevation")

        # layer interfaces
        max_wl = self._wl_var.get()
        for z in interfaces:
            lbl = f"z={z:.2f} m"
            ax.axhline(z, color=FG_WARN, linewidth=1.0, linestyle="--", alpha=0.85, label=lbl)

        # water level
        ax.axhline(max_wl, color="#a6e3a1", linewidth=1.5, linestyle=":",
                   alpha=0.9, label=f"Max WL={max_wl:.1f} m")

        ax.set_xlim(dist[0], dist[-1])
        # legend with unique entries
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        # only show first few
        items = list(by_label.items())
        if len(items) > 8:
            items = items[:3] + [("…more", ax.axhline(
                np.nan, color=FG_WARN, linewidth=1, linestyle="--"))] + items[-1:]
        ax.legend(
            [h for _, h in items[:8]],
            [l for l, _ in items[:8]],
            fontsize=7, loc="upper right",
            facecolor=BG_PANEL, edgecolor=BTN_BG, labelcolor=FG_TEXT,
        )

        self._canvas_prof.draw_idle()

    # ─────────────────────────────────────────────────────────────────────────
    #  Apply layers (refresh all plots)
    # ─────────────────────────────────────────────────────────────────────────

    def _apply_layers(self):
        if self.grid is None:
            messagebox.showinfo("Info", "Load a grid first.")
            return
        configs    = self._collect_layer_config()
        interfaces = self._compute_interfaces(configs)
        self._draw_histogram(interfaces)
        if self._transect_pts and len(self._transect_pts) >= 2:
            self._update_profile()
        self._status_var.set(
            f"Layer interfaces: {[f'{z:.2f}' for z in interfaces]}")

    # ─────────────────────────────────────────────────────────────────────────
    #  Write MDU
    # ─────────────────────────────────────────────────────────────────────────

    def _write_mdu(self):
        if not self.mdu_path:
            messagebox.showinfo("Info", "No MDU file loaded.")
            return

        try:
            configs = self._collect_layer_config()
        except Exception as exc:
            messagebox.showerror("Input error", str(exc))
            return

        mdu_dir      = os.path.dirname(self.mdu_path)
        total_layers = sum(z["n"] for z in configs)
        types        = [z["type"] for z in configs]
        is_pure_sigma = all(t == "sigma" for t in types)

        mdu = self.mdu_text

        # ── Step 1: strip ALL old layer keywords and comment blocks ──────────
        LAYER_KEYS = [
            "Kmx", "Layertype", "VertNodeFile",
            "ZlayBot", "ZlayTop",
            "NumTopSig", "NumTopSigUniform",
            "StretchType", "StretchCoef",
            "DzTop", "FloorLevTopLay", "DzTopUniAboveZ", "SigmaGrowthFactor",
        ]
        for key in LAYER_KEYS:
            mdu = re.sub(
                r"[ \t]*" + re.escape(key) + r"[ \t]*=.*(\n|$)",
                "",
                mdu, flags=re.IGNORECASE | re.MULTILINE,
            )
        # Remove all previous VerticalLayerDesigner comment blocks
        mdu = re.sub(
            r"\n*# --- Vertical Layer Configuration.*?# ---\n",
            "",
            mdu, flags=re.DOTALL,
        )

        def _kv(key, value, w=34):
            """Format a single MDU key = value line."""
            return f"{key:<{w}}= {value}"

        # ── Step 2: compute layer geometry and write support files ────────────
        if is_pure_sigma:
            # ── Pure sigma: Layertype=1, StretchType=1, StretchCoef inline ──
            layertype   = 1
            num_top_sig = 0

            # Per-layer thickness percentages, bottom-to-top order then reversed
            total_height = configs[-1]["boundary_top"] - configs[0]["boundary_bottom"]
            if total_height <= 0:
                total_height = 1.0
            pcts = []
            for zone in configs:
                zone_h = zone["boundary_top"] - zone["boundary_bottom"]
                w_frac = zone_h / total_height
                fracs  = [0.0] + list(zone["values"]) + [1.0]
                diffs  = np.diff(fracs).tolist()
                for d in diffs:
                    pcts.append(d * w_frac * 100.0)

            pcts_tb = list(reversed(pcts))          # top-to-bottom for MDU
            total_pct = sum(pcts_tb)
            if abs(total_pct - 100.0) > 1e-9:
                idx = pcts_tb.index(max(pcts_tb))
                pcts_tb[idx] += 100.0 - total_pct

            # Write layers.sigma for documentation (not referenced by MDU)
            sig_path = os.path.join(mdu_dir, "layers.sigma")
            try:
                with open(sig_path, "w", encoding="utf-8") as f:
                    f.write("# Sigma layer percentages – top to bottom, sum = 100\n")
                    f.write("# For reference only; distribution defined in MDU via StretchCoef\n")
                    for p in pcts_tb:
                        f.write(f"{p:.6f}\n")
            except Exception as e:
                messagebox.showerror("Write error", f"Failed to write layers.sigma:\n{e}")
                return

            coef_str  = ", ".join(f"{p:.4f}" for p in pcts_tb)
            layer_kv  = [
                _kv("Kmx",         str(total_layers)),
                _kv("Layertype",   "1"),
                _kv("StretchType", "1"),
                _kv("StretchCoef", coef_str),
            ]
            file_summary = (
                f"layers.sigma  – {total_layers} sigma layer(s), percentages top->bot\n"
                f"StretchCoef written inline in MDU"
            )

        else:
            # ── Z-only or Z-sigma hybrid: Layertype=2, VertNodeFile ──────────
            layertype = 2

            # Separate top sigma zone(s) from z zones (bottom->top order in configs)
            z_part     = list(configs)
            sigma_top  = []
            while z_part and z_part[-1]["type"] == "sigma":
                sigma_top.insert(0, z_part.pop())
            num_top_sig = sum(z["n"] for z in sigma_top)

            # Collect all z-interface elevations from the z portion
            z_iface_set = set()
            for zone in z_part:
                z_iface_set.add(zone["boundary_bottom"])
                z_iface_set.add(zone["boundary_top"])
                if zone["type"] == "z":
                    for v in zone["values"]:
                        z_iface_set.add(float(v))
                else:
                    # Sigma zone sandwiched inside z portion – bake to absolute z
                    zb, zt = zone["boundary_bottom"], zone["boundary_top"]
                    for f in [0.0] + list(zone["values"]) + [1.0]:
                        z_iface_set.add(zb + float(f) * (zt - zb))

            if not z_iface_set:
                # Edge case: all zones sigma except the outer boundaries
                z_iface_set.add(configs[0]["boundary_bottom"])
                z_iface_set.add(configs[-1]["boundary_top"])

            z_ifaces = sorted(z_iface_set, reverse=True)   # top to bottom
            zlay_top = max(z_iface_set)
            zlay_bot = min(z_iface_set)
            n_z_ifaces  = len(z_ifaces)
            n_z_layers  = n_z_ifaces - 1

            # Write layers.zgr – one interface elevation per line, top to bottom
            zgr_path = os.path.join(mdu_dir, "layers.zgr")
            try:
                with open(zgr_path, "w", encoding="utf-8") as f:
                    f.write("# Z-layer interface elevations (top to bottom)\n")
                    f.write("# Written by VerticalLayerDesigner\n")
                    f.write(f"# {n_z_ifaces} interfaces define {n_z_layers} z-layer(s)\n")
                    for zi in z_ifaces:
                        f.write(f"{zi:.4f}\n")
            except Exception as e:
                messagebox.showerror("Write error", f"Failed to write layers.zgr:\n{e}")
                return

            layer_kv = [
                _kv("Kmx",         str(total_layers)),
                _kv("Layertype",   "2"),
                _kv("VertNodeFile","layers.zgr"),
                _kv("ZlayTop",     f"{zlay_top:.4f}"),
                _kv("ZlayBot",     f"{zlay_bot:.4f}"),
            ]
            if num_top_sig > 0:
                layer_kv.append(_kv("NumTopSig",        str(num_top_sig)))
                layer_kv.append(_kv("NumTopSigUniform", "1"))

            # ── Write layers.sigma reference file for sigma zone (hybrid) ────
            sigma_warn = ""
            if sigma_top:
                sig_path = os.path.join(mdu_dir, "layers.sigma")
                try:
                    wl = float(self._wl_var.get())
                    with open(sig_path, "w", encoding="utf-8") as fs:
                        fs.write("# Sigma layer reference file – NOT read by D-Flow FM in hybrid mode\n")
                        fs.write("# Sigma layers are controlled by NumTopSig in the MDU.\n")
                        fs.write(f"# NumTopSig = {num_top_sig}  =>  {num_top_sig} UNIFORM sigma layers\n")
                        fs.write(f"# These layers span from ZlayTop = {zlay_top:.4f} m up to the\n")
                        fs.write(f"# free surface (Max WL ~ {wl:.3f} m).  D-Flow FM distributes\n")
                        fs.write(f"# them uniformly as equal fractions of local water depth above ZlayTop.\n")
                        fs.write("#\n")
                        fs.write(f"# Expected equal sigma layer fractions ({num_top_sig} layers, 0=bottom 1=top):\n")
                        equal_fracs = np.linspace(0.0, 1.0, num_top_sig + 1)
                        for k in range(num_top_sig):
                            bot_f = equal_fracs[k]
                            top_f = equal_fracs[k + 1]
                            pct = (top_f - bot_f) * 100.0
                            fs.write(f"# Layer {k+1}: {bot_f:.4f} -> {top_f:.4f} "
                                     f"({pct:.2f}% of depth above ZlayTop)\n")
                        # Check if GUI sigma fractions match uniform
                        all_sig_vals = []
                        for sz in sigma_top:
                            all_sig_vals.extend(sz["values"])
                        if all_sig_vals:
                            gui_fracs = np.array([0.0] + all_sig_vals + [1.0])
                            unif = np.linspace(0.0, 1.0, num_top_sig + 1)
                            if np.max(np.abs(gui_fracs - unif)) > 0.02:
                                sigma_warn = (
                                    f"\nNote: your GUI sigma fractions differ from uniform.\n"
                                    f"GUI fractions: {[f'{v:.3f}' for v in all_sig_vals]}\n"
                                    f"D-Flow FM always distributes NumTopSig layers uniformly.\n"
                                    f"Non-uniform sigma in hybrid mode is not supported by D-Flow FM."
                                )
                                fs.write("#\n")
                                fs.write("# WARNING: GUI sigma fractions differ from uniform!\n")
                                fs.write(f"# GUI interior fracs: {[f'{v:.4f}' for v in all_sig_vals]}\n")
                                fs.write("# D-Flow FM ignores these in NumTopSig mode – layers are uniform.\n")
                except Exception as e:
                    messagebox.showerror("Write error", f"Failed to write layers.sigma:\n{e}")
                    return
            # ──────────────────────────────────────────────────────────────────

            file_summary = (
                f"layers.zgr  – {n_z_ifaces} interfaces, {n_z_layers} z-layer(s)"
            )
            if num_top_sig > 0:
                wl_disp = float(self._wl_var.get())
                file_summary += (
                    f"\nSigma zone:  {num_top_sig} UNIFORM sigma layer(s) above "
                    f"ZlayTop = {zlay_top:.3f} m  (NumTopSig = {num_top_sig})\n"
                    f"             Sigma layers span ZlayTop -> water surface (~{wl_disp:.1f} m)\n"
                    f"             Controlled by NumTopSig in MDU – NOT by a separate file\n"
                    f"             layers.sigma written for reference only"
                )
                if sigma_warn:
                    file_summary += sigma_warn

        # ── Step 3: build comment block ───────────────────────────────────────
        interfaces = self._compute_interfaces(configs)
        n_z_lay_for_cmt = n_z_layers if not is_pure_sigma else 0
        n_sig_for_cmt   = num_top_sig

        cmt = ["# --- Vertical Layer Configuration (written by VerticalLayerDesigner) ---"]
        cmt.append(f"# Total layers: Kmx = {total_layers}")
        cmt.append(f"# Layertype = {'1 (all sigma)' if is_pure_sigma else '2 (z-layers + sigma on top)'}")
        cmt.append("#")
        for i, zone in enumerate(configs):
            tag = "layers.zgr" if zone["type"] == "z" else "NumTopSig (uniform, no file)"
            cmt.append(
                f"# Zone {i+1} ({zone['type'].upper()}): "
                f"{zone['boundary_bottom']:.3f} m -> {zone['boundary_top']:.3f} m, "
                f"{zone['n']} layer(s)  [{tag}]"
            )
        cmt.append("#")
        if not is_pure_sigma and num_top_sig > 0:
            cmt.append(
                f"# SIGMA layers:  {num_top_sig} uniform sigma layers above "
                f"ZlayTop = {zlay_top:.4f} m"
            )
            cmt.append(
                f"#                These are NOT in layers.zgr – controlled by NumTopSig = {num_top_sig}"
            )
            cmt.append("#")
        cmt.append("# Z-layer interfaces (m): "
                   + ", ".join(f"{z:.3f}" for z in interfaces
                               if not is_pure_sigma and z <= (zlay_top + 1e-6)))
        if not is_pure_sigma and num_top_sig > 0:
            sig_ifaces = [z for z in interfaces if z > (zlay_top - 1e-6)]
            cmt.append("# Sigma interfaces (m, from GUI): "
                       + ", ".join(f"{z:.3f}" for z in sig_ifaces))
        cmt.append("# ---")

        layer_block = "\n" + "\n".join(cmt) + "\n" + "\n".join(layer_kv) + "\n"

        # ── Step 4: insert the layer block just before [numerics] ─────────────
        if re.search(r"^\[numerics\]", mdu, re.IGNORECASE | re.MULTILINE):
            mdu = re.sub(
                r"(\[numerics\])",
                layer_block + r"\1",
                mdu, count=1, flags=re.IGNORECASE,
            )
        else:
            # Fallback: append inside [geometry]
            mdu = re.sub(
                r"(\[geometry\])",
                r"\1" + layer_block,
                mdu, count=1, flags=re.IGNORECASE,
            )

        # ── Step 5: write MDU ─────────────────────────────────────────────────
        try:
            with open(self.mdu_path, "w", encoding="utf-8") as f:
                f.write(mdu)
            self.mdu_text = mdu
            sig_str = (
                f"NumTopSig = {num_top_sig}" if not is_pure_sigma and num_top_sig > 0 else ""
            )
            messagebox.showinfo(
                "Success",
                f"MDU file updated:\n{self.mdu_path}\n\n"
                f"Kmx = {total_layers},  Layertype = {layertype}"
                + (f",  {sig_str}" if sig_str else "") + "\n\n"
                + file_summary,
            )
            self._status_var.set(
                f"Written: {os.path.basename(self.mdu_path)} | "
                f"Kmx={total_layers}, Layertype={layertype}"
                + (f", NumTopSig={num_top_sig}" if not is_pure_sigma and num_top_sig > 0 else "")
            )
        except Exception as exc:
            messagebox.showerror("Write error", str(exc))


# ═══════════════════════════════════════════════════════════════════════════════
#  Entry point
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    root = tk.Tk()
    app  = VerticalLayerDesigner(root)
    root.mainloop()


if __name__ == "__main__":
    main()

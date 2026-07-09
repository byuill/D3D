"""
Plot_D3DFM_History.py
=====================
Interactive desktop GUI to plot and compare Delft3D FM history file time series variables.
Supports overlaying additional runs (NetCDF) or observational data (CSV).
Built using Python's Tkinter and Matplotlib.
"""

import os
import sys
import re
import csv
import datetime
import warnings
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd
import requests
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import netCDF4 as nc

# Suppress warnings
warnings.filterwarnings("ignore")
matplotlib.use("TkAgg")

# ─────────────────────────────────────────────────────────────────────────────
# STYLE & COLOR DESIGN TOKENS
# ─────────────────────────────────────────────────────────────────────────────
BG_COLOR = "#0f172a"          # Very dark slate background
PANEL_COLOR = "#1e293b"       # Dark slate container panels
PANEL_BORDER = "#334155"      # Border slate
TEXT_COLOR = "#f8fafc"        # Off-white main text
TEXT_MUTED = "#94a3b8"        # Gray muted text
ACCENT_COLOR = "#0ea5e9"      # Sky Blue (for primary lines/actions)
ACCENT_GREEN = "#10b981"      # Emerald Green (for success/load actions)
ACCENT_RED = "#f43f5e"        # Rose Red (for delete/clear actions)
ACCENT_ORANGE = "#f97316"     # Orange (for secondary overlays)
ACCENT_PURPLE = "#8b5cf6"     # Violet (for alternative overlays)
ACCENT_YELLOW = "#eab308"     # Yellow (for secondary lines)

COLOR_CYCLE = [ACCENT_ORANGE, ACCENT_GREEN, ACCENT_PURPLE, ACCENT_YELLOW, ACCENT_RED, "#06b6d4", "#ec4899"]

STATION_DIM_NAMES = ("station", "stations")
CROSS_SECTION_DIM_NAMES = ("cross_section", "cross_sections")

M_TO_FT = 3.28084
M3S_TO_FT3S = 35.3146667

OBS_STATIONS = {
    "southwest_pass": {
        "display_name": "Southwest Pass Jetty",
        "cwms_ts_id": "SWPass_EJetty.Stage.Inst.1Hour.0.rev",
        "cwms_office": "MVN",
        "has_stage": True,
        "has_flow": False,
        "coops_id": "8760922",
        "nwps_id": "SWBL1"
    },
    "head_of_passes": {
        "display_name": "Head of Passes",
        "cwms_ts_id": "Head_of_Passes.Stage.Inst.1Hour.0.rev",
        "cwms_office": "MVN",
        "has_stage": True,
        "has_flow": False,
        "nwps_id": "HPGL1"
    },
    "venice": {
        "display_name": "Venice",
        "cwms_ts_id": "Venice.Stage.Inst.1Hour.0.rev",
        "cwms_office": "MVN",
        "has_stage": True,
        "has_flow": False,
        "coops_id": "8760849",
        "nwps_id": "VNCL1"
    },
    "empire": {
        "display_name": "Empire",
        "cwms_ts_id": "Empire.Stage.Inst.1Hour.0.rev",
        "cwms_office": "MVN",
        "has_stage": True,
        "has_flow": False,
        "nwps_id": "EMPL1"
    },
    "belle_chasse": {
        "display_name": "Belle Chasse",
        "cwms_ts_id": "Belle_Chasse.Stage.Inst.15Minutes.0.raw",
        "cwms_office": "MVN",
        "has_stage": True,
        "has_flow": True,
        "usgs_id": "07374525",
        "nwps_id": "MBCL1"
    },
    "carrollton": {
        "display_name": "Carrollton",
        "cwms_ts_id": "New_Orleans.Stage.Inst.1Hour.0.rev",
        "cwms_office": "MVN",
        "has_stage": True,
        "has_flow": False,
        "coops_id": "8761955",
        "nwps_id": "NORL1"
    },
    "reserve": {
        "display_name": "Reserve",
        "cwms_ts_id": "Reserve.Stage.Inst.1Hour.0.rev",
        "cwms_office": "MVN",
        "has_stage": True,
        "has_flow": False,
        "nwps_id": "RRVL1"
    },
    "tarbert_landing": {
        "display_name": "Tarbert Landing",
        "cwms_ts_id": "Red_River_Ldg.Stage.Inst.1Hour.0.rev",
        "cwms_flow_ts_id": "Red_River_Ldg.Flow.Inst.~1Day.0.DailyComputed",
        "cwms_office": "MVN",
        "has_stage": True,
        "has_flow": True,
        "nwps_id": "RRLL1"
    }
}

EXPORT_LAYOUTS = {
    "small": {
        "label": "Small",
        "description": "6 plots/page layout (2 columns x 3 rows)",
        "figsize": (3.75, 3.33),
        "title_fontsize": 10,
        "axis_label_fontsize": 10,
        "tick_fontsize": 10,
        "legend_fontsize": 8,
    },
    "large": {
        "label": "Large",
        "description": "2 plots/page layout (1 column x 2 rows)",
        "figsize": (7.5, 5.0),
        "title_fontsize": 10,
        "axis_label_fontsize": 12,
        "tick_fontsize": 10,
        "legend_fontsize": 8,
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# HELPER UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def find_local_his_files(start_dir):
    """Recursively search for *_his.nc files in the workspace, skipping venvs."""
    his_files = []
    for root, dirs, files in os.walk(start_dir):
        if any(skip in root for skip in ["DDR_venv", ".git", "__pycache__", ".idea", ".vscode"]):
            continue
        for file in files:
            if file.endswith("_his.nc"):
                his_files.append(os.path.join(root, file))
    return sorted(his_files)

def decode_char_array(var):
    """Decode a character array (e.g. station_name) into a list of strings."""
    try:
        if var.ndim == 2:
            names = nc.chartostring(var[:])
            return [s.strip() for s in names]
    except Exception:
        pass
    try:
        # Fallback manual reconstruction
        strings = []
        for row in var[:]:
            s = b"".join(row).decode("utf-8", errors="ignore").strip()
            strings.append(s)
        return strings
    except Exception:
        pass
    return []

def get_matching_dimension_name(dimensions, candidates):
    """Return the first candidate dimension name present in a variable or dataset."""
    for dim_name in candidates:
        if dim_name in dimensions:
            return dim_name
    return None

def normalize_unit_string(unit):
    """Normalize unit strings so equivalent NetCDF conventions map together."""
    if not unit:
        return ""
    normalized = str(unit).strip().lower().replace("³", "3")
    compact = normalized.replace(" ", "")
    if compact == "m":
        return "m"
    if compact in {"m3/s", "m3s-1", "m^3/s", "m^3s-1", "m^3s^-1", "m3sec-1", "m3sec^-1"}:
        return "m3/s"
    return compact

def convert_series_to_display_units(values, units, use_imperial_units):
    """Convert supported series between SI and imperial display units."""
    arr = np.array(values, dtype=float)
    unit_key = normalize_unit_string(units)
    
    if use_imperial_units:
        if unit_key == "m":
            return arr * M_TO_FT, "ft"
        if unit_key == "m3/s":
            return arr * M3S_TO_FT3S, "ft3/s"
        return arr, units
    else:
        if unit_key == "ft":
            return arr / M_TO_FT, "m"
        if unit_key == "ft3/s":
            return arr / M3S_TO_FT3S, "m3/s"
        return arr, units

def sanitize_file_stem(text):
    """Create a filesystem-friendly file stem."""
    cleaned = []
    for char in str(text):
        if char.isalnum() or char in ("-", "_"):
            cleaned.append(char)
        elif char in (" ", "/", "\\", ":", "(", ")", "[", "]"):
            cleaned.append("_")
    stem = "".join(cleaned).strip("_")
    return stem or "plot"

def get_station_names(ds):
    """Retrieve observation station names from the dataset."""
    for name_var in ["station_name", "station_id"]:
        if name_var in ds.variables:
            names = decode_char_array(ds.variables[name_var])
            if names:
                return names
    station_dim = get_matching_dimension_name(ds.dimensions, STATION_DIM_NAMES)
    if station_dim:
        return [f"Station {i}" for i in range(len(ds.dimensions[station_dim]))]
    return []

def get_cross_section_names(ds):
    """Retrieve cross-section names from the dataset."""
    if "cross_section_name" in ds.variables:
        names = decode_char_array(ds.variables["cross_section_name"])
        if names:
            return names
    cross_section_dim = get_matching_dimension_name(ds.dimensions, CROSS_SECTION_DIM_NAMES)
    if cross_section_dim:
        return [f"Cross Section {i}" for i in range(len(ds.dimensions[cross_section_dim]))]
    return []

def parse_date_string(s):
    """Parse date-time strings with common formats, fallback to isoformat."""
    s = s.strip()
    formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%m/%d/%Y %H:%M:%S",
        "%m/%d/%Y %H:%M",
        "%m/%d/%Y",
        "%d-%m-%Y %H:%M:%S",
        "%d-%m-%Y",
    ]
    for fmt in formats:
        try:
            return datetime.datetime.strptime(s, fmt)
        except ValueError:
            pass
    try:
        return datetime.datetime.fromisoformat(s)
    except Exception:
        pass
    raise ValueError(f"Could not parse date string: '{s}'")

def read_csv_columns(file_path):
    """Read CSV headers or generate placeholder column indices."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        try:
            headers = next(reader)
            # Check if it looks like headers or raw data
            is_numeric = False
            try:
                float(headers[0])
                is_numeric = True
            except (ValueError, IndexError):
                pass
            if is_numeric:
                f.seek(0)
                first_row = next(csv.reader(f))
                headers = [f"Col {i} (Raw data)" for i in range(len(first_row))]
        except StopIteration:
            headers = []
    return headers

def load_csv_data(file_path, time_col_idx, value_col_idx, has_header=True, scale=1.0, offset=0.0):
    """Extract, parse, scale, and offset CSV column values."""
    times = []
    values = []
    skipped = 0
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        if has_header:
            try:
                next(reader)
            except StopIteration:
                pass
        for row in reader:
            if not row or len(row) <= max(time_col_idx, value_col_idx):
                skipped += 1
                continue
            t_str = row[time_col_idx]
            v_str = row[value_col_idx]
            try:
                dt = parse_date_string(t_str)
                val = float(v_str) * scale + offset
                times.append(dt)
                values.append(val)
            except Exception:
                skipped += 1
                continue
    return times, values, skipped


def parse_bc_time_unit(unit_str, default_ref_date=datetime.datetime(2001, 1, 1)):
    """
    Parses time unit strings like "seconds since 2001-01-01 00:00:00".
    Returns (time_unit, ref_date)
    """
    unit_str = unit_str.strip().lower()
    if " since " in unit_str:
        parts = unit_str.split(" since ")
        time_unit = parts[0].strip()
        ref_str = parts[1].strip()
        try:
            ref_date = parse_date_string(ref_str)
        except Exception:
            try:
                ref_date = pd.to_datetime(ref_str).to_pydatetime()
                if ref_date.tzinfo is not None:
                    ref_date = ref_date.replace(tzinfo=None)
            except Exception:
                ref_date = default_ref_date
    else:
        time_unit = unit_str
        ref_date = default_ref_date
    return time_unit, ref_date


def parse_bc_file_with_ref(file_path, default_ref_date=datetime.datetime(2001, 1, 1)):
    """
    Parses a Delft3D FM .bc file.
    Returns a dictionary structure:
    {
        boundary_name: {
            node_name: {
                "times": [datetime, ...],
                "values": [float, ...],
                "quantity": str,
                "unit": str,
                "full_name": str
            }
        }
    }
    """
    boundaries = {}
    
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
    except Exception as e:
        raise RuntimeError(f"Could not read file: {e}")
        
    blocks = re.split(r'(?i)^\s*\[forcing\]\s*$', content, flags=re.MULTILINE)
    
    for block in blocks[1:]:
        lines = block.splitlines()
        
        meta = {}
        quantities = []
        units = []
        data_lines = []
        
        for line in lines:
            line_str = line.strip()
            if not line_str or line_str.startswith("#") or line_str.startswith(";"):
                continue
            if line_str.startswith("["):
                continue
            if "=" in line_str:
                parts = line_str.split("=", 1)
                k = parts[0].strip().lower()
                v = parts[1].strip()
                if k == "quantity":
                    quantities.append(v)
                elif k == "unit":
                    units.append(v)
                else:
                    meta[k] = v
            else:
                parts = line_str.split()
                if len(parts) >= 2:
                    try:
                        float(parts[0])
                        float(parts[1])
                        data_lines.append(parts)
                    except ValueError:
                        pass
        
        name = meta.get("name", "")
        function = meta.get("function", "")
        
        if not name or function.lower() != "timeseries":
            continue
            
        if len(quantities) < 2 or len(units) < 2:
            continue
            
        time_qty = quantities[0]
        time_unit = units[0]
        data_qty = quantities[1]
        data_unit = units[1]
        
        if data_qty.lower() not in ["dischargebnd", "waterlevelbnd"]:
            continue
            
        time_unit_type, ref_date = parse_bc_time_unit(time_unit, default_ref_date)
        
        times = []
        values = []
        for parts in data_lines:
            try:
                t_val = float(parts[0])
                val = float(parts[1])
                
                if time_unit_type == "seconds":
                    dt = ref_date + datetime.timedelta(seconds=t_val)
                elif time_unit_type == "minutes":
                    dt = ref_date + datetime.timedelta(minutes=t_val)
                elif time_unit_type == "hours":
                    dt = ref_date + datetime.timedelta(hours=t_val)
                elif time_unit_type == "days":
                    dt = ref_date + datetime.timedelta(days=t_val)
                else:
                    dt = ref_date + datetime.timedelta(seconds=t_val)
                    
                times.append(dt)
                values.append(val)
            except Exception:
                pass
                
        if not times:
            continue
            
        if "_" in name:
            boundary_name, node_name = name.split("_", 1)
        else:
            boundary_name = name
            node_name = name
            
        if boundary_name not in boundaries:
            boundaries[boundary_name] = {}
            
        boundaries[boundary_name][node_name] = {
            "times": times,
            "values": values,
            "quantity": data_qty,
            "unit": data_unit,
            "full_name": name
        }
        
    return boundaries


# ─────────────────────────────────────────────────────────────────────────────
# TOOLTIP UTILITY
# ─────────────────────────────────────────────────────────────────────────────

class ToolTip:
    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tip_window = None
        self.widget.bind("<Enter>", self.show_tip)
        self.widget.bind("<Leave>", self.hide_tip)

    def show_tip(self, event=None):
        if self.tip_window or not self.text:
            return
        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + 25
        self.tip_window = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(1)
        tw.wm_geometry(f"+{x}+{y}")
        label = tk.Label(tw, text=self.text, justify=tk.LEFT,
                         background=PANEL_COLOR, foreground=TEXT_COLOR,
                         relief=tk.SOLID, borderwidth=1,
                         font=("Arial", 9))
        label.pack(ipadx=6, ipady=3)

    def hide_tip(self, event=None):
        tw = self.tip_window
        self.tip_window = None
        if tw:
            tw.destroy()


# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM MATPLOTLIB TOOLBAR (DARK THEME)
# ─────────────────────────────────────────────────────────────────────────────

class DarkThemeNavigationToolbar(NavigationToolbar2Tk):
    def __init__(self, canvas, parent):
        super().__init__(canvas, parent)
        self.config(background=PANEL_COLOR)
        for child in self.winfo_children():
            try:
                child.config(
                    background=PANEL_COLOR,
                    foreground=TEXT_COLOR,
                    activebackground=PANEL_BORDER,
                    activeforeground=ACCENT_COLOR,
                    relief=tk.FLAT
                )
            except Exception:
                pass


# ─────────────────────────────────────────────────────────────────────────────
# MAIN APPLICATION CLASS
# ─────────────────────────────────────────────────────────────────────────────

class D3DFMHistoryPlotterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Delft3D FM History File Plotter")
        self.root.geometry("1280 gallant" if False else "1300x850")
        self.root.configure(bg=BG_COLOR)

        # Application state
        self.current_file_path = None
        self.current_ds = None
        self.station_names = []
        self.cross_section_names = []
        self.time_dependent_vars = []
        self.var_mapping = {}
        self.overlays = []
        self.overlay_color_idx = 0
        self.use_imperial_units = False
        self.x_axis_log = False
        self.y_axis_log = False
        self.import_units = "Imperial"
        self.sim_times = []

        # Configure styles
        self.setup_styles()

        # Build GUI Layout
        self.build_ui()

        # Auto-discover history files in the workspace directory
        workspace_dir = os.path.abspath(os.path.dirname(__file__))
        local_his_files = find_local_his_files(workspace_dir)
        if local_his_files:
            self.quick_load_cb.config(values=local_his_files)
            # Default to the first found file
            self.quick_load_cb.set(local_his_files[0])
            self.load_history_file(local_his_files[0])
        else:
            self.file_label.config(text="No Delft3D FM history files found. Please browse.")

    def setup_styles(self):
        """Configure default fonts and styles for widgets."""
        self.root.option_add("*Font", "Arial 9")
        
        # Configure combobox colors for ttk (used in dropdowns)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TCombobox", 
                        fieldbackground=PANEL_COLOR, 
                        background=PANEL_BORDER, 
                        foreground=TEXT_COLOR,
                        arrowcolor=TEXT_COLOR,
                        bordercolor=PANEL_BORDER,
                        lightcolor=PANEL_BORDER,
                        darkcolor=PANEL_BORDER)
        style.map("TCombobox", fieldbackground=[("readonly", PANEL_COLOR)])

        # Configure Notebook colors for ttk
        style.configure("TNotebook", background=BG_COLOR, borderwidth=0)
        style.configure("TNotebook.Tab", background=PANEL_COLOR, foreground=TEXT_MUTED, padding=[10, 5], font=("Arial", 9, "bold"))
        style.map("TNotebook.Tab",
                  background=[("selected", PANEL_COLOR), ("active", PANEL_BORDER)],
                  foreground=[("selected", ACCENT_COLOR), ("active", TEXT_COLOR)])

        plt.rcParams.update({
            "font.family": "DejaVu Sans",
            "figure.facecolor": BG_COLOR,
            "text.color": TEXT_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
        })

    def build_ui(self):
        """Build the master frame layout of the dashboard."""
        # 1. Header Title Frame
        header = tk.Frame(self.root, bg=PANEL_COLOR, height=60, borderwidth=1, relief=tk.SOLID, highlightbackground=PANEL_BORDER)
        header.pack(side=tk.TOP, fill=tk.X)
        header.pack_propagate(False)

        tk.Label(header, text="DELFT3D FM HISTORY FILE PLOTTER", fg=ACCENT_COLOR, bg=PANEL_COLOR, font=("Arial", 14, "bold")).pack(side=tk.LEFT, padx=20, pady=(8, 0))
        tk.Label(header, text="Interactive calibration & QAQC visualization", fg=TEXT_MUTED, bg=PANEL_COLOR, font=("Arial", 9, "italic")).pack(side=tk.LEFT, padx=10, pady=(13, 0))

        # 2. Main Work Area Frame
        main_content = tk.Frame(self.root, bg=BG_COLOR)
        main_content.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True, padx=15, pady=15)

        # Left Panel (Control Panel Sidebar)
        self.sidebar = tk.Frame(main_content, bg=BG_COLOR, width=380)
        self.sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        self.sidebar.pack_propagate(False)

        # Right Panel (Plot view)
        self.plot_frame = tk.Frame(main_content, bg=PANEL_COLOR, highlightthickness=1, highlightbackground=PANEL_BORDER)
        self.plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.build_sidebar()
        self.build_plot_area()

    def build_sidebar(self):
        """Construct panels in the control sidebar."""
        # Panel A: Main File Selector
        file_section = tk.LabelFrame(self.sidebar, text="Main History File (.nc)", fg=TEXT_COLOR, bg=PANEL_COLOR, bd=1, relief=tk.SOLID, padx=10, pady=10, font=("Arial", 9, "bold"))
        file_section.pack(fill=tk.X, pady=(0, 10))

        # Quick Load Combobox
        tk.Label(file_section, text="Auto-detected files:", fg=TEXT_MUTED, bg=PANEL_COLOR).pack(anchor=tk.W, pady=(0, 2))
        self.quick_load_cb = ttk.Combobox(file_section, state="readonly", width=40)
        self.quick_load_cb.pack(fill=tk.X, pady=(0, 8))
        self.quick_load_cb.bind("<<ComboboxSelected>>", lambda e: self.load_history_file(self.quick_load_cb.get()))

        # File browse and label
        btn_frame = tk.Frame(file_section, bg=PANEL_COLOR)
        btn_frame.pack(fill=tk.X)

        self.make_button(btn_frame, "Browse Files...", self.browse_history_file, bg_color=ACCENT_COLOR).pack(side=tk.LEFT)
        self.file_label = tk.Label(btn_frame, text="Select file...", fg=TEXT_COLOR, bg=PANEL_COLOR, font=("Arial", 9, "normal"), anchor=tk.W)
        self.file_label.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10, 0))
        self.file_tooltip = ToolTip(self.file_label, "")

        # Create Notebook for tabs inside sidebar
        notebook = ttk.Notebook(self.sidebar)
        notebook.pack(fill=tk.BOTH, expand=True)

        # Tab 1: Model Result Frame
        tab_model = tk.Frame(notebook, bg=BG_COLOR)
        notebook.add(tab_model, text="Model Result")

        # Tab 2: Observed Gages Frame
        tab_obs = tk.Frame(notebook, bg=BG_COLOR)
        notebook.add(tab_obs, text="Observed Gages")

        # Panel B: Variable & Subfield Selector (inside Tab 1)
        var_section = tk.LabelFrame(tab_model, text="Select Variable & Subfield", fg=TEXT_COLOR, bg=PANEL_COLOR, bd=1, relief=tk.SOLID, padx=10, pady=10, font=("Arial", 9, "bold"))
        var_section.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        # Variable scroll list
        tk.Label(var_section, text="Variables in History File:", fg=TEXT_MUTED, bg=PANEL_COLOR).pack(anchor=tk.W, pady=(0, 2))
        v_list_frame = tk.Frame(var_section, bg=PANEL_COLOR)
        v_list_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        self.var_listbox = tk.Listbox(v_list_frame, bg=BG_COLOR, fg=TEXT_COLOR, selectbackground=ACCENT_COLOR, borderwidth=0, font=("Arial", 9), selectmode=tk.SINGLE, exportselection=False)
        self.var_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        v_scroll = tk.Scrollbar(v_list_frame, orient=tk.VERTICAL, command=self.var_listbox.yview)
        v_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.var_listbox.config(yscrollcommand=v_scroll.set)
        self.var_listbox.bind("<<ListboxSelect>>", self.on_var_selected)

        # Station / Cross-section scroll list
        self.sub_label = tk.Label(var_section, text="Select Subfield:", fg=TEXT_MUTED, bg=PANEL_COLOR)
        self.sub_label.pack(anchor=tk.W, pady=(0, 2))
        s_list_frame = tk.Frame(var_section, bg=PANEL_COLOR)
        s_list_frame.pack(fill=tk.BOTH, expand=True)

        self.sub_listbox = tk.Listbox(s_list_frame, bg=BG_COLOR, fg=TEXT_COLOR, selectbackground=ACCENT_COLOR, borderwidth=0, font=("Arial", 9), selectmode=tk.SINGLE, exportselection=False)
        self.sub_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        s_scroll = tk.Scrollbar(s_list_frame, orient=tk.VERTICAL, command=self.sub_listbox.yview)
        s_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.sub_listbox.config(yscrollcommand=s_scroll.set)

        # Actions & overlays section (inside Tab 1)
        action_section = tk.LabelFrame(tab_model, text="Overlay & Actions", fg=TEXT_COLOR, bg=PANEL_COLOR, bd=1, relief=tk.SOLID, padx=10, pady=10, font=("Arial", 9, "bold"))
        action_section.pack(fill=tk.X, pady=(0, 0))

        self.make_button(action_section, "Generate Time Series Plot", self.plot_data, bg_color=ACCENT_COLOR).pack(fill=tk.X, pady=(0, 8))
        self.make_button(action_section, "View BC", self.open_bc_dialog, bg_color=ACCENT_COLOR).pack(fill=tk.X, pady=(0, 8))

        quick_action_frame = tk.Frame(action_section, bg=PANEL_COLOR)
        quick_action_frame.pack(fill=tk.X, pady=(0, 8))

        self.unit_toggle_btn = self.make_dark_button(quick_action_frame, "Show Imperial Units", self.toggle_unit_system)
        self.unit_toggle_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.pin_plot_btn = self.make_dark_button(quick_action_frame, "Pin Current Plot", self.pin_current_series)
        self.pin_plot_btn.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))

        export_action_frame = tk.Frame(action_section, bg=PANEL_COLOR)
        export_action_frame.pack(fill=tk.X, pady=(0, 8))

        self.save_plot_btn = self.make_dark_button(export_action_frame, "Save Plot as JPG", self.save_plot_as_jpg)
        self.save_plot_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.save_csv_btn = self.make_dark_button(export_action_frame, "Save Series as CSV", self.save_timeseries_as_csv)
        self.save_csv_btn.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))

        axis_scale_frame = tk.Frame(action_section, bg=PANEL_COLOR)
        axis_scale_frame.pack(fill=tk.X, pady=(0, 8))

        self.x_log_btn = self.make_dark_button(axis_scale_frame, "X Axis: Linear", self.toggle_x_axis_log)
        self.x_log_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.y_log_btn = self.make_dark_button(axis_scale_frame, "Y Axis: Linear", self.toggle_y_axis_log)
        self.y_log_btn.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))

        # Load additional overlays
        overlay_btn_frame = tk.Frame(action_section, bg=PANEL_COLOR)
        overlay_btn_frame.pack(fill=tk.X, pady=(0, 8))
        self.make_green_button(overlay_btn_frame, "+ Add Delft3D NC Overlay", self.open_nc_overlay_dialog).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.make_green_button(overlay_btn_frame, "+ Add Obs CSV Overlay", self.open_csv_overlay_dialog).pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))

        # Loaded overlays list container
        tk.Label(action_section, text="Active Pinned / Comparison Series:", fg=TEXT_MUTED, bg=PANEL_COLOR).pack(anchor=tk.W, pady=(4, 2))
        
        # Scrollable list of overlays
        overlay_list_container = tk.Frame(action_section, bg=PANEL_COLOR, height=120, borderwidth=1, relief=tk.SOLID, highlightbackground=PANEL_BORDER)
        overlay_list_container.pack(fill=tk.X, expand=True)
        overlay_list_container.pack_propagate(False)

        self.overlay_canvas = tk.Canvas(overlay_list_container, bg=PANEL_COLOR, highlightthickness=0)
        self.overlay_scroll = tk.Scrollbar(overlay_list_container, orient=tk.VERTICAL, command=self.overlay_canvas.yview)
        self.overlay_list_inner = tk.Frame(self.overlay_canvas, bg=PANEL_COLOR)

        self.overlay_list_inner.bind("<Configure>", lambda e: self.overlay_canvas.configure(scrollregion=self.overlay_canvas.bbox("all")))
        self.overlay_canvas.create_window((0, 0), window=self.overlay_list_inner, anchor="nw")
        self.overlay_canvas.configure(yscrollcommand=self.overlay_scroll.set)

        self.overlay_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.overlay_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.update_overlay_list()

        # Build observed gages tab (Tab 2)
        self.build_observed_gages_tab(tab_obs)

        # Tab 3: Calibration Tools
        tab_cal = tk.Frame(notebook, bg=BG_COLOR)
        notebook.add(tab_cal, text="Calibration Tools")
        self.build_calibration_tools_tab(tab_cal)

    def build_observed_gages_tab(self, parent):
        """Construct observed gages import controls in Tab 2."""
        # Scrollable container for the tab content
        container = tk.Frame(parent, bg=BG_COLOR)
        container.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Frame 1: Date Range & Offset
        config_frame = tk.LabelFrame(container, text="Data Import Options", fg=TEXT_COLOR, bg=PANEL_COLOR, bd=1, relief=tk.SOLID, padx=10, pady=10, font=("Arial", 9, "bold"))
        config_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Start Date
        tk.Label(config_frame, text="Start Date (YYYY-MM-DD HH:MM):", fg=TEXT_MUTED, bg=PANEL_COLOR).pack(anchor=tk.W, pady=(0, 2))
        self.obs_start_entry = tk.Entry(config_frame, bg=BG_COLOR, fg=TEXT_COLOR, insertbackground=TEXT_COLOR, bd=1, relief=tk.SOLID)
        self.obs_start_entry.pack(fill=tk.X, pady=(0, 8))
        self.obs_start_entry.insert(0, "2023-04-01 00:00")
        
        # End Date
        tk.Label(config_frame, text="End Date (YYYY-MM-DD HH:MM):", fg=TEXT_MUTED, bg=PANEL_COLOR).pack(anchor=tk.W, pady=(0, 2))
        self.obs_end_entry = tk.Entry(config_frame, bg=BG_COLOR, fg=TEXT_COLOR, insertbackground=TEXT_COLOR, bd=1, relief=tk.SOLID)
        self.obs_end_entry.pack(fill=tk.X, pady=(0, 8))
        self.obs_end_entry.insert(0, "2023-04-10 00:00")
        
        # Offset
        tk.Label(config_frame, text="Vertical Stage Offset:", fg=TEXT_MUTED, bg=PANEL_COLOR).pack(anchor=tk.W, pady=(0, 2))
        offset_sub = tk.Frame(config_frame, bg=PANEL_COLOR)
        offset_sub.pack(fill=tk.X)
        self.obs_offset_entry = tk.Entry(offset_sub, bg=BG_COLOR, fg=TEXT_COLOR, insertbackground=TEXT_COLOR, bd=1, relief=tk.SOLID, width=15)
        self.obs_offset_entry.pack(side=tk.LEFT, pady=(0, 4))
        self.obs_offset_entry.insert(0, "0.0")
        
        unit_text = "feet" if self.use_imperial_units else "meters"
        self.offset_unit_lbl = tk.Label(offset_sub, text=f"offset in {unit_text}", fg=TEXT_MUTED, bg=PANEL_COLOR, font=("Arial", 8, "italic"))
        self.offset_unit_lbl.pack(side=tk.LEFT, padx=5)

        # Raw Observed Units
        tk.Label(config_frame, text="Raw Observed Units:", fg=TEXT_MUTED, bg=PANEL_COLOR).pack(anchor=tk.W, pady=(4, 2))
        self.import_unit_btn = self.make_dark_button(config_frame, "Imperial (feet/cfs)" if self.import_units == "Imperial" else "SI (meters/cms)", self.toggle_import_units)
        self.import_unit_btn.pack(fill=tk.X, pady=(0, 4))

        # Import with QAQC Checkbox
        self.import_qaqc_var = tk.BooleanVar(value=False)
        self.qaqc_cb = tk.Checkbutton(
            config_frame, text="Import with QAQC", variable=self.import_qaqc_var,
            fg=TEXT_COLOR, bg=PANEL_COLOR, activebackground=PANEL_COLOR, activeforeground=TEXT_COLOR,
            selectcolor=BG_COLOR, font=("Arial", 9, "bold")
        )
        self.qaqc_cb.pack(anchor=tk.W, pady=(4, 4))
        
        # Frame 2: Gage Selection List
        gages_frame = tk.LabelFrame(container, text="Lower Mississippi River Gages", fg=TEXT_COLOR, bg=PANEL_COLOR, bd=1, relief=tk.SOLID, padx=8, pady=8, font=("Arial", 9, "bold"))
        gages_frame.pack(fill=tk.BOTH, expand=True)
        
        # Create a scrollable list inside gages_frame
        canvas = tk.Canvas(gages_frame, bg=PANEL_COLOR, highlightthickness=0)
        scroll = tk.Scrollbar(gages_frame, orient=tk.VERTICAL, command=canvas.yview)
        inner_frame = tk.Frame(canvas, bg=PANEL_COLOR)
        
        inner_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=inner_frame, anchor="nw")
        canvas.configure(yscrollcommand=scroll.set)
        
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Grid Header inside scrollable inner_frame
        headers = ["Station", "Stage", "Flow"]
        for col_idx, text in enumerate(headers):
            lbl = tk.Label(inner_frame, text=text, fg=TEXT_MUTED, bg=PANEL_COLOR, font=("Arial", 9, "bold"))
            lbl.grid(row=0, column=col_idx, sticky=tk.W if col_idx == 0 else "", padx=5, pady=4)
            
        # Draw stations
        station_list = [
            ("southwest_pass", "Southwest Pass Jetty"),
            ("head_of_passes", "Head of Passes"),
            ("venice", "Venice"),
            ("empire", "Empire"),
            ("belle_chasse", "Belle Chasse"),
            ("carrollton", "Carrollton"),
            ("reserve", "Reserve"),
            ("tarbert_landing", "Tarbert Landing")
        ]
        
        for idx, (key, display_name) in enumerate(station_list):
            row_idx = idx + 1
            # Station Name
            lbl = tk.Label(inner_frame, text=display_name, fg=TEXT_COLOR, bg=PANEL_COLOR, font=("Arial", 8, "bold"), anchor=tk.W)
            lbl.grid(row=row_idx, column=0, sticky=tk.W, padx=5, pady=4)
            
            # Import Stage Button
            stage_btn = tk.Button(
                inner_frame, text="Stage",
                command=lambda k=key: self.trigger_observed_import(k, "stage"),
                bg=ACCENT_COLOR, fg=TEXT_COLOR, relief=tk.FLAT, bd=0, font=("Arial", 8, "bold"), cursor="hand2", padx=6, pady=2
            )
            stage_btn.grid(row=row_idx, column=1, padx=4, pady=4)
            
            # Import Flow Button
            has_flow = (key in ["belle_chasse", "tarbert_landing"])
            flow_btn = tk.Button(
                inner_frame, text="Flow",
                command=lambda k=key: self.trigger_observed_import(k, "flow"),
                bg=ACCENT_GREEN if has_flow else PANEL_BORDER,
                fg=TEXT_COLOR if has_flow else TEXT_MUTED,
                state=tk.NORMAL if has_flow else tk.DISABLED,
                relief=tk.FLAT, bd=0, font=("Arial", 8, "bold"), cursor="hand2" if has_flow else "arrow", padx=6, pady=2
            )
            flow_btn.grid(row=row_idx, column=2, padx=4, pady=4)
    def build_calibration_tools_tab(self, parent):
        """Construct the Calibration Tools panel in Tab 3."""
        container = tk.Frame(parent, bg=BG_COLOR)
        container.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # ── Section: Comparison Reports ──────────────────────────────────────
        report_section = tk.LabelFrame(
            container, text="Comparison Reports",
            fg=TEXT_COLOR, bg=PANEL_COLOR, bd=1, relief=tk.SOLID,
            padx=10, pady=10, font=("Arial", 9, "bold")
        )
        report_section.pack(fill=tk.X, pady=(0, 12))

        tk.Label(
            report_section,
            text=(
                "Select two pinned/observed series and generate a\n"
                "quantitative calibration comparison report (8.5×11\")."
            ),
            fg=TEXT_MUTED, bg=PANEL_COLOR, justify=tk.LEFT, font=("Arial", 8)
        ).pack(anchor=tk.W, pady=(0, 8))

        self.make_button(
            report_section, "📊  Create Comparison Report",
            self.create_comparison_report, bg_color=ACCENT_COLOR
        ).pack(fill=tk.X)

        # ── Section: Offset Calculator ────────────────────────────────────────
        offset_section = tk.LabelFrame(
            container, text="Offset Calculator",
            fg=TEXT_COLOR, bg=PANEL_COLOR, bd=1, relief=tk.SOLID,
            padx=10, pady=10, font=("Arial", 9, "bold")
        )
        offset_section.pack(fill=tk.X, pady=(0, 12))

        tk.Label(
            offset_section,
            text=(
                "Select two pinned/observed series to compute the\n"
                "optimal vertical datum offset and signal diagnostics."
            ),
            fg=TEXT_MUTED, bg=PANEL_COLOR, justify=tk.LEFT, font=("Arial", 8)
        ).pack(anchor=tk.W, pady=(0, 8))

        self.make_button(
            offset_section, "📐  Calculate Offset",
            self.calculate_offset_tool, bg_color=ACCENT_PURPLE
        ).pack(fill=tk.X)

        # ── Section: US Wave Refraction Test ──────────────────────────────────
        wave_section = tk.LabelFrame(
            container, text="US Wave Refraction Test",
            fg=TEXT_COLOR, bg=PANEL_COLOR, bd=1, relief=tk.SOLID,
            padx=10, pady=10, font=("Arial", 9, "bold")
        )
        wave_section.pack(fill=tk.X, pady=(0, 12))

        tk.Label(
            wave_section,
            text=(
                "Select a model cross-section discharge and the\n"
                "upstream BC discharge to test for unphysical tidal\n"
                "wave reflection from the rigid Q-boundary."
            ),
            fg=TEXT_MUTED, bg=PANEL_COLOR, justify=tk.LEFT, font=("Arial", 8)
        ).pack(anchor=tk.W, pady=(0, 8))

        self.make_button(
            wave_section, "🌊  Run US Wave Refraction Test",
            self.us_wave_refraction_test, bg_color=ACCENT_ORANGE
        ).pack(fill=tk.X)

        # ── Section: LMR Profile Tool ────────────────────────────────────────
        profile_section = tk.LabelFrame(
            container, text="LMR Profile Tool",
            fg=TEXT_COLOR, bg=PANEL_COLOR, bd=1, relief=tk.SOLID,
            padx=10, pady=10, font=("Arial", 9, "bold")
        )
        profile_section.pack(fill=tk.X, pady=(0, 12))

        tk.Label(
            profile_section,
            text=(
                "Plot the longitudinal surface water profile\n"
                "from Carrollton to Southwest Pass compared to\n"
                "extrapolated observed gage stages."
            ),
            fg=TEXT_MUTED, bg=PANEL_COLOR, justify=tk.LEFT, font=("Arial", 8)
        ).pack(anchor=tk.W, pady=(0, 8))

        self.make_button(
            profile_section, "📈  Open LMR Profile Tool",
            self.open_lmr_profile_tool, bg_color=ACCENT_GREEN
        ).pack(fill=tk.X)

        # ── Section: Corrected Stages (ML) ────────────────────────────────────
        ml_section = tk.LabelFrame(
            container, text="Corrected Stages (ML)",
            fg=TEXT_COLOR, bg=PANEL_COLOR, bd=1, relief=tk.SOLID,
            padx=10, pady=10, font=("Arial", 9, "bold")
        )
        ml_section.pack(fill=tk.X, pady=(0, 12))

        tk.Label(
            ml_section,
            text=(
                "Bring in machine learning corrected water level stage\n"
                "datasets from the local corrected_WL folder as overlays."
            ),
            fg=TEXT_MUTED, bg=PANEL_COLOR, justify=tk.LEFT, font=("Arial", 8)
        ).pack(anchor=tk.W, pady=(0, 8))

        self.make_button(
            ml_section, "🤖  Load Corrected ML Stages",
            self.load_corrected_ml_stages, bg_color=ACCENT_GREEN
        ).pack(fill=tk.X)

    def load_corrected_ml_stages(self):
        """Open a modal dialog to select and load corrected stages (ML) from local directory."""
        script_dir = os.path.dirname(os.path.abspath(__file__))
        corrected_dir = os.path.join(script_dir, "corrected_WL")
        if not os.path.exists(corrected_dir):
            corrected_dir = r"D:\DeepDraftReval\working_model\FlowFM\Calibration\corrected_WL"
            
        if not os.path.exists(corrected_dir):
            messagebox.showerror("Error", f"Corrected stages directory not found:\n{corrected_dir}")
            return

        csv_files = [f for f in os.listdir(corrected_dir) if f.endswith(".csv")]
        if not csv_files:
            messagebox.showerror("Error", f"No CSV files found in directory:\n{corrected_dir}")
            return
            
        csv_files.sort()

        # Modal Setup
        dialog = tk.Toplevel(self.root)
        dialog.title("Select ML Corrected Stage Stations")
        dialog.geometry("450x420")
        dialog.configure(bg=BG_COLOR)
        dialog.grab_set()
        dialog.transient(self.root)

        tk.Label(
            dialog, text="Select ML Corrected Stage Stations to Load:",
            fg=TEXT_COLOR, bg=BG_COLOR, font=("Arial", 10, "bold")
        ).pack(anchor=tk.W, padx=20, pady=(20, 10))

        list_frame = tk.Frame(dialog, bg=BG_COLOR)
        list_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=5)

        lb = tk.Listbox(
            list_frame, bg=PANEL_COLOR, fg=TEXT_COLOR, 
            selectbackground=ACCENT_COLOR, borderwidth=1, relief=tk.SOLID,
            selectmode=tk.MULTIPLE, exportselection=False, font=("Arial", 9)
        )
        lb.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scroll = tk.Scrollbar(list_frame, orient=tk.VERTICAL, command=lb.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        lb.config(yscrollcommand=scroll.set)

        # Map files to names
        station_display_names = {
            "Alliance_hourly_NAVD88.csv": "Alliance",
            "Carrollton_hourly_NAVD88.csv": "Carrollton",
            "Empire_hourly_NAVD88.csv": "Empire",
            "Head_of_Passes_hourly_NAVD88.csv": "Head of Passes",
            "SW_Pass_East_Jetty_hourly_NAVD88.csv": "SW Pass East Jetty",
            "Venice_hourly_NAVD88.csv": "Venice"
        }

        for idx, f in enumerate(csv_files):
            name = station_display_names.get(f, f.replace("_hourly_NAVD88.csv", "").replace("_", " ").title())
            lb.insert(tk.END, name)
            lb.selection_set(idx) # Pre-select all by default

        # Option to apply offset
        offset_var = tk.BooleanVar(value=False)
        chk_offset = tk.Checkbutton(
            dialog, text="Apply vertical offset from Observed Gages tab", variable=offset_var,
            fg=TEXT_COLOR, bg=BG_COLOR, selectcolor=PANEL_COLOR, activebackground=BG_COLOR, activeforeground=TEXT_COLOR,
            font=("Arial", 9)
        )
        chk_offset.pack(anchor=tk.W, padx=20, pady=(10, 5))

        btn_frame = tk.Frame(dialog, bg=BG_COLOR)
        btn_frame.pack(fill=tk.X, side=tk.BOTTOM, pady=20, padx=20)

        def on_load():
            sel_indices = lb.curselection()
            if not sel_indices:
                messagebox.showwarning("Warning", "Please select at least one station to load.", parent=dialog)
                return

            # Get offset if checked
            offset_val = 0.0
            if offset_var.get():
                try:
                    offset_val = float(self.obs_offset_entry.get().strip())
                except ValueError:
                    messagebox.showerror("Error", "Vertical offset in Observed Gages tab must be a numeric value.", parent=dialog)
                    return

            # Get date range
            start_dt, end_dt = None, None
            try:
                start_str = self.obs_start_entry.get().strip()
                end_str = self.obs_end_entry.get().strip()
                start_dt = parse_date_string(start_str)
                end_dt = parse_date_string(end_str)
            except Exception:
                pass

            loaded_count = 0
            for idx in sel_indices:
                filename = csv_files[idx]
                file_path = os.path.join(corrected_dir, filename)
                name = station_display_names.get(filename, filename.replace("_hourly_NAVD88.csv", "").replace("_", " ").title())
                
                try:
                    times = []
                    raw_values = []
                    
                    with open(file_path, "r", encoding="utf-8") as f:
                        reader = csv.reader(f)
                        header = next(reader)
                        
                        # Find indices
                        time_idx = 0
                        val_idx = 1
                        for i, h in enumerate(header):
                            if "date" in h.lower() or "time" in h.lower():
                                time_idx = i
                            elif "level" in h.lower() or "value" in h.lower() or "stage" in h.lower():
                                val_idx = i
                                
                        for row in reader:
                            if len(row) <= max(time_idx, val_idx):
                                continue
                            t_str = row[time_idx]
                            v_str = row[val_idx]
                            
                            try:
                                dt = parse_date_string(t_str)
                                if start_dt and dt < start_dt:
                                    continue
                                if end_dt and dt > end_dt:
                                    continue
                                val = float(v_str)
                                times.append(dt)
                                raw_values.append(val)
                            except Exception:
                                continue
                                
                    if times:
                        # Since raw CSV values are in feet (water_level_ft_NAVD88), physical unit is 'ft'
                        values, units = self.process_raw_observed_data(
                            "stage", times, raw_values, "ft", self.import_units, offset_val
                        )
                        
                        color = self.get_next_overlay_color()
                        legend_name = f"Corrected {name} (ML)"
                        if offset_val != 0.0:
                            legend_name += f" (Shift {offset_val:+.1f})"
                            
                        self.add_overlay({
                            "name": legend_name,
                            "times": times,
                            "raw_values": values,
                            "units": units,
                            "visible": True,
                            "color": color,
                            "line_style": "-",  # solid line for ML corrected data
                            "file_path": file_path,
                            "kind": "observed_gage"
                        })
                        loaded_count += 1
                except Exception as e:
                    messagebox.showerror("Error", f"Failed to load {filename}:\n{e}", parent=dialog)
                    continue

            dialog.destroy()
            if loaded_count > 0:
                messagebox.showinfo("Success", f"Successfully loaded {loaded_count} corrected stage datasets.")
                self.plot_data()

        def on_cancel():
            dialog.destroy()

        self.make_button(btn_frame, "Load Data", on_load, bg_color=ACCENT_GREEN).pack(side=tk.RIGHT)
        self.make_dark_button(btn_frame, "Cancel", on_cancel).pack(side=tk.RIGHT, padx=10)
        dialog.protocol("WM_DELETE_WINDOW", on_cancel)
        self.root.wait_window(dialog)

    # ─────────────────────────────────────────────────────────────────────────
    # OFFSET CALCULATOR TOOL
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _compute_signal_diagnostics(common_idx, sim_vals, obs_vals, units_label):
        """
        Perform FFT-based wave diagnostics on two aligned time series.
        Returns a dict of signal metrics suitable for a stage comparison.
        """
        import scipy.signal as spsig

        n = len(sim_vals)
        # Sampling interval in hours
        if len(common_idx) > 1:
            dt_h = (common_idx[1] - common_idx[0]).total_seconds() / 3600.0
        else:
            dt_h = 1.0
        fs = 1.0 / dt_h          # cycles per hour

        results = {}

        # ── Detrended versions for wave analysis ─────────────────────────────
        sim_dt = sim_vals - np.mean(sim_vals)
        obs_dt = obs_vals - np.mean(obs_vals)

        # ── Overall tidal / stage range ───────────────────────────────────────
        results["Sim Mean"] = float(np.mean(sim_vals))
        results["Obs Mean"] = float(np.mean(obs_vals))
        results["Sim Range (max-min)"] = float(np.ptp(sim_vals))
        results["Obs Range (max-min)"] = float(np.ptp(obs_vals))
        results["Sim Std Dev"] = float(np.std(sim_vals))
        results["Obs Std Dev"] = float(np.std(obs_vals))
        results["Amplitude Ratio (Sim/Obs Std)"] = (
            float(np.std(sim_vals) / np.std(obs_vals))
            if np.std(obs_vals) > 0 else np.nan
        )

        # ── FFT of detrended signals ──────────────────────────────────────────
        freqs = np.fft.rfftfreq(n, d=dt_h)     # cycles per hour
        fft_sim = np.fft.rfft(sim_dt)
        fft_obs = np.fft.rfft(obs_dt)
        psd_sim = np.abs(fft_sim)**2
        psd_obs = np.abs(fft_obs)**2

        # ── Dominant frequency / period for each series ───────────────────────
        # Exclude the DC component (index 0)
        if len(freqs) > 1:
            dom_sim_idx = int(np.argmax(psd_sim[1:]) + 1)
            dom_obs_idx = int(np.argmax(psd_obs[1:]) + 1)
            dom_freq_sim = float(freqs[dom_sim_idx])
            dom_freq_obs = float(freqs[dom_obs_idx])
            dom_period_sim = 1.0 / dom_freq_sim if dom_freq_sim > 0 else np.nan
            dom_period_obs = 1.0 / dom_freq_obs if dom_freq_obs > 0 else np.nan
        else:
            dom_freq_sim = dom_freq_obs = np.nan
            dom_period_sim = dom_period_obs = np.nan

        results["Sim Dominant Period (h)"] = dom_period_sim
        results["Obs Dominant Period (h)"] = dom_period_obs

        # ── Amplitude of dominant mode (half peak-to-trough in dominant freq) ─
        # Use single-sided FFT amplitude: |FFT[k]| * 2 / N
        if len(freqs) > 1:
            amp_sim = float(2.0 * np.abs(fft_sim[dom_sim_idx]) / n)
            amp_obs = float(2.0 * np.abs(fft_obs[dom_obs_idx]) / n)
        else:
            amp_sim = amp_obs = np.nan
        results[f"Sim Dominant Amplitude ({units_label})"] = amp_sim
        results[f"Obs Dominant Amplitude ({units_label})"] = amp_obs
        results["Dominant Amplitude Ratio (Sim/Obs)"] = (
            float(amp_sim / amp_obs) if amp_obs and amp_obs > 0 else np.nan
        )

        # ── Phase lag at dominant obs frequency ───────────────────────────────
        # Compare sim phase at the obs dominant freq index
        if len(freqs) > 1:
            phase_sim_at_obs = float(np.angle(fft_sim[dom_obs_idx], deg=True))
            phase_obs_at_obs = float(np.angle(fft_obs[dom_obs_idx], deg=True))
            phase_lag_deg = float(phase_sim_at_obs - phase_obs_at_obs)
            # Wrap to [-180, 180]
            phase_lag_deg = (phase_lag_deg + 180) % 360 - 180
            phase_lag_h = phase_lag_deg / 360.0 * dom_period_obs if dom_period_obs and not np.isnan(dom_period_obs) else np.nan
        else:
            phase_lag_deg = phase_lag_h = np.nan
        results["Phase Lag at Dom. Obs Freq (deg)"] = phase_lag_deg
        results["Phase Lag at Dom. Obs Freq (h)"]   = phase_lag_h

        # ── Tidal band energy (if dominant period looks tidal: 10-26 h) ───────
        tidal_mask = (freqs > 1.0/26.0) & (freqs < 1.0/10.0)
        if tidal_mask.any():
            tidal_energy_sim = float(np.sum(psd_sim[tidal_mask]))
            tidal_energy_obs = float(np.sum(psd_obs[tidal_mask]))
            total_energy_obs = float(np.sum(psd_obs[1:])) if np.sum(psd_obs[1:]) > 0 else np.nan
            results["Tidal Band Energy Ratio (Sim/Obs)"] = (
                float(tidal_energy_sim / tidal_energy_obs)
                if tidal_energy_obs > 0 else np.nan
            )
            results["Tidal Band % of Obs Signal Energy"] = (
                100.0 * tidal_energy_obs / total_energy_obs
                if total_energy_obs and total_energy_obs > 0 else np.nan
            )
        else:
            results["Tidal Band Energy Ratio (Sim/Obs)"] = np.nan
            results["Tidal Band % of Obs Signal Energy"] = np.nan

        # ── River / subtidal band energy (period > 26 h) ──────────────────────
        river_mask = (freqs > 0) & (freqs < 1.0/26.0)
        if river_mask.any():
            river_energy_obs = float(np.sum(psd_obs[river_mask]))
            river_energy_sim = float(np.sum(psd_sim[river_mask]))
            results["River Band Energy Ratio (Sim/Obs)"] = (
                float(river_energy_sim / river_energy_obs)
                if river_energy_obs > 0 else np.nan
            )
        else:
            results["River Band Energy Ratio (Sim/Obs)"] = np.nan

        # ── Cross-correlation peak (time lag at max correlation) ──────────────
        try:
            corr = np.correlate(sim_dt / (np.std(sim_dt) + 1e-12),
                                obs_dt / (np.std(obs_dt) + 1e-12), mode="full") / n
            lags = np.arange(-(n - 1), n) * dt_h
            peak_lag_h = float(lags[int(np.argmax(corr))])
            peak_corr  = float(np.max(corr))
            results["Cross-Correlation Peak Lag (h)"] = peak_lag_h
            results["Cross-Correlation Max Value"]     = peak_corr
        except Exception:
            results["Cross-Correlation Peak Lag (h)"] = np.nan
            results["Cross-Correlation Max Value"]     = np.nan

        return results

    def _calculate_optimal_offsets(self, sim_vals, obs_vals):
        """
        Search for the optimal temporal offset (lag in hours) and vertical offset
        that minimize the RMSE between sim and shifted obs.
        """
        n = len(sim_vals)
        max_lag = min(72, n // 3)
        if max_lag < 1:
            return 0.0, float(np.mean(sim_vals) - np.mean(obs_vals))

        best_lag = 0
        best_std = np.inf
        
        # Calculate the true vertical offset on the unshifted overlapping timeframe
        true_vertical = float(np.mean(sim_vals) - np.mean(obs_vals))

        for lag in range(-max_lag, max_lag + 1):
            if lag > 0:
                sim_slice = sim_vals[lag:]
                obs_slice = obs_vals[:-lag]
            elif lag < 0:
                sim_slice = sim_vals[:lag]
                obs_slice = obs_vals[-lag:]
            else:
                sim_slice = sim_vals
                obs_slice = obs_vals

            if len(sim_slice) < 4:
                continue

            diff = sim_slice - obs_slice
            std_diff = np.std(diff)
            if std_diff < best_std:
                best_std = std_diff
                best_lag = lag

        return float(best_lag), true_vertical

    @staticmethod
    def _get_unit_conversion_factor(from_unit, to_unit):
        """Return the factor to multiply by to convert from from_unit to to_unit."""
        if not from_unit or not to_unit:
            return 1.0
        from_norm = normalize_unit_string(from_unit)
        to_norm = normalize_unit_string(to_unit)

        def normalize_more(u):
            u_comp = u.replace(" ", "").lower()
            if u_comp in ["m", "meter", "meters"]:
                return "m"
            if u_comp in ["ft", "feet", "foot"]:
                return "ft"
            if u_comp in ["m3/s", "m3s-1", "m^3/s", "m^3s-1", "m^3s^-1", "m3sec-1", "m3sec^-1", "cms", "m3s"]:
                return "m3/s"
            if u_comp in ["ft3/s", "ft3s-1", "ft^3/s", "cfs", "ft3s"]:
                return "ft3/s"
            return u_comp

        f_norm = normalize_more(from_norm)
        t_norm = normalize_more(to_norm)

        if f_norm == t_norm:
            return 1.0

        if f_norm == "m" and t_norm == "ft":
            return 3.28084
        if f_norm == "ft" and t_norm == "m":
            return 1.0 / 3.28084

        if f_norm == "m3/s" and t_norm == "ft3/s":
            return 35.3146667
        if f_norm == "ft3/s" and t_norm == "m3/s":
            return 1.0 / 35.3146667

        return 1.0

    @staticmethod
    def _parse_bc_file_for_editing(file_path):
        """
        Parses a Delft3D FM .bc file into structures that allow easy editing and rewriting.
        Keeps headers, comments, spacing, etc.
        """
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
        except Exception as e:
            raise RuntimeError(f"Could not read file: {e}")

        blocks = []
        current_block = None

        for line in lines:
            line_stripped = line.strip()
            if line_stripped.lower() == "[forcing]":
                if current_block is not None:
                    blocks.append(current_block)
                current_block = {
                    "type": "forcing",
                    "name": "",
                    "quantities": [],
                    "units": [],
                    "header_lines": [line],
                    "data": []
                }
            elif current_block is not None:
                if not line_stripped or line_stripped.startswith("#") or line_stripped.startswith(";"):
                    if not current_block["data"]:
                        current_block["header_lines"].append(line)
                    else:
                        if "tail_lines" not in current_block:
                            current_block["tail_lines"] = []
                        current_block["tail_lines"].append(line)
                elif "=" in line_stripped:
                    current_block["header_lines"].append(line)
                    parts = line_stripped.split("=", 1)
                    k = parts[0].strip().lower()
                    v = parts[1].strip()
                    if k == "name":
                        current_block["name"] = v
                    elif k == "quantity":
                        current_block["quantities"].append(v.lower())
                    elif k == "unit":
                        current_block["units"].append(v)
                else:
                    parts = line_stripped.split()
                    if len(parts) >= 2:
                        try:
                            t_val = float(parts[0])
                            v_val = float(parts[1])
                            current_block["data"].append([t_val, v_val])
                        except ValueError:
                            if not current_block["data"]:
                                current_block["header_lines"].append(line)
                            else:
                                if "tail_lines" not in current_block:
                                    current_block["tail_lines"] = []
                                current_block["tail_lines"].append(line)
                    else:
                        if not current_block["data"]:
                            current_block["header_lines"].append(line)
                        else:
                            if "tail_lines" not in current_block:
                                current_block["tail_lines"] = []
                            current_block["tail_lines"].append(line)
            else:
                if not blocks or blocks[-1]["type"] != "raw":
                    blocks.append({
                        "type": "raw",
                        "lines": []
                    })
                blocks[-1]["lines"].append(line)

        if current_block is not None:
            blocks.append(current_block)

        return blocks

    @staticmethod
    def _write_bc_file(file_path, blocks):
        """Writes the parsed and modified blocks back to a .bc file."""
        with open(file_path, "w", encoding="utf-8") as f:
            for b in blocks:
                if b["type"] == "raw":
                    f.writelines(b["lines"])
                elif b["type"] == "forcing":
                    f.writelines(b["header_lines"])
                    for t_val, v_val in b["data"]:
                        t_str = f"{int(t_val)}" if t_val.is_integer() else f"{t_val:.6f}".rstrip('0').rstrip('.')
                        v_str = f"{v_val:.6f}".rstrip('0').rstrip('.')
                        if v_str.endswith('.'):
                            v_str += '0'
                        f.write(f" {t_str}  {v_str}\n")
                    if "tail_lines" in b:
                        f.writelines(b["tail_lines"])

    def _apply_offsets_to_bc(self, res_win, opt_vertical, opt_lag, units_label):
        """
        Interactive tool to apply calculated offsets to a selected Delft3D FM BC file.
        """
        file_path = filedialog.askopenfilename(
            title="Select Delft3D FM Boundary Condition File (*.bc)",
            filetypes=[("Boundary condition files", "*.bc"), ("All files", "*")],
            initialdir=os.path.dirname(self.current_file_path) if self.current_file_path else os.getcwd()
        )
        if not file_path:
            return

        try:
            blocks = self._parse_bc_file_for_editing(file_path)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to parse boundary condition file:\n{e}", parent=res_win)
            return

        target_blocks = []
        for b in blocks:
            if b["type"] == "forcing" and any(q in ["dischargebnd", "waterlevelbnd"] for q in b["quantities"]):
                target_blocks.append(b)

        if not target_blocks:
            messagebox.showerror("Error", "No compatible boundary condition time series (dischargebnd or waterlevelbnd) found in this file.", parent=res_win)
            return

        selected_blocks = []
        if len(target_blocks) == 1:
            selected_blocks = target_blocks
        else:
            # Show interactive selection dialog
            sel_win = tk.Toplevel(res_win)
            sel_win.title("Select Time Series to Adjust")
            sel_win.geometry("500x420")
            sel_win.configure(bg=BG_COLOR)
            sel_win.grab_set()
            sel_win.transient(res_win)

            tk.Label(sel_win, text="Select Time Series to Apply Offsets", fg=ACCENT_COLOR, bg=BG_COLOR, font=("Arial", 11, "bold")).pack(anchor=tk.W, padx=20, pady=(20, 10))
            tk.Label(sel_win, text="This file contains multiple forcing boundary conditions.\nChoose which time series to apply the offsets to:", fg=TEXT_MUTED, bg=BG_COLOR, justify=tk.LEFT).pack(anchor=tk.W, padx=20, pady=(0, 10))

            apply_all_var = tk.BooleanVar(value=True)

            list_frame = tk.LabelFrame(sel_win, text="Available Forcing Series", fg=TEXT_COLOR, bg=BG_COLOR, font=("Arial", 9, "bold"), padx=10, pady=10, bd=1, relief=tk.SOLID)
            list_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

            lb = tk.Listbox(list_frame, bg=PANEL_COLOR, fg=TEXT_COLOR, selectbackground=ACCENT_COLOR, borderwidth=0, selectmode=tk.MULTIPLE, exportselection=False)
            lb.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

            scroll = tk.Scrollbar(list_frame, orient=tk.VERTICAL, command=lb.yview)
            scroll.pack(side=tk.RIGHT, fill=tk.Y)
            lb.config(yscrollcommand=scroll.set)

            for idx, b in enumerate(target_blocks):
                q_type = "Flow" if "dischargebnd" in b["quantities"] else "Water Level"
                lb.insert(tk.END, f"{b['name']} ({q_type})")
                lb.selection_set(idx)

            def toggle_apply_all():
                if apply_all_var.get():
                    lb.config(state=tk.DISABLED)
                else:
                    lb.config(state=tk.NORMAL)

            chk = tk.Checkbutton(sel_win, text="Apply to all time series (default)", variable=apply_all_var, command=toggle_apply_all,
                                 bg=BG_COLOR, fg=TEXT_COLOR, selectcolor=PANEL_COLOR, activebackground=BG_COLOR, activeforeground=TEXT_COLOR, font=("Arial", 9, "bold"))
            chk.pack(anchor=tk.W, padx=20, pady=5)

            lb.config(state=tk.DISABLED)

            choice = {"confirmed": False}

            def on_ok():
                choice["confirmed"] = True
                if apply_all_var.get():
                    selected_blocks.extend(target_blocks)
                else:
                    sel_indices = lb.curselection()
                    if not sel_indices:
                        messagebox.showwarning("Warning", "Please select at least one time series or check 'Apply to all'.", parent=sel_win)
                        return
                    for idx in sel_indices:
                        selected_blocks.append(target_blocks[idx])
                sel_win.destroy()

            def on_cancel():
                sel_win.destroy()

            btn_frame = tk.Frame(sel_win, bg=BG_COLOR)
            btn_frame.pack(fill=tk.X, side=tk.BOTTOM, pady=20, padx=20)
            self.make_button(btn_frame, "Continue", on_ok, bg_color=ACCENT_GREEN).pack(side=tk.RIGHT)
            self.make_dark_button(btn_frame, "Cancel", on_cancel).pack(side=tk.RIGHT, padx=10)

            sel_win.protocol("WM_DELETE_WINDOW", on_cancel)
            res_win.wait_window(sel_win)

            if not choice["confirmed"]:
                return

        plot_data = []

        for block in selected_blocks:
            t_unit_str = block["units"][0]
            v_unit_str = block["units"][1]
            time_unit_type, ref_date = parse_bc_time_unit(t_unit_str)

            vert_factor = self._get_unit_conversion_factor(units_label, v_unit_str)
            val_shift = -opt_vertical * vert_factor

            if time_unit_type == "seconds":
                t_factor = 3600.0
            elif time_unit_type == "minutes":
                t_factor = 60.0
            elif time_unit_type == "hours":
                t_factor = 1.0
            elif time_unit_type == "days":
                t_factor = 1.0 / 24.0
            else:
                t_factor = 3600.0
            time_shift = -opt_lag * t_factor

            orig_datetimes = []
            orig_vals = []
            new_datetimes = []
            new_vals = []
            new_block_data = []

            for t_val, v_val in block["data"]:
                orig_vals.append(v_val)
                if time_unit_type == "seconds":
                    orig_dt = ref_date + datetime.timedelta(seconds=t_val)
                elif time_unit_type == "minutes":
                    orig_dt = ref_date + datetime.timedelta(minutes=t_val)
                elif time_unit_type == "hours":
                    orig_dt = ref_date + datetime.timedelta(hours=t_val)
                elif time_unit_type == "days":
                    orig_dt = ref_date + datetime.timedelta(days=t_val)
                else:
                    orig_dt = ref_date + datetime.timedelta(seconds=t_val)
                orig_datetimes.append(orig_dt)

                t_new = t_val + time_shift
                v_new = v_val + val_shift
                new_block_data.append([t_new, v_new])

                new_vals.append(v_new)
                if time_unit_type == "seconds":
                    new_dt = ref_date + datetime.timedelta(seconds=t_new)
                elif time_unit_type == "minutes":
                    new_dt = ref_date + datetime.timedelta(minutes=t_new)
                elif time_unit_type == "hours":
                    new_dt = ref_date + datetime.timedelta(hours=t_new)
                elif time_unit_type == "days":
                    new_dt = ref_date + datetime.timedelta(days=t_new)
                else:
                    new_dt = ref_date + datetime.timedelta(seconds=t_new)
                new_datetimes.append(new_dt)

            plot_data.append({
                "block": block,
                "name": block["name"],
                "v_unit": v_unit_str,
                "orig_times": orig_datetimes,
                "orig_vals": orig_vals,
                "new_times": new_datetimes,
                "new_vals": new_vals,
                "new_block_data": new_block_data
            })

        verify_win = tk.Toplevel(res_win)
        verify_win.title("Verify Boundary Condition Adjustment")
        verify_win.geometry("800x680")
        verify_win.configure(bg=BG_COLOR)
        verify_win.grab_set()
        verify_win.transient(res_win)

        hdr_frame = tk.Frame(verify_win, bg=PANEL_COLOR, bd=1, relief=tk.SOLID, padx=15, pady=10)
        hdr_frame.pack(fill=tk.X, padx=15, pady=(15, 10))
        tk.Label(hdr_frame, text="Verify Shifted Boundary Conditions", fg=ACCENT_COLOR, bg=PANEL_COLOR, font=("Arial", 11, "bold")).pack(anchor=tk.W)
        shift_desc = f"Applying Correction: Temporal Shift = {-opt_lag:+.1f} hours | Vertical Shift = {-opt_vertical:+.4f} {units_label} (converted per block)"
        tk.Label(hdr_frame, text=shift_desc, fg=TEXT_COLOR, bg=PANEL_COLOR, font=("Arial", 9)).pack(anchor=tk.W, pady=(4, 0))

        plot_p = tk.Frame(verify_win, bg=PANEL_COLOR, bd=1, relief=tk.SOLID)
        plot_p.pack(fill=tk.BOTH, expand=True, padx=15, pady=5)

        from matplotlib.figure import Figure
        fig = Figure(figsize=(8, 5))
        ax = fig.add_subplot(111)
        canvas = FigureCanvasTkAgg(fig, master=plot_p)
        canvas_widget = canvas.get_tk_widget()
        canvas_widget.pack(fill=tk.BOTH, expand=True)

        ax.set_facecolor(PANEL_COLOR)
        ax.tick_params(colors=TEXT_COLOR, labelsize=9)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d\n%H:%M"))
        for spine in ax.spines.values():
            spine.set_edgecolor(PANEL_BORDER)
        ax.grid(True, color="#475569", linewidth=0.5, linestyle="--", alpha=0.5)
        fig.patch.set_facecolor(BG_COLOR)

        colors = ["#38bdf8", "#34d399", "#f43f5e", "#fb923c", "#c084fc", "#eab308"]
        for idx, pd_item in enumerate(plot_data):
            color = colors[idx % len(colors)]
            ax.plot(pd_item["orig_times"], pd_item["orig_vals"], color=color, linestyle="--", alpha=0.6, label=f"Prev: {pd_item['name']} ({pd_item['v_unit']})")
            ax.plot(pd_item["new_times"], pd_item["new_vals"], color=color, linestyle="-", linewidth=1.5, label=f"Mod: {pd_item['name']} ({pd_item['v_unit']})")

        ax.legend(facecolor=PANEL_COLOR, edgecolor=PANEL_BORDER, labelcolor=TEXT_COLOR, fontsize=8, loc="upper right")
        ax.set_title("Boundary Condition Adjustment (Previous vs Modified)", color=TEXT_COLOR, fontsize=10, fontweight="bold")
        fig.tight_layout()
        canvas.draw()

        tk.Label(verify_win, text="Does this look correct? Click 'Save' to save the modified file, or 'Cancel' to abort.", fg=TEXT_COLOR, bg=BG_COLOR, font=("Arial", 9, "bold")).pack(pady=10)

        decision = {"confirmed": False}

        def on_save():
            decision["confirmed"] = True
            verify_win.destroy()

        def on_cancel():
            verify_win.destroy()

        btn_frame = tk.Frame(verify_win, bg=BG_COLOR)
        btn_frame.pack(fill=tk.X, side=tk.BOTTOM, pady=15, padx=20)
        self.make_button(btn_frame, "Save Modified File", on_save, bg_color=ACCENT_GREEN).pack(side=tk.RIGHT)
        self.make_dark_button(btn_frame, "Cancel", on_cancel).pack(side=tk.RIGHT, padx=10)

        verify_win.protocol("WM_DELETE_WINDOW", on_cancel)
        res_win.wait_window(verify_win)

        if not decision["confirmed"]:
            return

        for pd_item in plot_data:
            block = pd_item["block"]
            block["data"] = pd_item["new_block_data"]

        modified_file_path = os.path.splitext(file_path)[0] + "_modified.bc"

        try:
            self._write_bc_file(modified_file_path, blocks)
            messagebox.showinfo("Success", f"Successfully saved modified boundary condition file to:\n{os.path.basename(modified_file_path)}", parent=res_win)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save modified boundary condition file:\n{e}", parent=res_win)

    def calculate_offset_tool(self):
        """
        Interactive tool: select two series, compute the optimal vertical offset
        (datum shift) and temporal offset, then display a results window
        with options to apply the offsets.
        """
        all_series = self._get_all_named_series()
        if len(all_series) < 2:
            messagebox.showwarning(
                "Not Enough Series",
                "You need at least two pinned or observed series loaded.\n\n"
                "Use 'Pin Current Plot' or import observed gage data first."
            )
            return

        sel = self._select_two_series_dialog(all_series)
        if not sel:
            return

        sim_s = all_series[sel["sim"]]
        obs_s = all_series[sel["obs"]]

        # ── Align onto common 1-hour grid ────────────────────────────────────
        common_idx, sim_vals, obs_vals = self._align_series(
            sim_s["times"], sim_s["values"],
            obs_s["times"], obs_s["values"]
        )
        if common_idx is None or len(sim_vals) < 4:
            messagebox.showerror("Error", "No (or insufficient) overlapping time period between the two series.")
            return

        # ── Optimal vertical and temporal offsets calculation ──────────────────
        optimal_lag, optimal_offset = self._calculate_optimal_offsets(sim_vals, obs_vals)

        # Verify: RMSE with vs without offsets
        rmse_raw = float(np.sqrt(np.mean((sim_vals - obs_vals)**2)))

        # RMSE after applying both vertical and temporal shifts
        if optimal_lag > 0:
            sim_slice = sim_vals[int(optimal_lag):]
            obs_slice = obs_vals[:-int(optimal_lag)]
        elif optimal_lag < 0:
            sim_slice = sim_vals[:int(optimal_lag)]
            obs_slice = obs_vals[-int(optimal_lag):]
        else:
            sim_slice = sim_vals
            obs_slice = obs_vals
        rmse_shifted = float(np.sqrt(np.mean((sim_slice - (obs_slice + optimal_offset))**2)))

        units_label = sim_s.get("units", "")

        # ── Signal diagnostics ────────────────────────────────────────────────
        sig_diag = self._compute_signal_diagnostics(
            common_idx.to_pydatetime(), sim_vals, obs_vals, units_label
        )

        # ── Determine if this looks like a stage (tidal / river) signal ───────
        dom_period = sig_diag.get("Obs Dominant Period (h)", np.nan)
        is_stage_like = (
            not np.isnan(dom_period)
            and dom_period < 72.0
            and np.ptp(obs_vals) < 30.0
        )

        # ── Build results window ──────────────────────────────────────────────
        res_win = tk.Toplevel(self.root)
        res_win.title("Offset Calculator Results")
        res_win.geometry("660x700")
        res_win.configure(bg=BG_COLOR)
        res_win.transient(self.root)

        # Header
        hdr = tk.Frame(res_win, bg=PANEL_COLOR, padx=14, pady=10)
        hdr.pack(fill=tk.X)
        tk.Label(hdr, text="Optimal Calibration Offsets", fg=ACCENT_COLOR,
                 bg=PANEL_COLOR, font=("Arial", 12, "bold")).pack(anchor=tk.W)
        tk.Label(hdr, text=f"Sim: {sim_s['name']}", fg=TEXT_MUTED, bg=PANEL_COLOR, font=("Arial", 8)).pack(anchor=tk.W)
        tk.Label(hdr, text=f"Obs: {obs_s['name']}", fg=TEXT_MUTED, bg=PANEL_COLOR, font=("Arial", 8)).pack(anchor=tk.W)
        period_str = f"{common_idx[0].strftime('%Y-%m-%d')} – {common_idx[-1].strftime('%Y-%m-%d')}"
        tk.Label(hdr, text=f"Period: {period_str}  |  N = {len(sim_vals):,} hourly points",
                 fg=TEXT_MUTED, bg=PANEL_COLOR, font=("Arial", 8)).pack(anchor=tk.W)

        # ── Offset summary box ───────────────────────────────────────────────
        sum_frame = tk.LabelFrame(res_win, text="Optimal Calibration Offsets",
                                  fg=ACCENT_COLOR, bg=PANEL_COLOR, bd=1, relief=tk.SOLID,
                                  padx=14, pady=10, font=("Arial", 9, "bold"))
        sum_frame.pack(fill=tk.X, padx=12, pady=(10, 6))

        # Vertical offset details
        sign_str = f"{optimal_offset:+.4f}"
        interp = "below" if optimal_offset > 0 else "above"
        tk.Label(
            sum_frame,
            text=f"Optimal Vertical Offset (Datum Shift): {sign_str} {units_label}",
            fg=TEXT_COLOR, bg=PANEL_COLOR, font=("Arial", 10, "bold")
        ).pack(anchor=tk.W)
        tk.Label(
            sum_frame,
            text=f"(Observed mean is {abs(optimal_offset):.4f} {units_label} {interp} the simulated mean.)",
            fg=TEXT_MUTED, bg=PANEL_COLOR, font=("Arial", 8, "italic")
        ).pack(anchor=tk.W, pady=(2, 4))

        # Temporal offset details
        lag_sign_str = f"{optimal_lag:+.1f}"
        if optimal_lag > 0:
            lag_desc = f"Simulation is delayed (lagged) by {optimal_lag:.1f} hours relative to observation."
        elif optimal_lag < 0:
            lag_desc = f"Simulation leads observation by {abs(optimal_lag):.1f} hours."
        else:
            lag_desc = "No significant time lag detected between simulation and observation."

        tk.Label(
            sum_frame,
            text=f"Optimal Temporal Offset (Time Lag): {lag_sign_str} hours",
            fg=TEXT_COLOR, bg=PANEL_COLOR, font=("Arial", 10, "bold")
        ).pack(anchor=tk.W)
        tk.Label(
            sum_frame,
            text=f"({lag_desc})",
            fg=TEXT_MUTED, bg=PANEL_COLOR, font=("Arial", 8, "italic")
        ).pack(anchor=tk.W, pady=(2, 6))

        rmse_row = tk.Frame(sum_frame, bg=PANEL_COLOR)
        rmse_row.pack(fill=tk.X)
        tk.Label(rmse_row, text=f"RMSE before offsets:  {rmse_raw:.4f} {units_label}",
                 fg=TEXT_MUTED, bg=PANEL_COLOR, font=("Arial", 8)).pack(side=tk.LEFT, padx=(0, 20))
        tk.Label(rmse_row, text=f"RMSE after offsets:  {rmse_shifted:.4f} {units_label}",
                 fg=ACCENT_GREEN, bg=PANEL_COLOR, font=("Arial", 8, "bold")).pack(side=tk.LEFT)

        buttons_frame = tk.Frame(sum_frame, bg=PANEL_COLOR)
        buttons_frame.pack(fill=tk.X, pady=(8, 0))

        # Apply-offset button for observed import field
        def on_apply_offset():
            """Add the optimal offset to the obs_offset_entry in Tab 2 and re-import."""
            try:
                current_val = float(self.obs_offset_entry.get().strip())
            except ValueError:
                current_val = 0.0
            new_val = current_val + optimal_offset
            self.obs_offset_entry.delete(0, tk.END)
            self.obs_offset_entry.insert(0, f"{new_val:.4f}")
            messagebox.showinfo(
                "Offset Applied",
                f"Vertical offset entry updated to {new_val:+.4f} {units_label}.\n"
                "Re-import the observed series to apply the shift.",
                parent=res_win
            )

        self.make_button(buttons_frame, "↑↓ Apply Vertical Offset to Observed Import Field",
                         on_apply_offset, bg_color=ACCENT_PURPLE).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        def on_apply_bc():
            self._apply_offsets_to_bc(res_win, optimal_offset, optimal_lag, units_label)

        self.make_button(buttons_frame, "📁 Apply Offsets to BC",
                         on_apply_bc, bg_color=ACCENT_GREEN).pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))

        # ── Scrollable diagnostics table ─────────────────────────────────────
        diag_frame = tk.LabelFrame(
            res_win,
            text="Signal Diagnostics" + (" — Stage / Tidal Signal" if is_stage_like else ""),
            fg=ACCENT_COLOR if is_stage_like else TEXT_COLOR,
            bg=PANEL_COLOR, bd=1, relief=tk.SOLID,
            padx=0, pady=0, font=("Arial", 9, "bold")
        )
        diag_frame.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 6))

        # Treeview table
        style = ttk.Style()
        style.configure("Offset.Treeview",
                         background=BG_COLOR, foreground=TEXT_COLOR,
                         fieldbackground=BG_COLOR, rowheight=20)
        style.configure("Offset.Treeview.Heading",
                         background=PANEL_BORDER, foreground=TEXT_COLOR)
        style.map("Offset.Treeview",
                  background=[("selected", ACCENT_COLOR)],
                  foreground=[("selected", TEXT_COLOR)])

        tree = ttk.Treeview(diag_frame, style="Offset.Treeview",
                             columns=("metric", "sim", "obs"), show="headings")
        tree.heading("metric", text="Metric")
        tree.heading("sim",    text="Simulated")
        tree.heading("obs",    text="Observed")
        tree.column("metric", width=290, anchor=tk.W)
        tree.column("sim",    width=140, anchor=tk.E)
        tree.column("obs",    width=140, anchor=tk.E)

        vsb = tk.Scrollbar(diag_frame, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=vsb.set)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)

        # ── Descriptions for tooltips / alternating colour ────────────────────
        desc_map = {
            "Sim Mean": "Mean value of the simulated series",
            "Obs Mean": "Mean value of the observed series",
            "Sim Range (max-min)": "Full amplitude range of the simulated series",
            "Obs Range (max-min)": "Full amplitude range of the observed series",
            "Sim Std Dev": "Standard deviation of the simulated series",
            "Obs Std Dev": "Standard deviation of the observed series",
            "Amplitude Ratio (Sim/Obs Std)": "Ratio of std devs; 1.0 = equal variability",
            "Sim Dominant Period (h)": "Period of the highest-energy frequency component (hours)",
            "Obs Dominant Period (h)": "Period of the highest-energy frequency component (hours)",
        }

        # Separate metrics that have both sim/obs columns vs single values
        SIM_KEYS = {"Sim Mean", "Sim Range (max-min)", "Sim Std Dev",
                    "Sim Dominant Period (h)"}
        OBS_KEYS = {"Obs Mean", "Obs Range (max-min)", "Obs Std Dev",
                    "Obs Dominant Period (h)"}
        paired_map = {
            "Mean": ("Sim Mean", "Obs Mean"),
            "Range (max-min)": ("Sim Range (max-min)", "Obs Range (max-min)"),
            "Std Dev": ("Sim Std Dev", "Obs Std Dev"),
            "Dominant Period (h)": ("Sim Dominant Period (h)", "Obs Dominant Period (h)"),
        }

        def _fmt(v):
            if isinstance(v, float):
                return "—" if np.isnan(v) else f"{v:.4f}"
            return str(v)

        inserted_sim_keys = set()
        inserted_obs_keys = set()

        row_idx = 0
        # Insert paired metrics first
        for label, (sk, ok) in paired_map.items():
            sv = sig_diag.get(sk, np.nan)
            ov = sig_diag.get(ok, np.nan)
            tag = "even" if row_idx % 2 == 0 else "odd"
            tree.insert("", tk.END, values=(label, _fmt(sv), _fmt(ov)), tags=(tag,))
            inserted_sim_keys.add(sk)
            inserted_obs_keys.add(ok)
            row_idx += 1

        # Insert remaining metrics (single-column ones) with N/A for the other column
        for k, v in sig_diag.items():
            if k in inserted_sim_keys or k in inserted_obs_keys:
                continue
            # Detect if it's a sim-only or obs-only key
            if k.startswith("Sim "):
                row = (k, _fmt(v), "—")
            elif k.startswith("Obs "):
                row = (k, "—", _fmt(v))
            else:
                row = (k, _fmt(v), "")
            tag = "even" if row_idx % 2 == 0 else "odd"
            tree.insert("", tk.END, values=row, tags=(tag,))
            row_idx += 1

        tree.tag_configure("even", background=PANEL_COLOR)
        tree.tag_configure("odd",  background=BG_COLOR)

        # ── Bottom buttons ────────────────────────────────────────────────────
        btn_row = tk.Frame(res_win, bg=BG_COLOR)
        btn_row.pack(fill=tk.X, padx=12, pady=(0, 10))
        self.make_dark_button(btn_row, "Close", res_win.destroy).pack(side=tk.RIGHT)

    # ─────────────────────────────────────────────────────────────────────────
    # US WAVE REFRACTION TEST
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _compute_wave_refraction_diagnostics(common_idx, model_vals, bc_vals):
        """
        Compute spectral diagnostics to detect unphysical tidal wave reflection
        from a rigid upstream Q-boundary in a Delft3D FM model.

        Parameters
        ----------
        common_idx : pd.DatetimeIndex   – aligned hourly timestamps
        model_vals : np.ndarray          – model cross-section discharge (aligned)
        bc_vals    : np.ndarray          – boundary-condition discharge (aligned)

        Returns
        -------
        dict with all diagnostic metrics and a final assessment string.
        """
        import scipy.signal as spsig

        n = len(model_vals)
        results = {}

        # ── Sampling ──────────────────────────────────────────────────────────
        if n < 2:
            return {"error": "Insufficient data points for analysis."}
        dt_h = (common_idx[1] - common_idx[0]).total_seconds() / 3600.0
        fs = 1.0 / dt_h          # cycles per hour

        # ── Cold-start spin-up trim ───────────────────────────────────────────
        # A Delft3D FM model starting from cold often has discharge = 0 at t=0
        # before the flow wave propagates to the cross-section.  That single
        # near-zero sample creates a large spike (~−mean_Q) in the detrended
        # residual whose Fourier transform spreads energy evenly across ALL
        # frequencies, including the tidal band.  Because the BC has no matching
        # spike, the contamination ratio blows up and produces a spurious FAIL
        # verdict even when the model is faithfully tracking the boundary.
        # Fix: strip any leading samples where |model| < 5 % of its own mean.
        _mean_q_full = float(np.mean(np.abs(model_vals)))
        if _mean_q_full > 0:
            _spinup = np.abs(model_vals) < 0.05 * _mean_q_full
            _first_valid = int(np.argmax(~_spinup)) if _spinup.any() and not _spinup.all() else 0
            if _first_valid > 0:
                common_idx = common_idx[_first_valid:]
                model_vals = model_vals[_first_valid:]
                bc_vals    = bc_vals[_first_valid:]
                n = len(model_vals)
                if n < 2:
                    return {"error": "Insufficient data points after cold-start trim."}
                results["Cold-Start Samples Trimmed"] = _first_valid
        # ─────────────────────────────────────────────────────────────────────

        # ── Basic statistics ──────────────────────────────────────────────────
        results["Model Mean Discharge"]  = float(np.mean(model_vals))
        results["BC Mean Discharge"]     = float(np.mean(bc_vals))
        results["Model Std Dev"]         = float(np.std(model_vals))
        results["BC Std Dev"]            = float(np.std(bc_vals))
        results["Model Range (max-min)"] = float(np.ptp(model_vals))
        results["BC Range (max-min)"]    = float(np.ptp(bc_vals))

        # ── Detrend: 48-hour rolling mean subtracted ──────────────────────────
        window = min(48, n // 3) if n > 6 else 1
        if window < 3:
            window = 3
        model_smooth = pd.Series(model_vals).rolling(window, center=True, min_periods=1).mean().values
        bc_smooth    = pd.Series(bc_vals).rolling(window, center=True, min_periods=1).mean().values
        model_resid  = model_vals - model_smooth
        bc_resid     = bc_vals    - bc_smooth

        results["Model Residual Std (detrended)"] = float(np.std(model_resid))
        results["BC Residual Std (detrended)"]    = float(np.std(bc_resid))

        # ── FFT of detrended signals ──────────────────────────────────────────
        freqs    = np.fft.rfftfreq(n, d=dt_h)          # cycles per hour
        fft_mod  = np.fft.rfft(model_resid)
        fft_bc   = np.fft.rfft(bc_resid)
        psd_mod  = np.abs(fft_mod) ** 2
        psd_bc   = np.abs(fft_bc)  ** 2

        # ── Band definitions (in cycles/hour) ─────────────────────────────────
        # Semi-diurnal tide: period 10–14 h  → freq 1/14 to 1/10
        # Diurnal tide:      period 20–28 h  → freq 1/28 to 1/20
        # Combined tidal:    period 10–28 h  → freq 1/28 to 1/10
        # High-freq noise:   period < 6 h    → freq > 1/6
        tidal_mask = (freqs > 1.0 / 28.0) & (freqs < 1.0 / 10.0)
        semi_mask  = (freqs > 1.0 / 14.0) & (freqs < 1.0 / 10.0)
        hf_mask    = freqs > 1.0 / 6.0
        total_mask = freqs > 0                         # everything above DC

        total_energy_mod = float(np.sum(psd_mod[total_mask])) if total_mask.any() else 1e-12
        total_energy_bc  = float(np.sum(psd_bc[total_mask]))  if total_mask.any() else 1e-12

        # ── Tidal-band energy ─────────────────────────────────────────────────
        tidal_energy_mod = float(np.sum(psd_mod[tidal_mask])) if tidal_mask.any() else 0.0
        tidal_energy_bc  = float(np.sum(psd_bc[tidal_mask]))  if tidal_mask.any() else 0.0

        tidal_pct_mod = 100.0 * tidal_energy_mod / total_energy_mod if total_energy_mod > 0 else 0.0
        tidal_pct_bc  = 100.0 * tidal_energy_bc  / total_energy_bc  if total_energy_bc  > 0 else 0.0

        results["Model Tidal-Band Energy (%)"]   = tidal_pct_mod
        results["BC Tidal-Band Energy (%)"]       = tidal_pct_bc

        tidal_contamination_ratio = (
            tidal_energy_mod / tidal_energy_bc if tidal_energy_bc > 1e-6 else np.inf
        )
        results["Tidal Contamination Ratio (Model/BC)"] = float(tidal_contamination_ratio)

        # ── Semi-diurnal energy (standing-wave hallmark) ──────────────────────
        semi_energy_mod = float(np.sum(psd_mod[semi_mask])) if semi_mask.any() else 0.0
        semi_pct_mod    = 100.0 * semi_energy_mod / total_energy_mod if total_energy_mod > 0 else 0.0
        results["Model Semi-Diurnal Energy (%)"] = semi_pct_mod

        # ── High-frequency noise (sawtooth reflection artefact) ───────────────
        hf_energy_mod = float(np.sum(psd_mod[hf_mask])) if hf_mask.any() else 0.0
        hf_pct_mod    = 100.0 * hf_energy_mod / total_energy_mod if total_energy_mod > 0 else 0.0
        hf_energy_bc  = float(np.sum(psd_bc[hf_mask]))  if hf_mask.any() else 0.0
        hf_pct_bc     = 100.0 * hf_energy_bc  / total_energy_bc  if total_energy_bc  > 0 else 0.0
        results["Model HF Noise Energy (%)"]  = hf_pct_mod
        results["BC HF Noise Energy (%)"]      = hf_pct_bc

        # ── Dominant tidal period in the model residual ───────────────────────
        if tidal_mask.any() and np.any(psd_mod[tidal_mask] > 0):
            tidal_freqs = freqs[tidal_mask]
            tidal_psd   = psd_mod[tidal_mask]
            dom_idx     = int(np.argmax(tidal_psd))
            dom_freq    = float(tidal_freqs[dom_idx])
            dom_period  = 1.0 / dom_freq if dom_freq > 0 else np.nan
            # Amplitude: |FFT[k]| * 2 / N
            # map back to global index
            global_tidal_indices = np.where(tidal_mask)[0]
            dom_global_idx = global_tidal_indices[dom_idx]
            dom_amplitude = float(2.0 * np.abs(fft_mod[dom_global_idx]) / n)
        else:
            dom_period    = np.nan
            dom_amplitude = 0.0

        results["Dominant Tidal Period (h)"]    = dom_period
        results["Dominant Tidal Amplitude"]     = dom_amplitude

        # ── Relative tidal amplitude vs mean discharge ────────────────────────
        mean_q = abs(float(np.mean(model_vals)))
        rel_tidal_pct = 100.0 * dom_amplitude / mean_q if mean_q > 1.0 else 0.0
        results["Relative Tidal Amplitude (%)"] = rel_tidal_pct

        # ── Peak-to-trough oscillation via Hilbert envelope ───────────────────
        try:
            analytic = spsig.hilbert(model_resid)
            envelope = np.abs(analytic)
            mean_envelope = float(np.mean(envelope))
            max_envelope  = float(np.max(envelope))
        except Exception:
            mean_envelope = 0.0
            max_envelope  = 0.0
        results["Mean Oscillation Envelope"]     = mean_envelope
        results["Max Oscillation Envelope"]      = max_envelope

        # ── Phase coherence: cross-spectral coherence in tidal band ───────────
        try:
            f_coh, coh = spsig.coherence(model_resid, bc_resid,
                                          fs=fs, nperseg=min(256, n // 2))
            tidal_coh_mask = (f_coh > 1.0 / 28.0) & (f_coh < 1.0 / 10.0)
            if tidal_coh_mask.any():
                mean_tidal_coherence = float(np.mean(coh[tidal_coh_mask]))
            else:
                mean_tidal_coherence = np.nan
        except Exception:
            mean_tidal_coherence = np.nan
        results["Tidal-Band Coherence (Model vs BC)"] = mean_tidal_coherence

        # ══════════════════════════════════════════════════════════════════════
        # ASSESSMENT: weighted scoring system
        # ══════════════════════════════════════════════════════════════════════
        score = 0.0   # 0 = perfect, accumulates penalties

        # Absolute-significance flags.  When both model and BC residuals are at
        # the noise floor (e.g. the cross-section closely replicates a BC that
        # contains no tidal signal), ratio- and percentage-based metrics become
        # numerically meaningless.  Only apply tidal-band penalties when the
        # model's own tidal-band energy is non-trivially large relative to its
        # total spectral energy.
        model_tidal_significant = tidal_pct_mod > 2.0   # model has >2 % in tidal band
        model_hf_significant    = hf_pct_mod    > 1.0   # model has >1 % in HF band
        results["Model Tidal Signal Significant"] = model_tidal_significant
        results["Model HF Signal Significant"]    = model_hf_significant

        # 1. Tidal contamination ratio  (model has more tidal energy than BC)
        #    Guard: only penalise when the model's own tidal-band energy is
        #    non-trivial. Without this guard, a near-zero BC tidal energy
        #    (e.g. upstream transect closely replicating a flat river BC) yields
        #    an infinite ratio and a spurious FAIL verdict.
        if model_tidal_significant:
            if tidal_contamination_ratio > 10.0:
                score += 40
            elif tidal_contamination_ratio > 5.0:
                score += 25
            elif tidal_contamination_ratio > 3.0:
                score += 12

        # 2. Relative tidal amplitude vs mean discharge
        if rel_tidal_pct > 15.0:
            score += 30
        elif rel_tidal_pct > 8.0:
            score += 18
        elif rel_tidal_pct > 3.0:
            score += 8

        # 3. Model tidal-band energy share
        if tidal_pct_mod > 30.0:
            score += 20
        elif tidal_pct_mod > 15.0:
            score += 10
        elif tidal_pct_mod > 5.0:
            score += 4

        # 4. High-frequency noise (sawtooth)
        #    Guard: only penalise when model HF energy is non-trivial; avoids
        #    flagging noise-floor percentages when the total residual is tiny.
        if model_hf_significant:
            if hf_pct_mod > 15.0:
                score += 15
            elif hf_pct_mod > 5.0:
                score += 8
            elif hf_pct_mod > 2.0:
                score += 3

        # 5. Low coherence in tidal band → energy is NOT from BC → reflection
        if not np.isnan(mean_tidal_coherence):
            if mean_tidal_coherence < 0.2 and tidal_pct_mod > 5.0:
                score += 15
            elif mean_tidal_coherence < 0.4 and tidal_pct_mod > 5.0:
                score += 8

        results["Composite Score"] = score

        if score >= 50:
            assessment = "FAIL"
            assessment_detail = (
                "Significant tidal wave reflection from the rigid upstream\n"
                "Q-boundary is detected. The standing-wave and/or sawtooth\n"
                "artefacts are likely distorting the hydrodynamics throughout\n"
                "the model domain. Consider extending the upstream channel\n"
                "with a geometric & roughness sponge (shallow plateau with\n"
                "high Manning's n) to absorb the tidal energy."
            )
        elif score >= 25:
            assessment = "WARNING"
            assessment_detail = (
                "Moderate tidal energy contamination is present in the model\n"
                "discharge that does not originate from the upstream BC.\n"
                "Results near the upstream boundary may be unreliable.\n"
                "Consider evaluating with a longer/shallower sponge zone\n"
                "or verifying that this station is far enough downstream."
            )
        else:
            assessment = "PASS"
            assessment_detail = (
                "No significant tidal wave reflection artefacts were detected.\n"
                "The rigid upstream Q-boundary does not appear to be introducing\n"
                "problematic standing waves into the model discharge at this\n"
                "cross-section location."
            )

        results["Assessment"]        = assessment
        results["Assessment Detail"] = assessment_detail
        return results

    def us_wave_refraction_test(self):
        """
        Interactive tool: select a model cross-section discharge and the
        upstream boundary-condition discharge, run spectral diagnostics
        to detect tidal wave reflection artefacts from the rigid Q-boundary.
        """
        all_series = self._get_all_named_series()
        if len(all_series) < 2:
            messagebox.showwarning(
                "Not Enough Series",
                "You need at least two pinned or boundary-condition series loaded.\n\n"
                "Pin a model cross-section discharge and load a BC discharge first."
            )
            return

        # ── Custom two-series selector (model output vs BC input) ─────────
        dialog = tk.Toplevel(self.root)
        dialog.title("US Wave Refraction Test – Select Series")
        dialog.geometry("560x400")
        dialog.configure(bg=BG_COLOR)
        dialog.grab_set()
        dialog.transient(self.root)

        tk.Label(
            dialog,
            text="Select the MODEL cross-section discharge series:",
            fg=TEXT_COLOR, bg=BG_COLOR, font=("Arial", 9, "bold")
        ).pack(anchor=tk.W, padx=20, pady=(18, 4))

        names = [s["name"] for s in all_series]
        model_var = tk.StringVar(value=names[0])
        model_cb = ttk.Combobox(dialog, textvariable=model_var,
                                values=names, state="readonly", width=62)
        model_cb.pack(padx=20, fill=tk.X)

        tk.Label(
            dialog,
            text="Select the upstream BOUNDARY CONDITION discharge series:",
            fg=TEXT_COLOR, bg=BG_COLOR, font=("Arial", 9, "bold")
        ).pack(anchor=tk.W, padx=20, pady=(14, 4))

        bc_var = tk.StringVar(value=names[-1] if len(names) > 1 else names[0])
        bc_cb = ttk.Combobox(dialog, textvariable=bc_var,
                             values=names, state="readonly", width=62)
        bc_cb.pack(padx=20, fill=tk.X)

        tk.Label(
            dialog,
            text=(
                "This test compares the spectral content of both discharge\n"
                "time series to detect tidal-frequency energy in the model\n"
                "output that is absent from the boundary input — the hallmark\n"
                "of an unphysical standing-wave reflection off the rigid\n"
                "upstream Q-boundary face."
            ),
            fg=TEXT_MUTED, bg=BG_COLOR, font=("Arial", 8, "italic"),
            justify=tk.LEFT
        ).pack(anchor=tk.W, padx=20, pady=(12, 0))

        sel = {"confirmed": False, "model": None, "bc": None}

        def on_run():
            m_name = model_var.get()
            b_name = bc_var.get()
            if m_name == b_name:
                messagebox.showwarning(
                    "Warning", "Please select two different series.",
                    parent=dialog
                )
                return
            sel["confirmed"] = True
            sel["model"] = names.index(m_name)
            sel["bc"]    = names.index(b_name)
            dialog.destroy()

        def on_cancel():
            dialog.destroy()

        btn_frame = tk.Frame(dialog, bg=BG_COLOR)
        btn_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=20, pady=18)
        self.make_button(btn_frame, "Run Test", on_run,
                         bg_color=ACCENT_ORANGE).pack(side=tk.RIGHT)
        self.make_dark_button(btn_frame, "Cancel",
                              on_cancel).pack(side=tk.RIGHT, padx=10)
        dialog.protocol("WM_DELETE_WINDOW", on_cancel)
        self.root.wait_window(dialog)

        if not sel["confirmed"]:
            return

        model_s = all_series[sel["model"]]
        bc_s    = all_series[sel["bc"]]

        # ── Align onto common 1-hour grid ─────────────────────────────────
        common_idx, model_vals, bc_vals = self._align_series(
            model_s["times"], model_s["values"],
            bc_s["times"],    bc_s["values"]
        )
        if common_idx is None or len(model_vals) < 48:
            messagebox.showerror(
                "Error",
                "No (or insufficient) overlapping time period between the\n"
                "two series. Need at least 48 hours of overlap."
            )
            return

        # ── Run diagnostics ───────────────────────────────────────────────
        diag = self._compute_wave_refraction_diagnostics(
            common_idx, model_vals, bc_vals
        )
        if "error" in diag:
            messagebox.showerror("Error", diag["error"])
            return

        assessment = diag["Assessment"]
        assessment_detail = diag["Assessment Detail"]
        score = diag["Composite Score"]
        units_label = model_s.get("units", "")

        # ── Build results window ──────────────────────────────────────────
        res_win = tk.Toplevel(self.root)
        res_win.title("US Wave Refraction Test Results")
        res_win.geometry("720x750")
        res_win.configure(bg=BG_COLOR)
        res_win.transient(self.root)

        # ── Header ────────────────────────────────────────────────────────
        hdr = tk.Frame(res_win, bg=PANEL_COLOR, padx=14, pady=10)
        hdr.pack(fill=tk.X)
        tk.Label(
            hdr, text="US Wave Refraction Test",
            fg=ACCENT_ORANGE, bg=PANEL_COLOR,
            font=("Arial", 13, "bold")
        ).pack(anchor=tk.W)
        tk.Label(
            hdr, text=f"Model: {model_s['name']}",
            fg=TEXT_MUTED, bg=PANEL_COLOR, font=("Arial", 8)
        ).pack(anchor=tk.W)
        tk.Label(
            hdr, text=f"BC:    {bc_s['name']}",
            fg=TEXT_MUTED, bg=PANEL_COLOR, font=("Arial", 8)
        ).pack(anchor=tk.W)
        period_str = (
            f"{common_idx[0].strftime('%Y-%m-%d')} – "
            f"{common_idx[-1].strftime('%Y-%m-%d')}"
        )
        tk.Label(
            hdr,
            text=f"Period: {period_str}  |  N = {len(model_vals):,} hourly points",
            fg=TEXT_MUTED, bg=PANEL_COLOR, font=("Arial", 8)
        ).pack(anchor=tk.W)

        # ── Assessment banner ─────────────────────────────────────────────
        if assessment == "FAIL":
            banner_bg = ACCENT_RED
        elif assessment == "WARNING":
            banner_bg = ACCENT_ORANGE
        else:
            banner_bg = ACCENT_GREEN

        banner = tk.Frame(res_win, bg=banner_bg, padx=14, pady=10)
        banner.pack(fill=tk.X, padx=12, pady=(10, 4))
        tk.Label(
            banner,
            text=f"RESULT:  {assessment}   (Score: {score:.0f} / 100)",
            fg="white", bg=banner_bg, font=("Arial", 12, "bold")
        ).pack(anchor=tk.W)
        tk.Label(
            banner, text=assessment_detail,
            fg="white", bg=banner_bg,
            font=("Arial", 8), justify=tk.LEFT, wraplength=660
        ).pack(anchor=tk.W, pady=(4, 0))

        # ── Diagnostics table ─────────────────────────────────────────────
        diag_frame = tk.LabelFrame(
            res_win, text="Spectral Diagnostics",
            fg=ACCENT_ORANGE, bg=PANEL_COLOR, bd=1, relief=tk.SOLID,
            padx=0, pady=0, font=("Arial", 9, "bold")
        )
        diag_frame.pack(fill=tk.BOTH, expand=True, padx=12, pady=(6, 6))

        style = ttk.Style()
        style.configure(
            "Wave.Treeview",
            background=BG_COLOR, foreground=TEXT_COLOR,
            fieldbackground=BG_COLOR, rowheight=20
        )
        style.configure(
            "Wave.Treeview.Heading",
            background=PANEL_BORDER, foreground=TEXT_COLOR
        )
        style.map(
            "Wave.Treeview",
            background=[("selected", ACCENT_COLOR)],
            foreground=[("selected", TEXT_COLOR)]
        )

        tree = ttk.Treeview(
            diag_frame, style="Wave.Treeview",
            columns=("metric", "value"), show="headings"
        )
        tree.heading("metric", text="Metric")
        tree.heading("value",  text="Value")
        tree.column("metric", width=380, anchor=tk.W)
        tree.column("value",  width=200, anchor=tk.E)

        vsb = tk.Scrollbar(diag_frame, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=vsb.set)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)

        # Ordered display keys (skip assessment fields already shown)
        skip = {"Assessment", "Assessment Detail", "Composite Score"}
        display_order = [
            "Model Mean Discharge", "BC Mean Discharge",
            "Model Std Dev", "BC Std Dev",
            "Model Range (max-min)", "BC Range (max-min)",
            "Model Residual Std (detrended)", "BC Residual Std (detrended)",
            "Model Tidal-Band Energy (%)", "BC Tidal-Band Energy (%)",
            "Tidal Contamination Ratio (Model/BC)",
            "Model Semi-Diurnal Energy (%)",
            "Dominant Tidal Period (h)", "Dominant Tidal Amplitude",
            "Relative Tidal Amplitude (%)",
            "Mean Oscillation Envelope", "Max Oscillation Envelope",
            "Model HF Noise Energy (%)", "BC HF Noise Energy (%)",
            "Tidal-Band Coherence (Model vs BC)",
            "Composite Score",
        ]

        def _fmt(v):
            if isinstance(v, float):
                if np.isinf(v):
                    return "∞"
                return "—" if np.isnan(v) else f"{v:.4f}"
            return str(v)

        row_idx = 0
        for key in display_order:
            if key in skip:
                continue
            val = diag.get(key, "—")
            tag = "even" if row_idx % 2 == 0 else "odd"
            tree.insert("", tk.END, values=(key, _fmt(val)), tags=(tag,))
            row_idx += 1

        # Any remaining keys not in display_order
        for key, val in diag.items():
            if key in skip or key in display_order:
                continue
            tag = "even" if row_idx % 2 == 0 else "odd"
            tree.insert("", tk.END, values=(key, _fmt(val)), tags=(tag,))
            row_idx += 1

        tree.tag_configure("even", background=PANEL_COLOR)
        tree.tag_configure("odd",  background=BG_COLOR)

        # ── Bottom buttons ────────────────────────────────────────────────
        bottom = tk.Frame(res_win, bg=BG_COLOR)
        bottom.pack(fill=tk.X, padx=12, pady=(0, 10))
        self.make_dark_button(bottom, "Close",
                              res_win.destroy).pack(side=tk.RIGHT)

    # ─────────────────────────────────────────────────────────────────────────
    # CALIBRATION REPORT GENERATOR
    # ─────────────────────────────────────────────────────────────────────────

    def _get_all_named_series(self):
        """Collect all currently available named series (current + overlays)."""
        series_list = []

        # Current active model series
        if self.current_ds:
            try:
                s = self.get_current_series_selection()
                if s:
                    vals, units = convert_series_to_display_units(
                        s["raw_values"], s["units"], self.use_imperial_units
                    )
                    series_list.append({
                        "name": f"[Active] {s['label']}",
                        "times": s["times"],
                        "values": vals,
                        "units": units,
                    })
            except Exception:
                pass

        # Pinned / overlay series
        for ov in self.overlays:
            if not ov["visible"]:
                continue
            raw = ov.get("raw_values", ov.get("values", []))
            vals, units = convert_series_to_display_units(
                raw, ov.get("units", ""), self.use_imperial_units
            )
            series_list.append({
                "name": ov["name"],
                "times": ov["times"],
                "values": vals,
                "units": units,
            })
        return series_list

    def _select_two_series_dialog(self, all_series):
        """Modal dialog to select two series for comparison. Returns (idx_a, idx_b) or None."""
        dialog = tk.Toplevel(self.root)
        dialog.title("Select Series for Comparison Report")
        dialog.geometry("520x360")
        dialog.configure(bg=BG_COLOR)
        dialog.grab_set()
        dialog.transient(self.root)

        tk.Label(
            dialog, text="Select the SIMULATED (model) series:",
            fg=TEXT_COLOR, bg=BG_COLOR, font=("Arial", 9, "bold")
        ).pack(anchor=tk.W, padx=20, pady=(18, 4))

        names = [s["name"] for s in all_series]
        sim_var = tk.StringVar(value=names[0])
        sim_cb = ttk.Combobox(dialog, textvariable=sim_var, values=names, state="readonly", width=58)
        sim_cb.pack(padx=20, fill=tk.X)

        tk.Label(
            dialog, text="Select the OBSERVED (reference) series:",
            fg=TEXT_COLOR, bg=BG_COLOR, font=("Arial", 9, "bold")
        ).pack(anchor=tk.W, padx=20, pady=(12, 4))

        obs_var = tk.StringVar(value=names[-1] if len(names) > 1 else names[0])
        obs_cb = ttk.Combobox(dialog, textvariable=obs_var, values=names, state="readonly", width=58)
        obs_cb.pack(padx=20, fill=tk.X)

        tk.Label(
            dialog,
            text=(
                "Note: Statistics (RMSE, bias, NSE, R²…) treat the OBSERVED series as\n"
                "the reference/truth and the SIMULATED series as the model estimate."
            ),
            fg=TEXT_MUTED, bg=BG_COLOR, font=("Arial", 8, "italic"), justify=tk.LEFT
        ).pack(anchor=tk.W, padx=20, pady=(10, 0))

        result = {"confirmed": False, "sim": None, "obs": None}

        def on_confirm():
            sim_name = sim_var.get()
            obs_name = obs_var.get()
            if sim_name == obs_name:
                messagebox.showwarning("Warning", "Please select two different series.", parent=dialog)
                return
            result["confirmed"] = True
            result["sim"] = names.index(sim_name)
            result["obs"] = names.index(obs_name)
            dialog.destroy()

        def on_cancel():
            dialog.destroy()

        btn_frame = tk.Frame(dialog, bg=BG_COLOR)
        btn_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=20, pady=18)
        self.make_button(btn_frame, "Generate Report", on_confirm, bg_color=ACCENT_COLOR).pack(side=tk.RIGHT)
        self.make_dark_button(btn_frame, "Cancel", on_cancel).pack(side=tk.RIGHT, padx=10)
        dialog.protocol("WM_DELETE_WINDOW", on_cancel)

        self.root.wait_window(dialog)
        return result if result["confirmed"] else None

    @staticmethod
    def _align_series(times_a, vals_a, times_b, vals_b):
        """Interpolate both series onto a common 1-hour time grid and return aligned arrays."""
        s_a = pd.Series(np.array(vals_a, dtype=float), index=pd.DatetimeIndex(times_a)).sort_index()
        s_b = pd.Series(np.array(vals_b, dtype=float), index=pd.DatetimeIndex(times_b)).sort_index()
        t_start = max(s_a.index.min(), s_b.index.min())
        t_end   = min(s_a.index.max(), s_b.index.max())
        if t_start >= t_end:
            return None, None, None
        common_idx = pd.date_range(t_start, t_end, freq="1h")
        ra = s_a.reindex(s_a.index.union(common_idx)).interpolate("time").reindex(common_idx)
        rb = s_b.reindex(s_b.index.union(common_idx)).interpolate("time").reindex(common_idx)
        mask = ra.notna() & rb.notna()
        return common_idx[mask], ra[mask].values, rb[mask].values

    @staticmethod
    def _compute_diagnostics(sim, obs):
        """Return a dict of calibration skill metrics."""
        diff = sim - obs
        n = len(diff)
        rmse  = float(np.sqrt(np.mean(diff**2)))
        mae   = float(np.mean(np.abs(diff)))
        bias  = float(np.mean(diff))
        std_e = float(np.std(diff))
        obs_mean = float(np.mean(obs))
        ss_res = float(np.sum(diff**2))
        ss_tot = float(np.sum((obs - obs_mean)**2))
        nse   = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        r2    = float(np.corrcoef(sim, obs)[0, 1]**2) if n > 1 else np.nan
        pbias = 100.0 * float(np.sum(diff)) / float(np.sum(np.abs(obs))) if np.sum(np.abs(obs)) > 0 else np.nan
        sim_peak_idx = int(np.argmax(sim))
        obs_peak_idx = int(np.argmax(obs))
        return {
            "N": n,
            "RMSE": rmse,
            "MAE": mae,
            "Bias (mean error)": bias,
            "Std. of Error": std_e,
            "NSE": nse,
            "R²": r2,
            "PBIAS (%)": pbias,
            "Sim Peak Value": float(sim[sim_peak_idx]),
            "Obs Peak Value": float(obs[obs_peak_idx]),
            "Peak Timing Offset (h)": sim_peak_idx - obs_peak_idx,
        }

    def create_comparison_report(self):
        """Generate an 8.5×11″ calibration comparison report PDF/JPG."""
        all_series = self._get_all_named_series()
        if len(all_series) < 2:
            messagebox.showwarning(
                "Not Enough Series",
                "You need at least two pinned or observed series loaded before\n"
                "generating a comparison report.\n\n"
                "Use 'Pin Current Plot' or import observed gage data first."
            )
            return

        sel = self._select_two_series_dialog(all_series)
        if not sel:
            return

        sim_s = all_series[sel["sim"]]
        obs_s = all_series[sel["obs"]]

        # ── Align onto common grid ────────────────────────────────────────────
        common_idx, sim_vals, obs_vals = self._align_series(
            sim_s["times"], sim_s["values"],
            obs_s["times"], obs_s["values"]
        )
        if common_idx is None or len(sim_vals) < 2:
            messagebox.showerror("Error", "No overlapping time period found between the two selected series.")
            return

        # ── Derived series ────────────────────────────────────────────────────
        residuals = sim_vals - obs_vals

        # ── Diagnostics ───────────────────────────────────────────────────────
        diag = self._compute_diagnostics(sim_vals, obs_vals)
        units_label = sim_s.get("units", "")

        # ── Choose save path ──────────────────────────────────────────────────
        default_stem = sanitize_file_stem(f"CalReport_{sim_s['name']}_vs_{obs_s['name']}")
        initial_dir = os.path.dirname(self.current_file_path) if self.current_file_path else os.getcwd()
        save_path = filedialog.asksaveasfilename(
            title="Save Calibration Report",
            defaultextension=".pdf",
            filetypes=[("PDF", "*.pdf"), ("JPEG image", "*.jpg"), ("PNG image", "*.png")],
            initialdir=initial_dir,
            initialfile=default_stem + ".pdf",
        )
        if not save_path:
            return

        # ── Build the 8.5×11 figure ───────────────────────────────────────────
        # Layout: 5 rows.  Top row spans full width (time series).
        # Row 2: residual time series (full width).
        # Row 3: Q-Q plot | scatter plot.
        # Row 4: residual histogram | duration curve.
        # Row 5: diagnostics table (full width).

        fig = plt.figure(figsize=(8.5, 11.0), facecolor="white")
        gs  = fig.add_gridspec(5, 2, height_ratios=[2.2, 1.4, 1.8, 1.8, 2.0],
                               hspace=0.55, wspace=0.35,
                               left=0.10, right=0.95, top=0.93, bottom=0.03)

        PLOT_COLORS = {"sim": "#1a56db", "obs": "#e3341a", "grid": "#e2e8f0"}
        FONT_TITLE  = {"fontsize": 9, "fontweight": "bold", "color": "black"}
        FONT_AXIS   = {"fontsize": 8, "color": "black"}
        FONT_TICK   = {"labelsize": 7}

        def _style(ax, title, xlabel="", ylabel=""):
            ax.set_facecolor("white")
            for sp in ax.spines.values():
                sp.set_edgecolor("#64748b")
            ax.tick_params(colors="black", **FONT_TICK)
            ax.grid(True, color=PLOT_COLORS["grid"], linewidth=0.6, linestyle="--", alpha=0.9)
            ax.set_title(title, **FONT_TITLE, pad=4)
            if xlabel:
                ax.set_xlabel(xlabel, **FONT_AXIS)
            if ylabel:
                ax.set_ylabel(ylabel, **FONT_AXIS)

        # ── Panel 1: Time Series Overlay (full width row 0) ───────────────────
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(common_idx.to_pydatetime(), obs_vals,  color=PLOT_COLORS["obs"],
                 linewidth=1.2, label=f"Observed – {obs_s['name']}", zorder=3)
        ax1.plot(common_idx.to_pydatetime(), sim_vals, color=PLOT_COLORS["sim"],
                 linewidth=1.0, linestyle="--", label=f"Simulated – {sim_s['name']}", zorder=2)
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax1.xaxis.set_major_locator(mdates.AutoDateLocator())
        _style(ax1, "Time Series Comparison", ylabel=units_label)
        ax1.legend(fontsize=7, framealpha=0.9, facecolor="white", edgecolor="#94a3b8")
        fig.autofmt_xdate(rotation=30, ha="right")

        # ── Panel 2: Residual Time Series (full width row 1) ─────────────────
        ax2 = fig.add_subplot(gs[1, :])
        ax2.fill_between(common_idx.to_pydatetime(), residuals, 0,
                         where=(residuals >= 0), alpha=0.45, color=PLOT_COLORS["sim"], label="Over-predict")
        ax2.fill_between(common_idx.to_pydatetime(), residuals, 0,
                         where=(residuals < 0),  alpha=0.45, color=PLOT_COLORS["obs"],  label="Under-predict")
        ax2.axhline(0, color="#64748b", linewidth=0.8)
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax2.xaxis.set_major_locator(mdates.AutoDateLocator())
        _style(ax2, "Residuals (Simulated − Observed)", ylabel=units_label)
        ax2.legend(fontsize=7, framealpha=0.9, facecolor="white", edgecolor="#94a3b8")

        # ── Panel 3: Q-Q Plot (row 2, col 0) ──────────────────────────────────
        ax3 = fig.add_subplot(gs[2, 0])
        obs_sorted = np.sort(obs_vals)
        sim_sorted = np.sort(sim_vals)
        # Interpolate sim quantiles to match obs length
        q_probs = np.linspace(0, 1, len(obs_sorted))
        sim_q   = np.quantile(sim_vals, q_probs)
        v_min = min(obs_sorted.min(), sim_q.min())
        v_max = max(obs_sorted.max(), sim_q.max())
        ax3.plot([v_min, v_max], [v_min, v_max], color="#64748b", linewidth=1.0,
                 linestyle="--", label="1:1 line")
        ax3.scatter(obs_sorted, sim_q, s=3, color=PLOT_COLORS["sim"], alpha=0.6)
        _style(ax3, "Q-Q Plot",
               xlabel=f"Observed ({units_label})", ylabel=f"Simulated ({units_label})")
        ax3.legend(fontsize=7, framealpha=0.9, facecolor="white", edgecolor="#94a3b8")

        # ── Panel 4: Scatter Plot (row 2, col 1) ──────────────────────────────
        ax4 = fig.add_subplot(gs[2, 1])
        ax4.scatter(obs_vals, sim_vals, s=3, alpha=0.35, color=PLOT_COLORS["sim"])
        v_min2 = min(obs_vals.min(), sim_vals.min())
        v_max2 = max(obs_vals.max(), sim_vals.max())
        ax4.plot([v_min2, v_max2], [v_min2, v_max2], color="#64748b", linewidth=1.0,
                 linestyle="--", label="1:1 line")
        # Add linear regression line
        if len(obs_vals) > 1:
            m, b = np.polyfit(obs_vals, sim_vals, 1)
            x_fit = np.linspace(v_min2, v_max2, 100)
            ax4.plot(x_fit, m * x_fit + b, color=PLOT_COLORS["obs"], linewidth=1.0,
                     label=f"Fit: y={m:.2f}x+{b:.2f}")
        _style(ax4, "Scatter Plot",
               xlabel=f"Observed ({units_label})", ylabel=f"Simulated ({units_label})")
        ax4.legend(fontsize=7, framealpha=0.9, facecolor="white", edgecolor="#94a3b8")

        # ── Panel 5: Residual Histogram (row 3, col 0) ────────────────────────
        ax5 = fig.add_subplot(gs[3, 0])
        n_bins = min(50, max(10, len(residuals) // 30))
        ax5.hist(residuals, bins=n_bins, color=PLOT_COLORS["sim"], edgecolor="white",
                 linewidth=0.3, alpha=0.85)
        ax5.axvline(float(np.mean(residuals)), color=PLOT_COLORS["obs"],
                    linewidth=1.2, linestyle="--", label=f"Mean={np.mean(residuals):.3f}")
        ax5.axvline(0.0, color="#64748b", linewidth=0.8, linestyle="-")
        _style(ax5, "Residual Distribution",
               xlabel=f"Residual ({units_label})", ylabel="Count")
        ax5.legend(fontsize=7, framealpha=0.9, facecolor="white", edgecolor="#94a3b8")

        # ── Panel 6: Flow/Stage Duration Curves (row 3, col 1) ───────────────
        ax6 = fig.add_subplot(gs[3, 1])
        obs_exceed = np.sort(obs_vals)[::-1]
        sim_exceed = np.sort(sim_vals)[::-1]
        ep = np.linspace(0, 100, len(obs_exceed))
        ep_sim = np.linspace(0, 100, len(sim_exceed))
        ax6.plot(ep,     obs_exceed, color=PLOT_COLORS["obs"], linewidth=1.2, label="Observed")
        ax6.plot(ep_sim, sim_exceed, color=PLOT_COLORS["sim"], linewidth=1.0,
                 linestyle="--", label="Simulated")
        _style(ax6, "Exceedance Duration Curve",
               xlabel="Exceedance (%)", ylabel=units_label)
        ax6.legend(fontsize=7, framealpha=0.9, facecolor="white", edgecolor="#94a3b8")

        # ── Panel 7: Diagnostics Table (full width row 4) ─────────────────────
        ax7 = fig.add_subplot(gs[4, :])
        ax7.axis("off")

        # Table data
        row_labels = list(diag.keys())
        row_vals   = []
        for k, v in diag.items():
            if isinstance(v, float):
                row_vals.append([f"{v:.4f}"])
            else:
                row_vals.append([str(v)])

        # Descriptions for each metric
        descriptions = {
            "N":                    "Number of paired time steps used",
            "RMSE":                 "Root Mean Square Error (same units as data)",
            "MAE":                  "Mean Absolute Error",
            "Bias (mean error)":    "Mean residual (+ve = over-prediction)",
            "Std. of Error":        "Standard deviation of residuals",
            "NSE":                  "Nash–Sutcliffe Efficiency (1.0 = perfect)",
            "R²":                   "Coefficient of Determination (Pearson r²)",
            "PBIAS (%)":            "Percent Bias relative to sum |observed|",
            "Sim Peak Value":       f"Maximum simulated value ({units_label})",
            "Obs Peak Value":       f"Maximum observed value ({units_label})",
            "Peak Timing Offset (h)":"Hours: Sim peak time − Obs peak time",
        }

        # Build full table rows: [Metric | Value | Description]
        table_data = []
        for k in row_labels:
            v = diag[k]
            fmt = f"{v:.4f}" if isinstance(v, float) else str(v)
            table_data.append([k, fmt, descriptions.get(k, "")])

        col_labels = ["Metric", "Value", "Description"]
        col_widths = [0.22, 0.14, 0.62]

        tbl = ax7.table(
            cellText=table_data,
            colLabels=col_labels,
            cellLoc="left",
            loc="upper left",
            bbox=[0, 0, 1, 1],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7.5)

        # Style header row
        for col_idx in range(len(col_labels)):
            cell = tbl[0, col_idx]
            cell.set_facecolor("#1e3a5f")
            cell.set_text_props(color="white", fontweight="bold")

        # Style alternating data rows
        for row_idx in range(1, len(table_data) + 1):
            bg = "#f0f4ff" if row_idx % 2 == 0 else "white"
            for col_idx in range(len(col_labels)):
                cell = tbl[row_idx, col_idx]
                cell.set_facecolor(bg)
                cell.set_text_props(color="black")

        # Column widths
        for col_idx, w in enumerate(col_widths):
            for row_idx in range(len(table_data) + 1):
                tbl[row_idx, col_idx].set_width(w)

        ax7.set_title("Calibration Diagnostic Statistics", **FONT_TITLE, pad=6)

        # ── Report title ──────────────────────────────────────────────────────
        period_str = (
            f"{common_idx[0].strftime('%Y-%m-%d')} – {common_idx[-1].strftime('%Y-%m-%d')}"
        )
        units_flag = "[Imperial]" if self.use_imperial_units else "[SI]"
        fig.suptitle(
            f"Calibration Comparison Report  {units_flag}\n"
            f"Sim: {sim_s['name']}    Obs: {obs_s['name']}\n"
            f"Period: {period_str}    N = {diag['N']:,} hourly values",
            fontsize=8.5, fontweight="bold", color="black", y=0.985,
            multialignment="center"
        )

        # ── Save ──────────────────────────────────────────────────────────────
        ext = os.path.splitext(save_path)[1].lower()
        fmt_map = {".pdf": "pdf", ".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png"}
        fmt = fmt_map.get(ext, "pdf")

        try:
            fig.savefig(save_path, dpi=300, format=fmt,
                        bbox_inches="tight", facecolor="white")
            messagebox.showinfo(
                "Report Saved",
                f"Calibration report saved to:\n{save_path}"
            )
        except Exception as e:
            messagebox.showerror("Save Error", f"Failed to save report:\n{e}")
        finally:
            plt.close(fig)

    def trigger_observed_import(self, station_key, data_type):
        """Parse parameters from GUI and load/register observed series (with QAQC if enabled)."""
        try:
            start_str = self.obs_start_entry.get().strip()
            end_str = self.obs_end_entry.get().strip()
            start_dt = parse_date_string(start_str)
            end_dt = parse_date_string(end_str)
        except Exception as e:
            messagebox.showerror("Error", f"Invalid start/end date format: {e}")
            return
            
        try:
            offset_val = float(self.obs_offset_entry.get().strip())
        except ValueError:
            messagebox.showerror("Error", "Vertical offset must be a numeric value.")
            return

        station_info = OBS_STATIONS.get(station_key)
        if not station_info:
            return
            
        # Display progress window
        progress_win = tk.Toplevel(self.root)
        progress_win.title("Importing observed data")
        progress_win.geometry("350x120")
        progress_win.configure(bg=BG_COLOR)
        progress_win.grab_set()
        progress_win.transient(self.root)
        
        lbl = tk.Label(progress_win, text=f"Downloading raw {data_type} data for\n{station_info['display_name']}...", fg=TEXT_COLOR, bg=BG_COLOR, font=("Arial", 10, "bold"), pady=15)
        lbl.pack()
        
        self.root.update()
        
        times, raw_values = [], []
        api_reported_units = "unknown"
        physical_unit = "unknown"
        success = False
        error_msg = ""
        
        try:
            times, raw_values, api_reported_units, physical_unit = self.fetch_raw_observed_data(station_key, data_type, start_dt, end_dt)
            success = True
        except Exception as e:
            error_msg = str(e)
            
        progress_win.destroy()
        
        if success and times:
            selected_units = self.import_units
            
            # QAQC Mode Check
            if self.import_qaqc_var.get():
                qaqc_res = self.show_qaqc_window(station_info, data_type, times, raw_values, api_reported_units)
                if not qaqc_res["confirmed"]:
                    # User canceled import
                    return
                selected_units = qaqc_res["selected_units"]
            
            clean_data = messagebox.askyesno(
                "Clean Data",
                "Would you like to 'clean' the imported data?\n\nThis will remove extreme outliers, fill in data gaps up to 1 week using linear interpolation, and if it's water level data with a strong tidal signal, superimpose the mean tidal signal over the interpolated trend."
            )
            if clean_data:
                times, raw_values = self.clean_observed_data(times, raw_values, data_type)

            # Process and apply offset/conversions
            values, units = self.process_raw_observed_data(data_type, times, raw_values, physical_unit, selected_units, offset_val)
            
            color = self.get_next_overlay_color()
            type_label = "Stage" if data_type == "stage" else "Discharge"
            legend_name = f"Observed {type_label} ({station_info['display_name']})"
            if offset_val != 0.0:
                legend_name += f" (Shift {offset_val:+.1f})"
                
            self.add_overlay({
                "name": legend_name,
                "times": times,
                "raw_values": values,
                "units": units,
                "visible": True,
                "color": color,
                "line_style": "o:",  # dotted with circle markers
                "file_path": "API Download",
                "kind": "observed_gage"
            })
            
            messagebox.showinfo("Import Success", f"Successfully imported {len(times)} observed points for {station_info['display_name']}.")
            self.plot_data()
        else:
            messagebox.showerror("Import Error", f"Failed to download observed data:\n{error_msg or 'No values returned.'}")

    def toggle_import_units(self):
        """Toggle between importing as Imperial and SI units."""
        if self.import_units == "Imperial":
            self.import_units = "SI"
        else:
            self.import_units = "Imperial"
        self.import_unit_btn.config(text="SI (meters/cms)" if self.import_units == "SI" else "Imperial (feet/cfs)")

    def show_qaqc_window(self, station_info, data_type, times, raw_values, api_reported_units):
        """Displays a separate QAQC window showing raw values and units selection."""
        qaqc_win = tk.Toplevel(self.root)
        qaqc_win.title(f"QAQC: {station_info['display_name']} ({data_type.capitalize()})")
        qaqc_win.geometry("520x480")
        qaqc_win.configure(bg=BG_COLOR)
        qaqc_win.grab_set()
        qaqc_win.transient(self.root)
        
        # Header Info
        header_frame = tk.Frame(qaqc_win, bg=PANEL_COLOR, bd=1, relief=tk.SOLID, padx=10, pady=10)
        header_frame.pack(fill=tk.X, padx=15, pady=(15, 10))
        
        tk.Label(header_frame, text=f"Station: {station_info['display_name']}", fg=TEXT_COLOR, bg=PANEL_COLOR, font=("Arial", 10, "bold")).pack(anchor=tk.W)
        tk.Label(header_frame, text=f"Data Type: {data_type.capitalize()}", fg=TEXT_MUTED, bg=PANEL_COLOR).pack(anchor=tk.W)
        tk.Label(header_frame, text=f"API Reported Units: {api_reported_units}", fg=TEXT_MUTED, bg=PANEL_COLOR).pack(anchor=tk.W)
        
        tk.Label(qaqc_win, text="First 10 raw values returned by the API:", fg=TEXT_COLOR, bg=BG_COLOR, font=("Arial", 9, "bold")).pack(anchor=tk.W, padx=15, pady=(5, 5))
        
        # Treeview to show first 10 values
        list_frame = tk.Frame(qaqc_win, bg=BG_COLOR)
        list_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=5)
        
        # Style treeview
        style = ttk.Style()
        style.configure("Treeview", background=PANEL_COLOR, foreground=TEXT_COLOR, fieldbackground=PANEL_COLOR, bordercolor=PANEL_BORDER, rowheight=20)
        style.configure("Treeview.Heading", background=PANEL_BORDER, foreground=TEXT_COLOR)
        
        tree = ttk.Treeview(list_frame, columns=("time", "val"), show="headings", height=8)
        tree.heading("time", text="Timestamp")
        tree.heading("val", text="Raw API Value")
        tree.column("time", width=220, anchor=tk.W)
        tree.column("val", width=150, anchor=tk.E)
        
        tree_scroll = tk.Scrollbar(list_frame, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=tree_scroll.set)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Insert values
        for t, v in zip(times[:10], raw_values[:10]):
            tree.insert("", tk.END, values=(t.strftime("%Y-%m-%d %H:%M:%S"), f"{v:.4f}"))
            
        # Switch Units Frame
        switch_frame = tk.LabelFrame(qaqc_win, text="Select correct raw units for import", fg=TEXT_COLOR, bg=PANEL_COLOR, bd=1, relief=tk.SOLID, padx=10, pady=10, font=("Arial", 9, "bold"))
        switch_frame.pack(fill=tk.X, padx=15, pady=10)
        
        unit_var = tk.StringVar(value="Imperial")
        
        # Guess units based on magnitude (Carrollton stage ~2.65 is feet, Venice stage ~0.5 is meters, etc.)
        hint_text = ""
        if data_type == "stage" and len(raw_values) > 0:
            avg_val = sum(raw_values[:5]) / len(raw_values[:5])
            if avg_val > 2.0:
                hint_text = "Hint: Values are likely in feet (Imperial)."
                unit_var.set("Imperial")
            elif avg_val < 1.2:
                hint_text = "Hint: Values are likely in meters (SI)."
                unit_var.set("SI")
                
        if hint_text:
            tk.Label(switch_frame, text=hint_text, fg=ACCENT_COLOR, bg=PANEL_COLOR, font=("Arial", 8, "italic")).pack(anchor=tk.W, pady=(0, 5))
            
        stage_units_text = "Imperial (feet)" if data_type == "stage" else "Imperial (cfs)"
        si_units_text = "SI (meters)" if data_type == "stage" else "SI (cms)"
        
        tk.Radiobutton(switch_frame, text=stage_units_text, variable=unit_var, value="Imperial", fg=TEXT_COLOR, bg=PANEL_COLOR, selectcolor=BG_COLOR, font=("Arial", 9, "bold")).pack(side=tk.LEFT, padx=10)
        tk.Radiobutton(switch_frame, text=si_units_text, variable=unit_var, value="SI", fg=TEXT_COLOR, bg=PANEL_COLOR, selectcolor=BG_COLOR, font=("Arial", 9, "bold")).pack(side=tk.LEFT, padx=10)
        
        # Action Buttons
        btn_frame = tk.Frame(qaqc_win, bg=BG_COLOR)
        btn_frame.pack(fill=tk.X, padx=15, pady=(0, 15))
        
        decision = {"confirmed": False, "selected_units": "Imperial"}
        
        def on_confirm():
            decision["confirmed"] = True
            decision["selected_units"] = unit_var.get()
            qaqc_win.destroy()
            
        def on_cancel():
            qaqc_win.destroy()
            
        self.make_button(btn_frame, "Confirm & Import", on_confirm, bg_color=ACCENT_GREEN).pack(side=tk.RIGHT, padx=5)
        self.make_dark_button(btn_frame, "Cancel", on_cancel).pack(side=tk.RIGHT, padx=5)
        
        self.root.wait_window(qaqc_win)
        return decision

    def _get_datum_adjustment_series(self, station_key, usace_code, times):
        """
        Parses GageNotes/datum_records/*.txt dynamically to build an array of NAVD88 adjustments
        that align with the provided times array.
        """
        import os, glob
        # Try to locate GageNotes relative to script directory
        datum_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "GageNotes", "datum_records")
        if not os.path.exists(datum_dir):
            return [0.0] * len(times)
            
        txt_files = glob.glob(os.path.join(datum_dir, "*.txt"))
        target_file = None
        for f in txt_files:
            try:
                with open(f, 'r') as file:
                    for line in file:
                        if line.startswith('# USACE Code'):
                            code = line.split(':')[1].strip()
                            if code == usace_code:
                                target_file = f
                                break
            except:
                pass
            if target_file:
                break
                
        if not target_file:
            from tkinter import messagebox
            messagebox.showwarning("Datum Warning", f"No NAVD88 datum adjustment record found for {station_key} (USACE Code: {usace_code}). Assuming raw values are in NAVD88.")
            return [0.0] * len(times)
            
        lines = []
        try:
            with open(target_file, 'r') as f:
                for line in f:
                    if not line.startswith('#') and line.strip():
                        lines.append(line.strip().split('|'))
        except Exception as e:
            print(f"Error reading datum file for {station_key}: {e}")
            return [0.0] * len(times)
            
        if not lines:
            return [0.0] * len(times)
            
        df = pd.DataFrame(lines, columns=['cal_datum', 'target_datum', 'factor_ft', 'start_date', 'end_date', 'target_epoch', 'notes'])
        
        # Filter for NAVD88 and GAGE DATUM
        df = df[df['target_datum'].str.contains('NAVD88', na=False)].copy()
        df = df[df['cal_datum'].str.contains('GAGE DATUM', na=False, case=False)].copy()
        
        if df.empty:
            return [0.0] * len(times)
            
        df['factor_ft'] = pd.to_numeric(df['factor_ft'], errors='coerce').fillna(0.0)
        df['start_date'] = pd.to_datetime(df['start_date'], errors='coerce')
        
        # Handle empty end dates (open-ended)
        df['end_date'] = df['end_date'].replace('', pd.Timestamp.max)
        df['end_date'] = pd.to_datetime(df['end_date'], errors='coerce')
        
        df = df.dropna(subset=['start_date'])
        
        # Filter out < 2 days
        df = df[(df['end_date'] - df['start_date']).dt.days >= 2]
        
        df['target_epoch'] = df['target_epoch'].replace('', '0')
        df['target_epoch'] = pd.to_numeric(df['target_epoch'], errors='coerce').fillna(0)
        
        df = df.sort_values(['start_date', 'target_epoch'], ascending=[True, False])
        
        # Apply to times array
        factors = []
        for t in times:
            t_pd = pd.Timestamp(t)
            matching = df[(df['start_date'] <= t_pd) & (df['end_date'] > t_pd)]
            if not matching.empty:
                factors.append(float(matching.iloc[0]['factor_ft']))
            else:
                factors.append(0.0)
                
        return factors

    def fetch_raw_observed_data(self, station_key, data_type, start_dt, end_dt):
        """Downloads raw values from API without applying offsets or unit conversions."""
        station = OBS_STATIONS.get(station_key)
        if not station:
            raise ValueError(f"Station {station_key} not defined")
            
        times, values = [], []
        
        if data_type == "stage":
            # 1. Try USACE RiverGages first (since CWMS is offline/sluggish)
            rivergages_site_map = {
                "southwest_pass": "01670",
                "head_of_passes": "01545",
                "venice": "01480",
                "empire": "01440",
                "carrollton": "01300",
                "reserve": "01260",
                "tarbert_landing": "01100"
            }
            rivergages_site = rivergages_site_map.get(station_key)
            if rivergages_site:
                base_url = "https://rivergages.mvr.usace.army.mil/watercontrol/webservices/rest/webserviceWaterML.cfc"
                params = {
                    'method': 'RGWML',
                    'meth': 'GetValues',
                    'site': rivergages_site,
                    'location': rivergages_site,
                    'variable': 'HG',
                    'beginDate': start_dt.strftime('%Y-%m-%dT%H:%M'),
                    'endDate': end_dt.strftime('%Y-%m-%dT%H:%M'),
                    'authtoken': 'RiverGages',
                    'authToken': 'RiverGages',
                }
                try:
                    import xml.etree.ElementTree as ET
                    resp = requests.get(base_url, params=params, timeout=5)
                    if resp.status_code == 200:
                        root = ET.fromstring(resp.text)
                        for elem in root.iter():
                            if 'dateTime' in elem.attrib and elem.text is not None:
                                try:
                                    val = float(elem.text)
                                    dt = pd.Timestamp(elem.attrib['dateTime']).to_pydatetime().replace(tzinfo=None)
                                    times.append(dt)
                                    values.append(val)
                                except (ValueError, TypeError):
                                    continue
                        if values:
                            combined = sorted(zip(times, values))
                            times, values = zip(*combined)
                            
                            # Apply dynamic NAVD88 adjustments
                            usace_code = rivergages_site_map.get(station_key)
                            if usace_code:
                                factors = self._get_datum_adjustment_series(station_key, usace_code, times)
                                values = [v + f for v, f in zip(values, factors)]
                                
                            return list(times), list(values), "ft", "ft"
                except Exception:
                    pass

            # 2. Try USACE CWMS (with short timeout)
            cwms_ts_id = station.get("cwms_ts_id")
            office = station.get("cwms_office", "MVN")
            if cwms_ts_id:
                url = "https://cwms-data.usace.army.mil/cwms-data/timeseries"
                params = {
                    "name": cwms_ts_id,
                    "office": office,
                    "begin": start_dt.strftime("%Y-%m-%dT%H:%M:%S"),
                    "end": end_dt.strftime("%Y-%m-%dT%H:%M:%S")
                }
                try:
                    resp = requests.get(url, params=params, headers={"Accept": "application/json;version=2"}, timeout=3)
                    if resp.status_code == 200:
                        data = resp.json()
                        raw_vals = data.get("values", [])
                        if raw_vals:
                            for row in raw_vals:
                                if len(row) >= 2 and row[1] is not None:
                                    ts_ms, val_raw = row[0], row[1]
                                    dt = datetime.datetime.fromtimestamp(ts_ms / 1000.0, tz=datetime.timezone.utc).replace(tzinfo=None)
                                    times.append(dt)
                                    values.append(val_raw)
                            usace_code = rivergages_site_map.get(station_key)
                            if usace_code:
                                factors = self._get_datum_adjustment_series(station_key, usace_code, times)
                                values = [v + f for v, f in zip(values, factors)]
                                
                            return list(times), list(values), "m (labeled by CWMS, values typically feet)", "ft"
                except Exception:
                    pass
                    
            # 3. Try NOAA CO-OPS
            coops_id = station.get("coops_id")
            if coops_id:
                url = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
                params = {
                    "begin_date": start_dt.strftime("%Y%m%d"),
                    "end_date": end_dt.strftime("%Y%m%d"),
                    "station": coops_id,
                    "product": "water_level",
                    "datum": "STND",
                    "units": "metric",
                    "time_zone": "gmt",
                    "format": "json"
                }
                try:
                    resp = requests.get(url, params=params, timeout=10)
                    if resp.status_code == 200:
                        data = resp.json()
                        if "data" in data:
                            for row in data["data"]:
                                t_str = row.get("t")
                                v_str = row.get("v")
                                if t_str and v_str:
                                    dt = datetime.datetime.strptime(t_str, "%Y-%m-%d %H:%M")
                                    times.append(dt)
                                    values.append(float(v_str))
                            return times, values, "m", "m"
                except Exception:
                    pass
                    
            # 4. Try USGS NWIS (if usgs_id is defined)
            usgs_id = station.get("usgs_id")
            if usgs_id:
                url = "https://waterservices.usgs.gov/nwis/dv/"
                params = {
                    "format": "json",
                    "sites": usgs_id,
                    "startDT": start_dt.strftime("%Y-%m-%d"),
                    "endDT": end_dt.strftime("%Y-%m-%d"),
                    "parameterCd": "00065",
                    "siteStatus": "all"
                }
                try:
                    resp = requests.get(url, params=params, timeout=10)
                    if resp.status_code == 200:
                        data = resp.json()
                        ts_list = data.get("value", {}).get("timeSeries", [])
                        if ts_list:
                            rows = ts_list[0].get("values", [{}])[0].get("value", [])
                            for row in rows:
                                raw = row.get("value")
                                dt_str = row.get("dateTime")
                                if raw is not None and float(raw) > -999999 and dt_str:
                                    dt = pd.Timestamp(dt_str).to_pydatetime().replace(tzinfo=None)
                                    values.append(float(raw))
                                    times.append(dt)
                            if values:
                                return times, values, "ft", "ft"
                except Exception:
                    pass
                    
            # 5. Last resort: NWS NWPS API (observed last 30 days)
            nwps_id = station.get("nwps_id")
            if nwps_id:
                url = f"https://api.water.noaa.gov/nwps/v1/gauges/{nwps_id}/stageflow"
                try:
                    resp = requests.get(url, timeout=10)
                    if resp.status_code == 200:
                        data = resp.json()
                        observed = data.get("observed", {}).get("data", [])
                        if observed:
                            for row in observed:
                                t_str = row.get("validTime")
                                v_val = row.get("primary")
                                if t_str and v_val is not None and v_val > -999:
                                    dt = pd.Timestamp(t_str).to_pydatetime().replace(tzinfo=None)
                                    if start_dt <= dt <= end_dt:
                                        times.append(dt)
                                        values.append(float(v_val))
                            if values:
                                combined = sorted(zip(times, values))
                                times, values = zip(*combined)
                                return list(times), list(values), "ft", "ft"
                except Exception:
                    pass
                    
        elif data_type == "flow":
            # Tarbert Landing Flow
            if station_key == "tarbert_landing":
                cwms_flow_ts_id = station.get("cwms_flow_ts_id")
                office = station.get("cwms_office", "MVN")
                url = "https://cwms-data.usace.army.mil/cwms-data/timeseries"
                params = {
                    "name": cwms_flow_ts_id,
                    "office": office,
                    "begin": start_dt.strftime("%Y-%m-%dT%H:%M:%S"),
                    "end": end_dt.strftime("%Y-%m-%dT%H:%M:%S")
                }
                try:
                    resp = requests.get(url, params=params, headers={"Accept": "application/json;version=2"}, timeout=3)
                    if resp.status_code == 200:
                        data = resp.json()
                        raw_vals = data.get("values", [])
                        for row in raw_vals:
                            if len(row) >= 2 and row[1] is not None:
                                ts_ms, val_raw = row[0], row[1]
                                dt = datetime.datetime.fromtimestamp(ts_ms / 1000.0, tz=datetime.timezone.utc).replace(tzinfo=None)
                                times.append(dt)
                                values.append(val_raw)
                        return times, values, "cms (labeled by CWMS, values typically cfs)", "ft3/s"
                except Exception:
                    pass
                    
            # Belle Chasse Flow
            if station_key == "belle_chasse":
                usgs_id = station.get("usgs_id")
                if usgs_id:
                    url = "https://waterservices.usgs.gov/nwis/dv/"
                    params = {
                        "format": "json",
                        "sites": usgs_id,
                        "startDT": start_dt.strftime("%Y-%m-%d"),
                        "endDT": end_dt.strftime("%Y-%m-%d"),
                        "parameterCd": "00060",
                        "siteStatus": "all"
                    }
                    try:
                        resp = requests.get(url, params=params, timeout=10)
                        if resp.status_code == 200:
                            data = resp.json()
                            ts_list = data.get("value", {}).get("timeSeries", [])
                            if ts_list:
                                rows = ts_list[0].get("values", [{}])[0].get("value", [])
                                for row in rows:
                                    raw = row.get("value")
                                    dt_str = row.get("dateTime")
                                    if raw is not None and float(raw) > -999999 and dt_str:
                                        dt = pd.Timestamp(dt_str).to_pydatetime().replace(tzinfo=None)
                                        values.append(float(raw))
                                        times.append(dt)
                                if values:
                                    return times, values, "cfs", "ft3/s"
                    except Exception:
                        pass
                        
        raise RuntimeError(f"Failed to fetch raw {data_type} data for {station_key} from all sources.")

    def clean_observed_data(self, times, raw_values, data_type):
        """
        Cleans the observed data:
        - Removes extreme outliers (using 3*IQR).
        - Fills gaps up to 1 week.
        - If stage data with tidal signal, superimposes mean tidal signal in gaps.
        """
        if not times or len(times) < 10:
            return times, raw_values
            
        df = pd.DataFrame({"time": times, "value": raw_values}).set_index("time")
        df = df[~df.index.duplicated(keep='first')]
        
        q1 = df["value"].quantile(0.25)
        q3 = df["value"].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 3 * iqr
        upper_bound = q3 + 3 * iqr
        
        df.loc[(df["value"] < lower_bound) | (df["value"] > upper_bound) | (df["value"] < -99), "value"] = np.nan
        
        freq = df.index.to_series().diff().median()
        if pd.isna(freq) or freq.total_seconds() == 0:
            freq = pd.Timedelta("1H")
            
        full_idx = pd.date_range(df.index.min(), df.index.max(), freq=freq)
        df = df.reindex(full_idx)
        
        limit_n = int(pd.Timedelta("7 days") / freq)
        if limit_n < 1:
            limit_n = 1
            
        trend = df["value"].rolling(window=pd.Timedelta("3 days"), min_periods=1, center=True).mean()
        detrended = df["value"] - trend
        filled_values = df["value"].copy()
        
        if data_type == "stage" and detrended.std() > 0.05:
            trend_filled = trend.interpolate(method="time", limit=limit_n)
            t_hours = (df.index - df.index[0]).total_seconds() / 3600.0
            valid = detrended.notna()
            
            if valid.sum() > 24:
                t_val = t_hours[valid]
                y_val = detrended[valid]
                
                omega_M2 = 2 * np.pi / 12.4206
                omega_K1 = 2 * np.pi / 23.9345
                
                X = np.column_stack([
                    np.cos(omega_M2 * t_val), np.sin(omega_M2 * t_val),
                    np.cos(omega_K1 * t_val), np.sin(omega_K1 * t_val)
                ])
                coeffs, _, _, _ = np.linalg.lstsq(X, y_val, rcond=None)
                
                X_all = np.column_stack([
                    np.cos(omega_M2 * t_hours), np.sin(omega_M2 * t_hours),
                    np.cos(omega_K1 * t_hours), np.sin(omega_K1 * t_hours)
                ])
                tide_recon = X_all.dot(coeffs)
                
                is_gap = filled_values.isna() & trend_filled.notna()
                filled_values.loc[is_gap] = trend_filled[is_gap] + tide_recon[is_gap]
        
        filled_values = filled_values.interpolate(method="time", limit=limit_n)
        final_df = filled_values.dropna()
        
        return list(final_df.index), list(final_df.values)

    def process_raw_observed_data(self, data_type, times, raw_values, physical_unit, selected_units, offset_val):
        """Converts raw downloaded values and applies offset based on selected units and display units."""
        # Determine target units
        if data_type == "stage":
            target_units = "ft" if selected_units == "Imperial" else "m"
            if target_units == "ft":
                offset_target = offset_val if self.use_imperial_units else offset_val * 3.28084
            else:
                offset_target = offset_val / 3.28084 if self.use_imperial_units else offset_val
        else:
            target_units = "ft3/s" if selected_units == "Imperial" else "m3/s"
            offset_target = 0.0

        values = []
        for val_raw in raw_values:
            if target_units in ["ft", "ft3/s"]:
                # Convert raw meters to feet/cfs if needed
                if physical_unit == "m":
                    val_converted = val_raw * 3.28084
                elif physical_unit == "m3/s":
                    val_converted = val_raw * 35.3146667
                else:
                    val_converted = val_raw
            else:
                # Convert raw feet to meters/cms if needed
                if physical_unit == "ft":
                    val_converted = val_raw * 0.3048
                elif physical_unit == "ft3/s":
                    val_converted = val_raw * 0.02831684659
                else:
                    val_converted = val_raw
                    
            values.append(val_converted + offset_target)
            
        return values, target_units

    def fetch_observed_data_api(self, station_key, data_type, start_dt, end_dt, offset_val=0.0):
        """Unified downloader wrapper that replicates fetch_observed_data_api signature for tests."""
        times, raw_values, api_reported_units, physical_unit = self.fetch_raw_observed_data(station_key, data_type, start_dt, end_dt)
        return self.process_raw_observed_data(data_type, times, raw_values, physical_unit, self.import_units, offset_val)

    def build_plot_area(self):
        """Construct the embedded Matplotlib plotting frame."""
        self.fig, self.ax = plt.subplots(figsize=(8, 6))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill=tk.BOTH, expand=True)

        self.toolbar_frame = tk.Frame(self.plot_frame, bg=PANEL_COLOR, height=40)
        self.toolbar_frame.pack(fill=tk.X, side=tk.BOTTOM)
        
        self.toolbar = DarkThemeNavigationToolbar(self.canvas, self.toolbar_frame)
        self.toolbar.update()

        # Style initial empty axis
        self.ax.set_facecolor(PANEL_COLOR)
        self.ax.tick_params(colors=TEXT_COLOR, labelsize=9)
        self.ax.set_xlabel("Date/Time", color=TEXT_COLOR)
        self.ax.set_ylabel("Value", color=TEXT_COLOR)
        self.ax.set_title("No Data Loaded", color=TEXT_MUTED, fontsize=12, fontweight="bold", pad=15)
        for spine in self.ax.spines.values():
            spine.set_edgecolor(PANEL_BORDER)
        self.ax.grid(True, color="#475569", linewidth=0.5, linestyle="--", alpha=0.5)
        self.fig.tight_layout()
        self.canvas.draw()

    # ─────────────────────────────────────────────────────────────────────────────
    # BUTTON STYLING FACTORIES
    # ─────────────────────────────────────────────────────────────────────────────

    def make_button(self, parent, text, command, bg_color=ACCENT_COLOR):
        btn = tk.Button(parent, text=text, command=command, bg=bg_color, fg=TEXT_COLOR,
                        activebackground="#0284c7", activeforeground=TEXT_COLOR,
                        relief=tk.FLAT, bd=0, font=("Arial", 9, "bold"), cursor="hand2", padx=8, pady=5)
        btn.bind("<Enter>", lambda e: btn.config(bg="#38bdf8" if bg_color == ACCENT_COLOR else "#334155"))
        btn.bind("<Leave>", lambda e: btn.config(bg=bg_color))
        return btn

    def make_green_button(self, parent, text, command):
        btn = tk.Button(parent, text=text, command=command, bg=ACCENT_GREEN, fg=TEXT_COLOR,
                        activebackground="#059669", activeforeground=TEXT_COLOR,
                        relief=tk.FLAT, bd=0, font=("Arial", 8, "bold"), cursor="hand2", padx=6, pady=4)
        btn.bind("<Enter>", lambda e: btn.config(bg="#34d399"))
        btn.bind("<Leave>", lambda e: btn.config(bg=ACCENT_GREEN))
        return btn

    def make_dark_button(self, parent, text, command):
        btn = tk.Button(parent, text=text, command=command, bg="#334155", fg=TEXT_COLOR,
                        activebackground="#475569", activeforeground=TEXT_COLOR,
                        relief=tk.FLAT, bd=0, font=("Arial", 9, "bold"), cursor="hand2", padx=8, pady=5)
        btn.bind("<Enter>", lambda e: btn.config(bg="#475569"))
        btn.bind("<Leave>", lambda e: btn.config(bg="#334155"))
        return btn

    # ─────────────────────────────────────────────────────────────────────────────
    # FILE LOADER & SELECTION HANDLERS
    # ─────────────────────────────────────────────────────────────────────────────

    def browse_history_file(self):
        file_path = filedialog.askopenfilename(
            title="Select Delft3D FM History File (*his.nc)",
            filetypes=[("NetCDF history files", "*his.nc"), ("NetCDF files", "*.nc"), ("All files", "*")]
        )
        if file_path:
            # Check if it's already in combobox, if not add it
            vals = list(self.quick_load_cb["values"])
            if file_path not in vals:
                vals.append(file_path)
                self.quick_load_cb.config(values=vals)
            self.quick_load_cb.set(file_path)
            self.load_history_file(file_path)

    def load_history_file(self, file_path):
        """Open dataset, extract metadata and populate GUI lists."""
        if self.current_ds:
            try:
                self.current_ds.close()
            except Exception:
                pass

        self.current_file_path = file_path
        short_name = os.path.basename(file_path)
        if len(short_name) > 30:
            short_name = short_name[:27] + "..."
        self.file_label.config(text=short_name)
        self.file_tooltip.text = file_path

        try:
            self.current_ds = nc.Dataset(file_path, "r")
            self.station_names = get_station_names(self.current_ds)
            self.cross_section_names = get_cross_section_names(self.current_ds)

            # Discover time dependent variables
            self.time_dependent_vars = []
            self.var_mapping = {}

            for var_name, var in self.current_ds.variables.items():
                if "time" in var.dimensions and var_name not in ["time", "time_bds", "timestep", "station_name", "station_id", "cross_section_name"]:
                    long_name = getattr(var, "long_name", "")
                    units = getattr(var, "units", "")
                    display = var_name
                    if long_name:
                        display += f" - {long_name}"
                    if units:
                        display += f" ({units})"
                    self.time_dependent_vars.append(display)
                    self.var_mapping[display] = var_name

            # Refresh listbox
            self.var_listbox.delete(0, tk.END)
            for display in sorted(self.time_dependent_vars):
                self.var_listbox.insert(tk.END, display)

            # Pre-select first variable
            if self.time_dependent_vars:
                self.var_listbox.activate(0)
                self.var_listbox.selection_set(0)
                self.on_var_selected(None)

            # Automatically populate date ranges for observed data import in Tab 2
            try:
                time_var = self.current_ds.variables["time"]
                raw_times = nc.num2date(time_var[:], time_var.units, only_use_python_datetimes=True)
                if not isinstance(raw_times, (list, np.ndarray)):
                    raw_times = [raw_times]
                times = []
                for d in raw_times:
                    times.append(datetime.datetime(d.year, d.month, d.day, d.hour, d.minute, d.second))
                self.sim_times = times
                if times:
                    start_str = min(times).strftime("%Y-%m-%d %H:%M")
                    end_str = max(times).strftime("%Y-%m-%d %H:%M")
                    self.obs_start_entry.delete(0, tk.END)
                    self.obs_start_entry.insert(0, start_str)
                    self.obs_end_entry.delete(0, tk.END)
                    self.obs_end_entry.insert(0, end_str)
            except Exception:
                pass

        except Exception as e:
            messagebox.showerror("Error", f"Failed to load history NetCDF:\n{e}")
            self.file_label.config(text="Failed to load file.")
            self.file_tooltip.text = ""

    def on_var_selected(self, event):
        """Update stations/cross-sections lists based on selected variable's dimensions."""
        sel = self.var_listbox.curselection()
        if not sel or not self.current_ds:
            return
        
        display_name = self.var_listbox.get(sel[0])
        var_name = self.var_mapping.get(display_name)
        if not var_name:
            return

        var = self.current_ds.variables[var_name]
        dims = var.dimensions
        station_dim = get_matching_dimension_name(dims, STATION_DIM_NAMES)
        cross_section_dim = get_matching_dimension_name(dims, CROSS_SECTION_DIM_NAMES)

        self.sub_listbox.delete(0, tk.END)
        self.sub_listbox.config(state=tk.NORMAL)

        if station_dim:
            self.sub_label.config(text=f"Select Observation Point ({station_dim}):")
            for s in self.station_names:
                self.sub_listbox.insert(tk.END, s)
            if self.station_names:
                self.sub_listbox.selection_set(0)
                self.sub_listbox.activate(0)
        elif cross_section_dim:
            self.sub_label.config(text=f"Select Cross Section ({cross_section_dim}):")
            for c in self.cross_section_names:
                self.sub_listbox.insert(tk.END, c)
            if self.cross_section_names:
                self.sub_listbox.selection_set(0)
                self.sub_listbox.activate(0)
        else:
            self.sub_label.config(text="Global variable (no subfield needed)")
            self.sub_listbox.insert(tk.END, "Global (Entire domain)")
            self.sub_listbox.selection_set(0)
            self.sub_listbox.config(state=tk.DISABLED)

    # ─────────────────────────────────────────────────────────────────────────────
    # OVERLAY PLOT REGISTRATION
    # ─────────────────────────────────────────────────────────────────────────────

    def get_next_overlay_color(self):
        """Rotate through the curated color palette for new overlays."""
        color = COLOR_CYCLE[self.overlay_color_idx % len(COLOR_CYCLE)]
        self.overlay_color_idx += 1
        return color

    def add_overlay(self, overlay_dict):
        """Add overlay series to state and refresh overlay list UI."""
        self.overlays.append(overlay_dict)
        self.update_overlay_list()

    def toggle_unit_system(self):
        """Toggle between raw SI display and converted imperial display units."""
        self.use_imperial_units = not self.use_imperial_units
        self.unit_toggle_btn.config(text="Show SI Units" if self.use_imperial_units else "Show Imperial Units")
        
        # Update offset unit label in Observed Gages tab
        try:
            unit_text = "feet" if self.use_imperial_units else "meters"
            self.offset_unit_lbl.config(text=f"offset in {unit_text}")
        except Exception:
            pass

        if self.current_ds:
            self.plot_data()

    def toggle_x_axis_log(self):
        """Toggle logarithmic scaling for the x-axis."""
        self.x_axis_log = not self.x_axis_log
        self.x_log_btn.config(text="X Axis: Log" if self.x_axis_log else "X Axis: Linear")
        if self.current_ds:
            self.plot_data()

    def toggle_y_axis_log(self):
        """Toggle logarithmic scaling for the y-axis."""
        self.y_axis_log = not self.y_axis_log
        self.y_log_btn.config(text="Y Axis: Log" if self.y_axis_log else "Y Axis: Linear")
        if self.current_ds:
            self.plot_data()

    def get_current_series_selection(self):
        """Resolve the currently selected main history file series and extract its data."""
        if not self.current_ds:
            messagebox.showerror("Error", "No Delft3D history file loaded!")
            return None

        sel = self.var_listbox.curselection()
        if not sel:
            messagebox.showwarning("Warning", "Please select a variable first!")
            return None

        display_name = self.var_listbox.get(sel[0])
        var_name = self.var_mapping.get(display_name)
        if not var_name:
            return None

        var = self.current_ds.variables[var_name]
        dims = var.dimensions
        station_dim = get_matching_dimension_name(dims, STATION_DIM_NAMES)
        cross_section_dim = get_matching_dimension_name(dims, CROSS_SECTION_DIM_NAMES)

        subfield_idx = None
        subfield_name = ""
        spatial_dim_name = None

        if station_dim:
            spatial_dim_name = station_dim
            sub_sel = self.sub_listbox.curselection()
            if not sub_sel:
                messagebox.showwarning("Warning", "Please select an observation point/station!")
                return None
            subfield_idx = sub_sel[0]
            subfield_name = self.station_names[subfield_idx]
        elif cross_section_dim:
            spatial_dim_name = cross_section_dim
            sub_sel = self.sub_listbox.curselection()
            if not sub_sel:
                messagebox.showwarning("Warning", "Please select an observation cross-section!")
                return None
            subfield_idx = sub_sel[0]
            subfield_name = self.cross_section_names[subfield_idx]

        time_var = self.current_ds.variables["time"]
        try:
            raw_times = nc.num2date(time_var[:], time_var.units, only_use_python_datetimes=True)
            if not isinstance(raw_times, (list, np.ndarray)):
                raw_times = [raw_times]
            times = []
            for d in raw_times:
                times.append(datetime.datetime(d.year, d.month, d.day, d.hour, d.minute, d.second))
        except Exception as e:
            messagebox.showerror("Error", f"Failed to parse time indices: {e}")
            return None

        try:
            if spatial_dim_name:
                sp_dim_idx = dims.index(spatial_dim_name)
                slices = [slice(None)] * len(dims)
                slices[sp_dim_idx] = subfield_idx
                for idx, dim in enumerate(dims):
                    if dim != "time" and dim != spatial_dim_name:
                        slices[idx] = 0
                y_data = var[tuple(slices)]
            else:
                slices = [slice(None)] * len(dims)
                for idx, dim in enumerate(dims):
                    if dim != "time":
                        slices[idx] = 0
                y_data = var[tuple(slices)]
        except Exception as e:
            messagebox.showerror("Error", f"Failed to extract variable coordinates: {e}")
            return None

        y_data_clean = np.array(y_data, dtype=float)
        y_data_clean[np.abs(y_data_clean - (-999.0)) < 1.0] = np.nan
        y_data_clean[np.abs(y_data_clean - (-999.9)) < 1.0] = np.nan

        label = f"{var_name} ({subfield_name})" if subfield_name else var_name
        return {
            "var_name": var_name,
            "var": var,
            "times": times,
            "raw_values": y_data_clean,
            "units": getattr(var, "units", ""),
            "subfield_name": subfield_name,
            "label": label,
        }

    def pin_current_series(self):
        """Keep the current main plot visible as a recolored pinned series."""
        series = self.get_current_series_selection()
        if not series:
            return

        pin_name = f"Pinned: {series['label']}"
        self.add_overlay({
            "name": pin_name,
            "times": series["times"],
            "raw_values": series["raw_values"],
            "units": series["units"],
            "visible": True,
            "color": self.get_next_overlay_color(),
            "line_style": "-",
            "file_path": self.current_file_path,
            "kind": "pinned",
        })
        self.plot_data()

    def prepare_x_values_for_plot(self, times):
        """Convert x values for the currently selected axis scaling."""
        if self.x_axis_log:
            return mdates.date2num(times)
        return times

    def prepare_y_values_for_plot(self, values):
        """Mask invalid values when plotting on a logarithmic y-axis."""
        arr = np.array(values, dtype=float)
        if self.y_axis_log:
            arr = np.where(arr > 0.0, arr, np.nan)
        return arr

    def build_plot_series(self, current_series):
        """Build the primary and overlay series for plotting."""
        series_items = []
        display_units = ""
        if current_series:
            primary_values, display_units = convert_series_to_display_units(
                current_series["raw_values"], current_series["units"], self.use_imperial_units
            )
            series_items.append({
                "times": current_series["times"],
                "values": primary_values,
                "name": current_series["label"],
                "color": ACCENT_COLOR,
                "line_style": "-",
                "line_width": 2.0,
            })
        else:
            # If no current_series, find the first visible overlay's display units if available
            for ov in self.overlays:
                if ov.get("visible", False):
                    _, display_units = convert_series_to_display_units(
                        [], ov.get("units", ""), self.use_imperial_units
                    )
                    break

        for ov in self.overlays:
            if not ov["visible"]:
                continue
            ov_values = ov.get("raw_values", ov.get("values", []))
            ov_plot_values, _ = convert_series_to_display_units(
                ov_values, ov.get("units", ""), self.use_imperial_units
            )
            series_items.append({
                "times": ov["times"],
                "values": ov_plot_values,
                "name": ov["name"],
                "color": ov["color"],
                "line_style": ov["line_style"],
                "line_width": 1.5,
            })

        return series_items, display_units

    def style_screen_plot(self, ax, ylabel, title):
        """Apply the interactive dark-theme plot styling."""
        ax.set_facecolor(PANEL_COLOR)
        ax.tick_params(colors=TEXT_COLOR, labelsize=9)
        ax.set_ylabel(ylabel, color=TEXT_COLOR, fontsize=10)
        ax.set_xlabel("Date/Time", color=TEXT_COLOR, fontsize=10)
        ax.set_title(title, color=TEXT_COLOR, fontsize=11, fontweight="bold", pad=12)
        for spine in ax.spines.values():
            spine.set_edgecolor(PANEL_BORDER)
        ax.grid(True, color="#475569", linewidth=0.5, linestyle="--", alpha=0.5)
        ax.legend(facecolor=PANEL_COLOR, edgecolor=PANEL_BORDER, labelcolor=TEXT_COLOR, framealpha=0.8, fontsize=9)

    def style_export_plot(self, ax, ylabel, title, layout_config):
        """Apply print-friendly export styling."""
        ax.set_facecolor("white")
        ax.tick_params(colors="black", labelsize=layout_config["tick_fontsize"])
        ax.set_ylabel(ylabel, color="black", fontsize=layout_config["axis_label_fontsize"])
        ax.set_xlabel("Date/Time", color="black", fontsize=layout_config["axis_label_fontsize"])
        ax.set_title(title, color="black", fontsize=layout_config["title_fontsize"], fontweight="bold", pad=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("black")
        ax.grid(True, color="#cbd5e1", linewidth=0.6, linestyle="--", alpha=0.8)
        legend = ax.legend(facecolor="white", edgecolor="#94a3b8", framealpha=1.0, fontsize=layout_config["legend_fontsize"])
        for txt in legend.get_texts():
            txt.set_color("black")

    def apply_axis_scaling(self, ax):
        """Apply current x/y axis scale settings to an axis."""
        ax.set_xscale("log" if self.x_axis_log else "linear")
        ax.set_yscale("log" if self.y_axis_log else "linear")

    def render_plot_on_axis(self, ax, current_series, export_layout=None):
        """Render the current selection and overlays onto a target Matplotlib axis."""
        series_items, display_units = self.build_plot_series(current_series)

        ax.clear()
        self.apply_axis_scaling(ax)

        for series in series_items:
            x_vals = self.prepare_x_values_for_plot(series["times"])
            y_vals = self.prepare_y_values_for_plot(series["values"])
            
            ls = series["line_style"]
            marker = None
            if "o" in ls:
                marker = "o"
                ls = ls.replace("o", "")
            if not ls:
                ls = "None"
                
            ax.plot(
                x_vals,
                y_vals,
                color=series["color"],
                linestyle=ls,
                marker=marker,
                label=series["name"],
                linewidth=series["line_width"],
            )

        if current_series:
            var_name = current_series["var_name"]
            subfield_name = current_series["subfield_name"]
            ylabel = f"{var_name}"
            title = f"Variable: {var_name}"
            if subfield_name:
                title += f" at {subfield_name}"
        else:
            ylabel = "Value"
            title = "Boundary Condition / Overlay Plot"

        if display_units:
            ylabel += f" ({display_units})"

        title += " [Imperial]" if self.use_imperial_units else " [SI]"
        if self.x_axis_log or self.y_axis_log:
            scale_flags = []
            if self.x_axis_log:
                scale_flags.append("X Log")
            if self.y_axis_log:
                scale_flags.append("Y Log")
            title += f" [{' / '.join(scale_flags)}]"

        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d\n%H:%M"))

        if export_layout is None:
            self.style_screen_plot(ax, ylabel, title)
        else:
            self.style_export_plot(ax, ylabel, title, export_layout)

    def prompt_export_layout(self):
        """Ask the user whether to save a small or large print-oriented JPG."""
        dialog = tk.Toplevel(self.root)
        dialog.title("JPG Export Size")
        dialog.geometry("460x260")
        dialog.configure(bg=BG_COLOR)
        dialog.grab_set()
        dialog.transient(self.root)

        tk.Label(dialog, text="Choose JPG Export Size", fg=TEXT_COLOR, bg=BG_COLOR, font=("Arial", 11, "bold")).pack(anchor=tk.W, padx=20, pady=(20, 8))
        tk.Label(dialog, text="300 dpi export with print-oriented sizing and fonts.", fg=TEXT_MUTED, bg=BG_COLOR, justify=tk.LEFT).pack(anchor=tk.W, padx=20, pady=(0, 12))

        selected = tk.StringVar(value="small")
        for key in ("small", "large"):
            cfg = EXPORT_LAYOUTS[key]
            text = f"{cfg['label']} - {cfg['description']}"
            tk.Radiobutton(
                dialog,
                text=text,
                variable=selected,
                value=key,
                bg=BG_COLOR,
                fg=TEXT_COLOR,
                selectcolor=PANEL_COLOR,
                activebackground=BG_COLOR,
                activeforeground=TEXT_COLOR,
                anchor=tk.W,
                justify=tk.LEFT,
                font=("Arial", 9),
            ).pack(fill=tk.X, padx=20, pady=4)

        result = {"value": None}

        def on_confirm():
            result["value"] = selected.get()
            dialog.destroy()

        def on_cancel():
            dialog.destroy()

        ctrl_frame = tk.Frame(dialog, bg=BG_COLOR)
        ctrl_frame.pack(fill=tk.X, side=tk.BOTTOM, padx=20, pady=20)
        self.make_button(ctrl_frame, "Continue", on_confirm).pack(side=tk.RIGHT)
        self.make_dark_button(ctrl_frame, "Cancel", on_cancel).pack(side=tk.RIGHT, padx=10)
        dialog.protocol("WM_DELETE_WINDOW", on_cancel)

        self.root.wait_window(dialog)
        return result["value"]

    def save_timeseries_as_csv(self):
        """Export all visible time series (active + pinned/overlay) to a CSV file.

        Each series becomes one column.  Column headers include the series name
        and unit.  The first column is "Datetime (UTC)".  All series are
        reindexed onto the union of their actual time-stamps using linear time
        interpolation so that the output table is rectangular.
        """
        all_series = self._get_all_named_series()
        if not all_series:
            messagebox.showwarning("No Data", "No active series or overlays to export.")
            return

        # ── Build union hourly time grid spanning all series ──────────────────
        all_times = []
        series_frames = []
        for s in all_series:
            ts = pd.Series(
                np.array(s["values"], dtype=float),
                index=pd.DatetimeIndex(s["times"]),
                name=s["name"],
            ).sort_index()
            # Drop duplicate timestamps (keep first)
            ts = ts[~ts.index.duplicated(keep="first")]
            series_frames.append((s, ts))
            all_times.append(ts.index)

        union_idx = all_times[0]
        for idx in all_times[1:]:
            union_idx = union_idx.union(idx)
        union_idx = union_idx.sort_values()

        # ── Reindex each series onto union grid with time interpolation ────────
        col_data = {"Datetime (UTC)": union_idx.to_pydatetime()}
        for s, ts in series_frames:
            unit = s.get("units", "")
            col_name = f"{s['name']} [{unit}]" if unit else s["name"]
            # Ensure col name is unique if duplicated
            base = col_name
            n = 1
            while col_name in col_data:
                col_name = f"{base} ({n})"
                n += 1
            reindexed = (
                ts.reindex(ts.index.union(union_idx))
                  .interpolate(method="time")
                  .reindex(union_idx)
            )
            col_data[col_name] = reindexed.values

        df = pd.DataFrame(col_data)

        # ── Ask user for save path ────────────────────────────────────────────
        initial_dir = (
            os.path.dirname(self.current_file_path)
            if self.current_file_path
            else os.getcwd()
        )
        default_name = "timeseries_export.csv"
        file_path = filedialog.asksaveasfilename(
            title="Save Time Series as CSV",
            defaultextension=".csv",
            filetypes=[("CSV file", "*.csv")],
            initialdir=initial_dir,
            initialfile=default_name,
        )
        if not file_path:
            return

        try:
            df.to_csv(file_path, index=False, date_format="%Y-%m-%d %H:%M:%S")
            messagebox.showinfo(
                "CSV Saved",
                f"Exported {len(all_series)} series ({len(df):,} rows) to:\n{file_path}",
            )
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save CSV:\n{e}")

    def save_plot_as_jpg(self):
        """Export the current plot as a clean 300 dpi JPG using a print layout."""
        current_series = None
        if self.current_ds:
            current_series = self.get_current_series_selection()
            
        if not current_series and not any(ov.get("visible", False) for ov in self.overlays):
            messagebox.showwarning("Warning", "No active series or overlays to save.")
            return

        layout_key = self.prompt_export_layout()
        if not layout_key:
            return

        layout_config = EXPORT_LAYOUTS[layout_key]
        lbl = current_series['label'] if current_series else 'OverlayPlot'
        default_name = sanitize_file_stem(f"{lbl}_{layout_key}") + ".jpg"
        initial_dir = os.path.dirname(self.current_file_path) if self.current_file_path else os.getcwd()
        file_path = filedialog.asksaveasfilename(
            title="Save Plot as JPG",
            defaultextension=".jpg",
            filetypes=[("JPEG image", "*.jpg")],
            initialdir=initial_dir,
            initialfile=default_name,
        )
        if not file_path:
            return

        export_fig, export_ax = plt.subplots(figsize=layout_config["figsize"], dpi=300)
        try:
            self.render_plot_on_axis(export_ax, current_series, export_layout=layout_config)
            export_fig.tight_layout()
            export_fig.savefig(file_path, dpi=300, bbox_inches="tight", facecolor="white", edgecolor="white", format="jpg")
            messagebox.showinfo("Plot Saved", f"Saved JPG plot:\n{file_path}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save JPG plot:\n{e}")
        finally:
            plt.close(export_fig)

    def update_overlay_list(self):
        """Re-render the items in the scrollable overlay sidebar."""
        for widget in self.overlay_list_inner.winfo_children():
            widget.destroy()

        if not self.overlays:
            tk.Label(self.overlay_list_inner, text="No pinned or overlay series loaded.", fg=TEXT_MUTED, bg=PANEL_COLOR, font=("Arial", 9, "italic")).pack(anchor=tk.W, padx=5, pady=5)
            return

        for idx, ov in enumerate(self.overlays):
            item_frame = tk.Frame(self.overlay_list_inner, bg=PANEL_COLOR)
            item_frame.pack(fill=tk.X, pady=2, anchor=tk.W)

            # Colored line indicator
            color_lbl = tk.Label(item_frame, text=" █ ", fg=ov["color"], bg=PANEL_COLOR, font=("Arial", 11, "bold"))
            color_lbl.pack(side=tk.LEFT)

            var_active = tk.BooleanVar(value=ov["visible"])

            # Scope closure callback
            def make_toggle_cb(o=ov, var=var_active):
                o["visible"] = var.get()
                self.plot_data()

            chk = tk.Checkbutton(
                item_frame, text=ov["name"], variable=var_active, command=make_toggle_cb,
                bg=PANEL_COLOR, fg=TEXT_COLOR, selectcolor=PANEL_COLOR,
                activebackground=PANEL_COLOR, activeforeground=TEXT_COLOR,
                font=("Arial", 8), anchor=tk.W, justify=tk.LEFT, bd=0
            )
            chk.pack(side=tk.LEFT, fill=tk.X, expand=True)

            # Delete button
            def make_delete_cb(i=idx):
                self.overlays.pop(i)
                self.update_overlay_list()
                self.plot_data()

            del_btn = tk.Button(
                item_frame, text="✕", command=make_delete_cb,
                bg=PANEL_COLOR, fg=ACCENT_RED, activebackground=PANEL_COLOR, activeforeground=ACCENT_RED,
                relief=tk.FLAT, bd=0, font=("Arial", 8, "bold"), padx=5, cursor="hand2"
            )
            del_btn.pack(side=tk.RIGHT, padx=(5, 2))

    # ─────────────────────────────────────────────────────────────────────────────
    # GENERATE PLOT
    # ─────────────────────────────────────────────────────────────────────────────

    def plot_data(self):
        """Extract dataset variables, draw on canvas with dark background styling."""
        current_series = None
        if self.current_ds:
            current_series = self.get_current_series_selection()
            
        if not current_series and not any(ov.get("visible", False) for ov in self.overlays):
            return
        self.render_plot_on_axis(self.ax, current_series)
        self.fig.tight_layout()
        self.canvas.draw()

    # ─────────────────────────────────────────────────────────────────────────────
    # MODAL DIALOG: DELFT3D NETCDF OVERLAY
    # ─────────────────────────────────────────────────────────────────────────────

    def open_nc_overlay_dialog(self):
        """Open sub-window configuration dialog for another Delft3D FM NetCDF file."""
        if not self.current_file_path:
            messagebox.showwarning("Warning", "Please load a main NetCDF file first!")
            return

        file_path = filedialog.askopenfilename(
            title="Select Delft3D FM History Overlay File (*his.nc)",
            filetypes=[("NetCDF history files", "*his.nc"), ("NetCDF files", "*.nc"), ("All files", "*")],
            initialdir=os.path.dirname(self.current_file_path)
        )
        if not file_path:
            return

        try:
            overlay_ds = nc.Dataset(file_path, "r")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to open NetCDF history overlay:\n{e}")
            return

        # Modal setup
        dialog = tk.Toplevel(self.root)
        dialog.title("Configure NetCDF Comparison Run")
        dialog.geometry("480x580")
        dialog.configure(bg=BG_COLOR)
        dialog.grab_set()

        # Variable combobox list
        tk.Label(dialog, text="Select Variable to Compare:", fg=TEXT_COLOR, bg=BG_COLOR, font=("Arial", 10, "bold")).pack(anchor=tk.W, padx=20, pady=(20, 5))
        
        ov_vars = []
        ov_mapping = {}
        for k, v in overlay_ds.variables.items():
            if "time" in v.dimensions and k not in ["time", "time_bds", "timestep", "station_name", "station_id", "cross_section_name"]:
                long_name = getattr(v, "long_name", "")
                units = getattr(v, "units", "")
                display = k
                if long_name:
                    display += f" - {long_name}"
                if units:
                    display += f" ({units})"
                ov_vars.append(display)
                ov_mapping[display] = k

        var_str = tk.StringVar()
        var_cb = ttk.Combobox(dialog, textvariable=var_str, values=sorted(ov_vars), width=50, state="readonly")
        var_cb.pack(fill=tk.X, padx=20, pady=5)

        # Observation points frame
        obs_frame = tk.LabelFrame(dialog, text="Select Observation Point / Cross-section", fg=TEXT_COLOR, bg=BG_COLOR, padx=10, pady=10, bd=1, relief=tk.SOLID)
        obs_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=15)

        sub_listbox = tk.Listbox(obs_frame, bg=PANEL_COLOR, fg=TEXT_COLOR, selectbackground=ACCENT_COLOR, borderwidth=0, exportselection=False)
        sub_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        sub_scroll = tk.Scrollbar(obs_frame, orient=tk.VERTICAL, command=sub_listbox.yview)
        sub_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        sub_listbox.config(yscrollcommand=sub_scroll.set)

        ov_stations = get_station_names(overlay_ds)
        ov_cross_sections = get_cross_section_names(overlay_ds)

        def on_var_changed(*args):
            sel_display = var_str.get()
            if not sel_display:
                return
            actual_name = ov_mapping[sel_display]
            var_obj = overlay_ds.variables[actual_name]
            dims = var_obj.dimensions
            station_dim = get_matching_dimension_name(dims, STATION_DIM_NAMES)
            cross_section_dim = get_matching_dimension_name(dims, CROSS_SECTION_DIM_NAMES)

            sub_listbox.delete(0, tk.END)
            if station_dim:
                for s in ov_stations:
                    sub_listbox.insert(tk.END, s)
                if ov_stations:
                    sub_listbox.selection_set(0)
                obs_frame.config(text=f"Select Observation Point ({station_dim})")
            elif cross_section_dim:
                for c in ov_cross_sections:
                    sub_listbox.insert(tk.END, c)
                if ov_cross_sections:
                    sub_listbox.selection_set(0)
                obs_frame.config(text=f"Select Observation Cross-section ({cross_section_dim})")
            else:
                sub_listbox.insert(tk.END, "Global (no subfields)")
                sub_listbox.selection_set(0)
                obs_frame.config(text="Global Time Series (Domain-level)")

        var_str.trace_add("write", on_var_changed)

        # Pre-select matching variable if loaded
        current_sel = self.var_listbox.curselection()
        if current_sel:
            curr_display = self.var_listbox.get(current_sel[0])
            curr_actual = self.var_mapping[curr_display]
            for v_disp in ov_vars:
                if ov_mapping[v_disp] == curr_actual:
                    var_cb.set(v_disp)
                    break
        elif ov_vars:
            var_cb.current(0)

        # Legend Entry name
        tk.Label(dialog, text="Custom Legend Name:", fg=TEXT_COLOR, bg=BG_COLOR).pack(anchor=tk.W, padx=20, pady=(5, 2))
        lbl_entry = tk.Entry(dialog, bg=PANEL_COLOR, fg=TEXT_COLOR, insertbackground=TEXT_COLOR, bd=1, relief=tk.SOLID, font=("Arial", 9))
        lbl_entry.pack(fill=tk.X, padx=20, pady=5)

        def on_update_default_label(*args):
            sel_display = var_str.get()
            if not sel_display:
                return
            act = ov_mapping[sel_display]
            fname = os.path.basename(file_path)
            lbl_entry.delete(0, tk.END)
            lbl_entry.insert(0, f"{act} from {fname}")

        var_str.trace_add("write", on_update_default_label)
        on_update_default_label()

        # Dialog control buttons
        ctrl_frame = tk.Frame(dialog, bg=BG_COLOR)
        ctrl_frame.pack(fill=tk.X, side=tk.BOTTOM, pady=20, padx=20)

        def on_close():
            overlay_ds.close()
            dialog.destroy()

        def on_submit():
            sel_display = var_str.get()
            if not sel_display:
                return
            actual_name = ov_mapping[sel_display]
            var_obj = overlay_ds.variables[actual_name]
            dims = var_obj.dimensions
            station_dim = get_matching_dimension_name(dims, STATION_DIM_NAMES)
            cross_section_dim = get_matching_dimension_name(dims, CROSS_SECTION_DIM_NAMES)

            sub_idx = None
            sub_name = ""
            spatial_dim_name = None

            if station_dim:
                spatial_dim_name = station_dim
                sel_idx = sub_listbox.curselection()
                if not sel_idx:
                    messagebox.showwarning("Warning", "Select station!")
                    return
                sub_idx = sel_idx[0]
                sub_name = ov_stations[sub_idx]
            elif cross_section_dim:
                spatial_dim_name = cross_section_dim
                sel_idx = sub_listbox.curselection()
                if not sel_idx:
                    messagebox.showwarning("Warning", "Select cross-section!")
                    return
                sub_idx = sel_idx[0]
                sub_name = ov_cross_sections[sub_idx]

            try:
                t_var = overlay_ds.variables["time"]
                raw_times = nc.num2date(t_var[:], t_var.units, only_use_python_datetimes=True)
                if not isinstance(raw_times, (list, np.ndarray)):
                    raw_times = [raw_times]
                times = []
                for d in raw_times:
                    times.append(datetime.datetime(d.year, d.month, d.day, d.hour, d.minute, d.second))

                if spatial_dim_name:
                    sp_dim_idx = dims.index(spatial_dim_name)
                    slices = [slice(None)] * len(dims)
                    slices[sp_dim_idx] = sub_idx
                    for idx, dim in enumerate(dims):
                        if dim != "time" and dim != spatial_dim_name:
                            slices[idx] = 0
                    y_data = var_obj[tuple(slices)]
                else:
                    slices = [slice(None)] * len(dims)
                    for idx, dim in enumerate(dims):
                        if dim != "time":
                            slices[idx] = 0
                    y_data = var_obj[tuple(slices)]

                y_data_clean = np.array(y_data, dtype=float)
                y_data_clean[np.abs(y_data_clean - (-999.0)) < 1.0] = np.nan
                y_data_clean[np.abs(y_data_clean - (-999.9)) < 1.0] = np.nan

                # Overlay registration
                color = self.get_next_overlay_color()
                leg_lbl = lbl_entry.get().strip()
                if not leg_lbl:
                    leg_lbl = f"{actual_name} ({sub_name})" if sub_name else actual_name

                self.add_overlay({
                    "name": leg_lbl,
                    "times": times,
                    "raw_values": y_data_clean,
                    "units": getattr(var_obj, "units", ""),
                    "visible": True,
                    "color": color,
                    "line_style": "--",  # Dashed line for other simulations
                    "file_path": file_path
                })
                
                on_close()
                self.plot_data()
            except Exception as e:
                messagebox.showerror("Error", f"Failed loading slice: {e}")

        self.make_button(ctrl_frame, "Load Overlay", on_submit).pack(side=tk.RIGHT)
        self.make_dark_button(ctrl_frame, "Cancel", on_close).pack(side=tk.RIGHT, padx=10)
        dialog.protocol("WM_DELETE_WINDOW", on_close)

    # ─────────────────────────────────────────────────────────────────────────────
    # MODAL DIALOG: OBSERVATIONAL CSV OVERLAY
    # ─────────────────────────────────────────────────────────────────────────────

    def open_csv_overlay_dialog(self):
        """Open sub-window configuration dialog for an observational CSV file."""
        initial_dir = os.path.dirname(self.current_file_path) if self.current_file_path else None
        
        # Fallback to parent directory Observational_data if it exists
        if initial_dir:
            cand = os.path.abspath(os.path.join(initial_dir, "..", "..", "Observational_data"))
            if os.path.exists(cand):
                initial_dir = cand

        file_path = filedialog.askopenfilename(
            title="Select Observational CSV File (*.csv)",
            filetypes=[("CSV observational files", "*.csv"), ("All files", "*")],
            initialdir=initial_dir
        )
        if not file_path:
            return

        try:
            headers = read_csv_columns(file_path)
        except Exception as e:
            messagebox.showerror("Error", f"Failed reading CSV structure: {e}")
            return

        if not headers:
            messagebox.showerror("Error", "CSV file contains no rows/columns!")
            return

        # Modal Setup
        dialog = tk.Toplevel(self.root)
        dialog.title("Configure CSV Observational Data")
        dialog.geometry("480x560")
        dialog.configure(bg=BG_COLOR)
        dialog.grab_set()

        # Date/Time selector
        tk.Label(dialog, text="Select Date/Time Column:", fg=TEXT_COLOR, bg=BG_COLOR, font=("Arial", 10, "bold")).pack(anchor=tk.W, padx=20, pady=(20, 5))
        time_var = tk.StringVar()
        time_cb = ttk.Combobox(dialog, textvariable=time_var, values=headers, width=50, state="readonly")
        time_cb.pack(fill=tk.X, padx=20, pady=5)

        # Auto-match date/time column names
        dt_keywords = ["date", "time", "datetime", "timestamp", "date_time", "mdu_time"]
        for idx, h in enumerate(headers):
            if any(key in h.lower() for key in dt_keywords):
                time_cb.current(idx)
                break
        else:
            time_cb.current(0)

        # Value column selector
        tk.Label(dialog, text="Select Value/Data Column:", fg=TEXT_COLOR, bg=BG_COLOR, font=("Arial", 10, "bold")).pack(anchor=tk.W, padx=20, pady=(15, 5))
        val_var = tk.StringVar()
        val_cb = ttk.Combobox(dialog, textvariable=val_var, values=headers, width=50, state="readonly")
        val_cb.pack(fill=tk.X, padx=20, pady=5)
        if len(headers) > 1:
            val_cb.current(1)
        else:
            val_cb.current(0)

        # Conversions, scales, offset Frame
        math_frame = tk.LabelFrame(dialog, text="Units Adjustment", fg=TEXT_COLOR, bg=BG_COLOR, font=("Arial", 9, "bold"), padx=10, pady=10, bd=1, relief=tk.SOLID)
        math_frame.pack(fill=tk.X, padx=20, pady=15)

        tk.Label(math_frame, text="Scale Multiplier:", fg=TEXT_COLOR, bg=BG_COLOR).grid(row=0, column=0, sticky=tk.W, pady=5)
        scale_entry = tk.Entry(math_frame, bg=PANEL_COLOR, fg=TEXT_COLOR, insertbackground=TEXT_COLOR, width=12, bd=1, relief=tk.SOLID)
        scale_entry.insert(0, "1.0")
        scale_entry.grid(row=0, column=1, sticky=tk.W, padx=(5, 15), pady=5)

        tk.Label(math_frame, text="Additive Offset:", fg=TEXT_COLOR, bg=BG_COLOR).grid(row=0, column=2, sticky=tk.W, pady=5)
        offset_entry = tk.Entry(math_frame, bg=PANEL_COLOR, fg=TEXT_COLOR, insertbackground=TEXT_COLOR, width=12, bd=1, relief=tk.SOLID)
        offset_entry.insert(0, "0.0")
        offset_entry.grid(row=0, column=3, sticky=tk.W, padx=5, pady=5)

        help_txt = (
            "Conversion hints:\n"
            "  • cfs (cubic feet/sec) to cms (m³/s): Multiply by 0.0283168\n"
            "  • cms (m³/s) to cfs (cubic feet/sec): Multiply by 35.3147\n"
            "  • Elevation datum shifts: Apply Additive Offset (in meters)"
        )
        tk.Label(math_frame, text=help_txt, fg=TEXT_MUTED, bg=BG_COLOR, justify=tk.LEFT, font=("Arial", 8)).grid(row=1, column=0, columnspan=4, sticky=tk.W, pady=(5, 0))

        # Legend Name Label
        tk.Label(dialog, text="Custom Legend Name:", fg=TEXT_COLOR, bg=BG_COLOR).pack(anchor=tk.W, padx=20, pady=(5, 2))
        lbl_entry = tk.Entry(dialog, bg=PANEL_COLOR, fg=TEXT_COLOR, insertbackground=TEXT_COLOR, bd=1, relief=tk.SOLID, font=("Arial", 9))
        lbl_entry.pack(fill=tk.X, padx=20, pady=5)

        def on_val_column_changed(*args):
            vcol = val_var.get()
            fname = os.path.basename(file_path)
            lbl_entry.delete(0, tk.END)
            lbl_entry.insert(0, f"Observed {vcol} ({fname})")

        val_var.trace_add("write", on_val_column_changed)
        on_val_column_changed()

        # Dialog Buttons
        ctrl_frame = tk.Frame(dialog, bg=BG_COLOR)
        ctrl_frame.pack(fill=tk.X, side=tk.BOTTOM, pady=20, padx=20)

        def on_submit():
            t_col_name = time_var.get()
            v_col_name = val_var.get()
            if not t_col_name or not v_col_name:
                messagebox.showwarning("Warning", "Select columns first!")
                return

            t_idx = headers.index(t_col_name)
            v_idx = headers.index(v_col_name)

            try:
                scale = float(scale_entry.get().strip())
                offset = float(offset_entry.get().strip())
            except ValueError:
                messagebox.showerror("Error", "Scale and Offset factors must be numeric values.")
                return

            try:
                times, values, skipped = load_csv_data(
                    file_path, t_idx, v_idx, has_header=True, scale=scale, offset=offset
                )
                if not times:
                    messagebox.showerror("Error", "Failed parsing CSV data values. No valid lines matched format.")
                    return

                # Add to app state overlays
                color = self.get_next_overlay_color()
                legend_name = lbl_entry.get().strip()
                if not legend_name:
                    legend_name = f"Observed {v_col_name}"

                self.add_overlay({
                    "name": legend_name,
                    "times": times,
                    "raw_values": values,
                    "units": "",
                    "visible": True,
                    "color": color,
                    "line_style": "o:",  # dotted with circle markers
                    "file_path": file_path
                })

                if skipped > 0:
                    messagebox.showinfo("CSV Overlay Loaded", f"Successfully loaded {len(times)} rows.\nSkipped {skipped} rows (unparseable dates/empty values).")
                else:
                    messagebox.showinfo("CSV Overlay Loaded", f"Successfully loaded {len(times)} rows.")

                dialog.destroy()
                self.plot_data()

            except Exception as e:
                messagebox.showerror("Error", f"Failed loading CSV file overlay:\n{e}")

        self.make_button(ctrl_frame, "Load Overlay", on_submit).pack(side=tk.RIGHT)
        self.make_dark_button(ctrl_frame, "Cancel", dialog.destroy).pack(side=tk.RIGHT, padx=10)

    def get_simulation_ref_date(self):
        """Retrieve reference date from loaded NetCDF file if available."""
        if self.current_ds and "time" in self.current_ds.variables:
            try:
                time_var = self.current_ds.variables["time"]
                units_str = getattr(time_var, "units", "")
                if " since " in units_str.lower():
                    ref_str = units_str.lower().split(" since ")[1].strip()
                    return pd.to_datetime(ref_str).to_pydatetime().replace(tzinfo=None)
            except Exception:
                pass
        return datetime.datetime(2001, 1, 1)

    def open_bc_dialog(self):
        """Open file dialog to choose a BC file and display interactive configuration window."""
        file_path = filedialog.askopenfilename(
            title="Select Delft3D FM Boundary Condition File (*.bc)",
            filetypes=[("Boundary condition files", "*.bc"), ("All files", "*")]
        )
        if not file_path:
            return
            
        try:
            default_ref = self.get_simulation_ref_date()
            boundaries = parse_bc_file_with_ref(file_path, default_ref)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to parse boundary condition file:\n{e}")
            return
            
        if not boundaries:
            messagebox.showerror("Error", "No valid time series boundary conditions (dischargebnd or waterlevelbnd) found in this file.")
            return
            
        # Create dialog window
        dialog = tk.Toplevel(self.root)
        dialog.title("Configure Boundary Condition Plot")
        dialog.geometry("500x520")
        dialog.configure(bg=BG_COLOR)
        dialog.grab_set()
        dialog.transient(self.root)
        
        # Header Info
        hdr = tk.Frame(dialog, bg=PANEL_COLOR, bd=1, relief=tk.SOLID, padx=10, pady=10)
        hdr.pack(fill=tk.X, padx=15, pady=(15, 10))
        tk.Label(hdr, text=f"File: {os.path.basename(file_path)}", fg=TEXT_COLOR, bg=PANEL_COLOR, font=("Arial", 10, "bold")).pack(anchor=tk.W)
        
        # Boundary Selector
        tk.Label(dialog, text="Select Boundary:", fg=TEXT_COLOR, bg=BG_COLOR, font=("Arial", 9, "bold")).pack(anchor=tk.W, padx=15, pady=(5, 2))
        boundary_names = sorted(list(boundaries.keys()))
        boundary_var = tk.StringVar(value=boundary_names[0])
        boundary_cb = ttk.Combobox(dialog, textvariable=boundary_var, values=boundary_names, state="readonly", width=50)
        boundary_cb.pack(fill=tk.X, padx=15, pady=5)
        
        # Info label for boundary quantity/type
        info_lbl = tk.Label(dialog, text="", fg=ACCENT_COLOR, bg=BG_COLOR, font=("Arial", 9, "italic"))
        info_lbl.pack(anchor=tk.W, padx=15, pady=(2, 5))
        
        # Nodes listbox frame
        nodes_frame = tk.LabelFrame(dialog, text="Select Node(s)", fg=TEXT_COLOR, bg=BG_COLOR, padx=10, pady=10, bd=1, relief=tk.SOLID)
        nodes_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)
        
        node_listbox = tk.Listbox(nodes_frame, bg=PANEL_COLOR, fg=TEXT_COLOR, selectbackground=ACCENT_COLOR, borderwidth=0, exportselection=False)
        node_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        node_scroll = tk.Scrollbar(nodes_frame, orient=tk.VERTICAL, command=node_listbox.yview)
        node_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        node_listbox.config(yscrollcommand=node_scroll.set)
        
        def update_nodes(*args):
            b_name = boundary_var.get()
            if not b_name or b_name not in boundaries:
                return
            
            node_listbox.delete(0, tk.END)
            nodes_dict = boundaries[b_name]
            node_names = sorted(list(nodes_dict.keys()))
            
            for n in node_names:
                node_listbox.insert(tk.END, n)
                
            # Check quantity of first node to configure selectmode
            if node_names:
                first_node_info = nodes_dict[node_names[0]]
                qty = first_node_info["quantity"].lower()
                unit = first_node_info["unit"]
                
                if qty == "waterlevelbnd":
                    node_listbox.config(selectmode=tk.EXTENDED)
                    info_lbl.config(text=f"Type: Water Level (Multi-select enabled) | Unit: {unit}")
                    nodes_frame.config(text="Select Node(s) - Hold Ctrl/Shift to multi-select")
                else:
                    node_listbox.config(selectmode=tk.SINGLE)
                    info_lbl.config(text=f"Type: Flow Discharge (Single select only) | Unit: {unit}")
                    nodes_frame.config(text="Select Node")
                    
                node_listbox.selection_set(0)
                node_listbox.activate(0)
                
        boundary_cb.bind("<<ComboboxSelected>>", update_nodes)
        update_nodes() # initial population
        
        # Legend Name Label
        tk.Label(dialog, text="Custom Legend Name Prefix:", fg=TEXT_COLOR, bg=BG_COLOR).pack(anchor=tk.W, padx=15, pady=(5, 2))
        lbl_entry = tk.Entry(dialog, bg=PANEL_COLOR, fg=TEXT_COLOR, insertbackground=TEXT_COLOR, bd=1, relief=tk.SOLID, font=("Arial", 9))
        lbl_entry.pack(fill=tk.X, padx=15, pady=5)
        lbl_entry.insert(0, "BC: ")
        
        # Dialog buttons
        ctrl_frame = tk.Frame(dialog, bg=BG_COLOR)
        ctrl_frame.pack(fill=tk.X, side=tk.BOTTOM, pady=15, padx=15)
        
        def on_submit():
            b_name = boundary_var.get()
            selected_indices = node_listbox.curselection()
            if not b_name or not selected_indices:
                messagebox.showwarning("Warning", "Select at least one boundary and node!", parent=dialog)
                return
                
            # Check if main dataset has plotted data for range filtering
            current_series = None
            if self.current_ds:
                try:
                    current_series = self.get_current_series_selection()
                except Exception:
                    pass
            has_plotted_data = current_series is not None and len(current_series.get("times", [])) > 0
            
            min_time = None
            max_time = None
            if has_plotted_data:
                times_ref = current_series["times"]
                min_time = min(times_ref)
                max_time = max(times_ref)
                
            prefix = lbl_entry.get().strip()
            
            nodes_dict = boundaries[b_name]
            node_names = sorted(list(nodes_dict.keys()))
            
            success_count = 0
            for idx in selected_indices:
                node_name = node_names[idx]
                node_data = nodes_dict[node_name]
                
                times = node_data["times"]
                values = node_data["values"]
                qty = node_data["quantity"]
                unit = node_data["unit"]
                full_name = node_data["full_name"]
                
                # Time range filtering
                if has_plotted_data:
                    filtered_times = []
                    filtered_values = []
                    for t, v in zip(times, values):
                        if min_time <= t <= max_time:
                            filtered_times.append(t)
                            filtered_values.append(v)
                    
                    if not filtered_times:
                        # Warning about no overlap for this specific node
                        messagebox.showwarning(
                            "No Overlap",
                            f"Node {full_name} has no data within the current plotted range ({min_time} to {max_time}).",
                            parent=dialog
                        )
                        continue
                    plot_times = filtered_times
                    plot_values = filtered_values
                else:
                    plot_times = times
                    plot_values = values
                    
                # Add as overlay
                color = self.get_next_overlay_color()
                
                # Determine display name
                display_name = f"{prefix}{full_name}" if prefix else full_name
                
                self.add_overlay({
                    "name": display_name,
                    "times": plot_times,
                    "raw_values": plot_values,
                    "units": unit,
                    "visible": True,
                    "color": color,
                    "line_style": "--",  # dashed line for boundary condition
                    "file_path": file_path,
                    "kind": "boundary_condition"
                })
                success_count += 1
                
            if success_count > 0:
                dialog.destroy()
                self.plot_data()
                
        self.make_button(ctrl_frame, "Plot", on_submit).pack(side=tk.RIGHT)
        self.make_dark_button(ctrl_frame, "Cancel", dialog.destroy).pack(side=tk.RIGHT, padx=10)

    def _fetch_profile_rivergages(self, start_dt, end_dt):
        """
        Fetch observed stage data for Carrollton, Alliance, Empire, Venice, and SW Pass East Jetty.
        """
        import xml.etree.ElementTree as ET

        gages_api_config = {
            "Carrollton": {"site": "01300", "station_key": "carrollton"},
            "Alliance": {"site": "01390", "station_key": "alliance"},
            "Empire": {"site": "01440", "station_key": "empire"},
            "Venice": {"site": "01480", "station_key": "venice"},
            "SW Pass East Jetty": {"site": "01670", "station_key": "southwest_pass"}
        }
        
        obs_data = {}
        base_url = "https://rivergages.mvr.usace.army.mil/watercontrol/webservices/rest/webserviceWaterML.cfc"
        
        start_str = start_dt.strftime('%Y-%m-%dT%H:%M')
        end_str = end_dt.strftime('%Y-%m-%dT%H:%M')
        
        for name, cfg in gages_api_config.items():
            params = {
                'method': 'RGWML',
                'meth': 'GetValues',
                'site': cfg["site"],
                'location': cfg["site"],
                'variable': 'HG',
                'beginDate': start_str,
                'endDate': end_str,
                'authtoken': 'RiverGages',
                'authToken': 'RiverGages',
            }
            try:
                resp = requests.get(base_url, params=params, timeout=12)
                if resp.status_code == 200:
                    root = ET.fromstring(resp.text)
                    rows = []
                    for elem in root.iter():
                        if 'dateTime' in elem.attrib and elem.text is not None:
                            try:
                                val = float(elem.text)
                                rows.append([elem.attrib['dateTime'], val])
                            except (ValueError, TypeError):
                                continue
                    if rows:
                        df = pd.DataFrame(rows, columns=['DateTime', 'Stage_raw_ft'])
                        df['DateTime'] = pd.to_datetime(df['DateTime'])
                        
                        # Apply dynamic NAVD88 adjustments
                        times_list = df['DateTime'].tolist()
                        factors = self._get_datum_adjustment_series(cfg.get("station_key", ""), cfg["site"], times_list)
                        df['Stage_ft_NAVD88'] = df['Stage_raw_ft'] + factors
                        # Convert to meters if self.use_imperial_units is False
                        if not self.use_imperial_units:
                            df['Value'] = df['Stage_ft_NAVD88'] / 3.28084
                        else:
                            df['Value'] = df['Stage_ft_NAVD88']
                        
                        df['DateTime'] = df['DateTime'].dt.floor('h')
                        series = df.groupby('DateTime')['Value'].mean()
                        obs_data[name] = series
            except Exception as e:
                print(f"Error fetching observed stage for {name}: {e}")
                
        return obs_data

    def open_lmr_profile_tool(self):
        """
        Interactive tool: plot the longitudinal surface water profile for the
        loaded model results and the observed profile extrapolated from gage stages.
        """
        if not self.current_ds:
            messagebox.showwarning("Warning", "Please load a Delft3D history file first!")
            return

        try:
            if not hasattr(self, "sim_times") or not self.sim_times:
                # Try to populate from history file
                try:
                    time_var = self.current_ds.variables["time"]
                    raw_times = nc.num2date(time_var[:], time_var.units, only_use_python_datetimes=True)
                    if not isinstance(raw_times, (list, np.ndarray)):
                        raw_times = [raw_times]
                    self.sim_times = [datetime.datetime(d.year, d.month, d.day, d.hour, d.minute, d.second) for d in raw_times]
                except Exception as e:
                    messagebox.showerror("Error", f"Failed to parse time indices from history file: {e}")
                    return

            if "waterlevel" not in self.current_ds.variables:
                messagebox.showerror("Error", "Variable 'waterlevel' not found in history file.")
                return

            # Station mapping to look up in NetCDF
            station_configs = {
                "Carrollton": (["carrollton", "carrolton"], 102.8),
                "Alliance": (["alliance"], 62.0),
                "Empire": (["empire"], 29.5),
                "Venice": (["venice"], 10.5),
                "SW Pass East Jetty": (["southwest pass east jetty", "southwest_pass", "southwest pass jetty", "sw pass east jetty", "swpass"], -20.0)
            }
            
            station_names = self.station_names or []
            cross_section_names = self.cross_section_names or []

            active_stations = []
            for name, (aliases, mile) in station_configs.items():
                found_idx = None
                for idx, s_name in enumerate(station_names):
                    if any(alias in s_name.lower() for alias in aliases):
                        found_idx = idx
                        break
                if found_idx is not None:
                    active_stations.append({
                        "name": name,
                        "mile": mile,
                        "idx": found_idx
                    })
                    
            if not active_stations:
                messagebox.showerror("Error", "No compatible stage stations found in the history file.")
                return
                
            # Sort active stations from upstream to downstream (mile high to low)
            active_stations.sort(key=lambda s: s["mile"], reverse=True)

            # Cache variables for plotting speed
            wl_var = self.current_ds.variables["waterlevel"]
            wl_dims = wl_var.dimensions
            wl_time_idx = wl_dims.index("time") if "time" in wl_dims else 0
            wl_data = wl_var[:]
            
            # Search for Carrollton station index to do min/max/median jumps
            car_idx_for_jump = None
            for idx, stat in enumerate(active_stations):
                if "carrollton" in stat["name"].lower() or "carrolton" in stat["name"].lower():
                    car_idx_for_jump = stat["idx"]
                    break
            if car_idx_for_jump is None and active_stations:
                car_idx_for_jump = active_stations[0]["idx"]

            # Search for a cross-section near Carrollton for discharge display
            car_xs_idx = None
            for name in ["carrollton", "carrolton", "carrollton xs", "carrolton xs"]:
                for idx, csn in enumerate(cross_section_names):
                    if name in csn.lower():
                        car_xs_idx = idx
                        break
                if car_xs_idx is not None:
                    break
            # Fallback to Baton Rouge, Belle Chasse or first cross-section
            if car_xs_idx is None:
                for name in ["baton rouge", "batonrouge", "belle chasse", "bellechasse"]:
                    for idx, csn in enumerate(cross_section_names):
                        if name in csn.lower():
                            car_xs_idx = idx
                            break
                    if car_xs_idx is not None:
                        break
            if car_xs_idx is None and cross_section_names:
                car_xs_idx = 0

            q_data = None
            q_time_idx = 0
            if "cross_section_discharge" in self.current_ds.variables:
                q_var = self.current_ds.variables["cross_section_discharge"]
                q_dims = q_var.dimensions
                q_time_idx = q_dims.index("time") if "time" in q_dims else 0
                q_data = q_var[:]

            # Tool UI Setup
            profile_win = tk.Toplevel(self.root)
            profile_win.title("Lower Mississippi River Longitudinal Profile Tool")
            profile_win.geometry("1000x750")
            profile_win.configure(bg=BG_COLOR)
            profile_win.transient(self.root)

            # State tracking inside the window session
            self.current_tidx = 0
            self.averaging_mode = tk.StringVar(value="instant")
            self.profile_obs_status = tk.StringVar(value="Observed Data: Downloading USACE RiverGages...")
            profile_obs = {}

            # Info Frame (Top)
            info_frame = tk.Frame(profile_win, bg=PANEL_COLOR, bd=1, relief=tk.SOLID, padx=15, pady=10)
            
            tk.Label(
                info_frame,
                text="Model source: Automatically loaded from active Delft3D history NetCDF file stations.",
                fg=TEXT_MUTED, bg=PANEL_COLOR, font=("Arial", 8, "italic")
            ).pack(anchor=tk.W, pady=(0, 4))

            time_lbl = tk.Label(info_frame, text="Time: ---", fg=ACCENT_COLOR, bg=PANEL_COLOR, font=("Arial", 11, "bold"))
            time_lbl.pack(anchor=tk.W)

            q_lbl = tk.Label(info_frame, text="Carrollton Discharge: ---", fg=TEXT_COLOR, bg=PANEL_COLOR, font=("Arial", 9))
            q_lbl.pack(anchor=tk.W, pady=(2, 0))

            status_lbl = tk.Label(info_frame, textvariable=self.profile_obs_status, fg=ACCENT_ORANGE, bg=PANEL_COLOR, font=("Arial", 9, "bold"))
            status_lbl.pack(anchor=tk.W, pady=(2, 0))

            step_lbl = tk.Label(info_frame, text="Step: ---", fg=TEXT_MUTED, bg=PANEL_COLOR, font=("Arial", 8))
            step_lbl.pack(anchor=tk.W)

            # Controls Frame (Bottom controls panel)
            ctrl_frame = tk.Frame(profile_win, bg=BG_COLOR)

            # Toolbar Frame (For matplotlib navigation toolbar)
            toolbar_frame = tk.Frame(profile_win, bg=PANEL_COLOR, height=35)

            # Canvas Frame (Middle expanding plot area)
            plot_p = tk.Frame(profile_win, bg=PANEL_COLOR, bd=1, relief=tk.SOLID)

            from matplotlib.figure import Figure
            fig = Figure(figsize=(9, 5))
            ax = fig.add_subplot(111)
            canvas = FigureCanvasTkAgg(fig, master=plot_p)
            canvas_widget = canvas.get_tk_widget()
            canvas_widget.pack(fill=tk.BOTH, expand=True)

            # Instantiate Toolbar
            toolbar = DarkThemeNavigationToolbar(canvas, toolbar_frame)
            toolbar.update()
            toolbar.config(background=PANEL_COLOR)

            # Call PACK in the correct layout order
            info_frame.pack(fill=tk.X, padx=15, pady=(15, 5))
            ctrl_frame.pack(fill=tk.X, side=tk.BOTTOM, pady=15, padx=15)
            toolbar_frame.pack(fill=tk.X, side=tk.BOTTOM, padx=15, pady=(0, 5))
            plot_p.pack(fill=tk.BOTH, expand=True, padx=15, pady=5)

            def update_profile_plot():
                t_idx = self.current_tidx
                t_current = self.sim_times[t_idx]
                
                # Determine averaging window
                mode = self.averaging_mode.get()
                if mode == "1day":
                    half_window = datetime.timedelta(hours=12)
                    mode_str = "1-Day Average"
                elif mode == "1week":
                    half_window = datetime.timedelta(days=3.5)
                    mode_str = "1-Week Average"
                else:
                    half_window = None
                    mode_str = "Instantaneous"
                    
                if half_window is not None:
                    t_start = t_current - half_window
                    t_end = t_current + half_window
                    valid_indices = [i for i, dt in enumerate(self.sim_times) if t_start <= dt <= t_end]
                else:
                    valid_indices = [t_idx]
                    
                # Collect modeled values
                miles = []
                model_values = []
                station_labels = []
                
                for stat in active_stations:
                    miles.append(stat["mile"])
                    
                    if wl_time_idx == 0:
                        wl_slice = wl_data[valid_indices, stat["idx"]]
                    else:
                        wl_slice = wl_data[stat["idx"], valid_indices]
                        
                    val = np.nanmean(wl_slice)
                    if self.use_imperial_units:
                        val_converted = val * 3.28084
                    else:
                        val_converted = val
                    model_values.append(val_converted)
                    station_labels.append(stat["name"])
                    
                # Collect observed values
                obs_values = []
                for stat in active_stations:
                    name = stat["name"]
                    if name in profile_obs:
                        vals = [profile_obs[name].get(self.sim_times[i], np.nan) for i in valid_indices]
                        mean_val = np.nanmean(vals) if any(np.isnan(vals) == False) else np.nan
                        obs_values.append(mean_val)
                    else:
                        obs_values.append(np.nan)
                        
                ax.clear()
                fig.patch.set_facecolor(BG_COLOR)
                ax.set_facecolor(PANEL_COLOR)
                ax.tick_params(colors=TEXT_COLOR, labelsize=9)
                ax.grid(True, color="#475569", linewidth=0.5, linestyle="--", alpha=0.5)
                
                unit_str = "ft NAVD88" if self.use_imperial_units else "m NAVD88"
                
                # Plot model profile
                ax.plot(miles, model_values, color=ACCENT_COLOR, linestyle="-", marker="o", linewidth=2.0, label="Modeled")
                
                # Plot observed profile
                valid_obs_idx = [i for i, v in enumerate(obs_values) if not np.isnan(v)]
                if valid_obs_idx:
                    obs_miles = [miles[i] for i in valid_obs_idx]
                    obs_vals_clean = [obs_values[i] for i in valid_obs_idx]
                    ax.plot(obs_miles, obs_vals_clean, color=ACCENT_RED, linestyle="--", marker="s", linewidth=1.5, label="Observed (Extrapolated)")
                    
                # Annotate gages
                for i, stat in enumerate(active_stations):
                    y_val = model_values[i]
                    ax.annotate(stat["name"], (stat["mile"], y_val), textcoords="offset points", xytext=(0,10), ha='center', color=TEXT_COLOR, fontsize=8, fontweight="bold")
                    
                ax.set_xlabel("River Mile (Above Head of Passes)", color=TEXT_COLOR, fontsize=10)
                ax.set_ylabel(f"Water Surface Elevation ({unit_str})", color=TEXT_COLOR, fontsize=10)
                ax.set_xlim(110, -25)
                
                # Calculate and display Carrollton discharge
                q_str = "N/A"
                if q_data is not None and car_xs_idx is not None:
                    if q_time_idx == 0:
                        q_slice = q_data[valid_indices, car_xs_idx]
                    else:
                        q_slice = q_data[car_xs_idx, valid_indices]
                    q_val = np.nanmean(q_slice)
                    if self.use_imperial_units:
                        q_val_disp = abs(q_val) * 35.3146667
                        q_str = f"{q_val_disp:,.0f} cfs"
                    else:
                        q_val_disp = abs(q_val)
                        q_str = f"{q_val_disp:,.1f} m³/s"
                        
                title_text = f"LMR Profile: Carrollton to SW Pass\nTime: {t_current.strftime('%Y-%m-%d %H:%M:%S')} | Mode: {mode_str}\nCarrollton Discharge: {q_str}"
                ax.set_title(title_text, color=TEXT_COLOR, fontsize=11, fontweight="bold", pad=12)
                ax.legend(facecolor=PANEL_COLOR, edgecolor=PANEL_BORDER, labelcolor=TEXT_COLOR, framealpha=0.8, fontsize=9)
                
                for spine in ax.spines.values():
                    spine.set_edgecolor(PANEL_BORDER)
                    
                fig.tight_layout()
                canvas.draw()
                
                time_lbl.config(text=f"Time: {t_current.strftime('%Y-%m-%d %H:%M:%S')}")
                q_lbl.config(text=f"Carrollton Discharge: {q_str}")
                step_lbl.config(text=f"Step: {t_idx + 1} / {len(self.sim_times)}")

            # Navigation callbacks
            def on_prev():
                if self.current_tidx > 0:
                    self.current_tidx -= 1
                    update_profile_plot()

            def on_next():
                if self.current_tidx < len(self.sim_times) - 1:
                    self.current_tidx += 1
                    update_profile_plot()

            def on_min():
                if car_idx_for_jump is not None:
                    if wl_time_idx == 0:
                        car_wl = wl_data[:, car_idx_for_jump]
                    else:
                        car_wl = wl_data[car_idx_for_jump, :]
                    self.current_tidx = int(np.nanargmin(car_wl))
                    update_profile_plot()

            def on_max():
                if car_idx_for_jump is not None:
                    if wl_time_idx == 0:
                        car_wl = wl_data[:, car_idx_for_jump]
                    else:
                        car_wl = wl_data[car_idx_for_jump, :]
                    self.current_tidx = int(np.nanargmax(car_wl))
                    update_profile_plot()

            def on_median():
                if car_idx_for_jump is not None:
                    if wl_time_idx == 0:
                        car_wl = wl_data[:, car_idx_for_jump]
                    else:
                        car_wl = wl_data[car_idx_for_jump, :]
                    med_val = np.nanmedian(car_wl)
                    self.current_tidx = int(np.nanargmin(np.abs(car_wl - med_val)))
                    update_profile_plot()

            def on_avg_changed():
                update_profile_plot()

            # Build Navigation Controls
            nav_frame = tk.Frame(ctrl_frame, bg=BG_COLOR)
            nav_frame.pack(side=tk.LEFT, fill=tk.Y)

            self.make_dark_button(nav_frame, " |<< Min ", on_min).pack(side=tk.LEFT, padx=2)
            self.make_button(nav_frame, " <- Back ", on_prev).pack(side=tk.LEFT, padx=2)
            self.make_button(nav_frame, " Forward -> ", on_next).pack(side=tk.LEFT, padx=2)
            self.make_dark_button(nav_frame, " >>| Max ", on_max).pack(side=tk.LEFT, padx=2)
            self.make_dark_button(nav_frame, " Median ", on_median).pack(side=tk.LEFT, padx=2)

            # Averaging Selection Radiobuttons
            avg_frame = tk.LabelFrame(ctrl_frame, text="Averaging Options", fg=TEXT_COLOR, bg=BG_COLOR, padx=10, pady=2, bd=1, relief=tk.SOLID)
            avg_frame.pack(side=tk.LEFT, padx=20)

            tk.Radiobutton(avg_frame, text="Instantaneous", variable=self.averaging_mode, value="instant", command=on_avg_changed, fg=TEXT_COLOR, bg=BG_COLOR, selectcolor=PANEL_COLOR, font=("Arial", 9)).pack(side=tk.LEFT, padx=5)
            tk.Radiobutton(avg_frame, text="1-Day Average", variable=self.averaging_mode, value="1day", command=on_avg_changed, fg=TEXT_COLOR, bg=BG_COLOR, selectcolor=PANEL_COLOR, font=("Arial", 9)).pack(side=tk.LEFT, padx=5)
            tk.Radiobutton(avg_frame, text="1-Week Average", variable=self.averaging_mode, value="1week", command=on_avg_changed, fg=TEXT_COLOR, bg=BG_COLOR, selectcolor=PANEL_COLOR, font=("Arial", 9)).pack(side=tk.LEFT, padx=5)

            self.make_dark_button(ctrl_frame, "Close", profile_win.destroy).pack(side=tk.RIGHT, padx=5)

            # Start background observed data download
            import threading
            start_dt = min(self.sim_times)
            end_dt = max(self.sim_times)

            def bg_download():
                try:
                    obs = self._fetch_profile_rivergages(start_dt, end_dt)
                    def on_success():
                        nonlocal profile_obs
                        profile_obs.update(obs)
                        self.profile_obs_status.set("Observed Data: Loaded from USACE RiverGages")
                        status_lbl.config(fg=ACCENT_GREEN)
                        try:
                            update_profile_plot()
                        except Exception as e:
                            print(f"Error updating plot on obs success: {e}")
                    profile_win.after(0, on_success)
                except Exception as e:
                    def on_fail():
                        self.profile_obs_status.set(f"Observed Data Download Failed: {e}")
                        status_lbl.config(fg=ACCENT_RED)
                    profile_win.after(0, on_fail)

            threading.Thread(target=bg_download, daemon=True).start()

            # Initial Plot
            update_profile_plot()

        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            messagebox.showerror("Error Opening Profile Tool", f"Failed to initialize the profile tool window:\n\n{e}\n\nTraceback:\n{tb}")

# ─────────────────────────────────────────────────────────────────────────────
# PROGRAM START
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    root = tk.Tk()
    app = D3DFMHistoryPlotterApp(root)
    
    # Setup window icons or sizing configurations
    root.minsize(1024, 768)
    
    # Run loop
    root.mainloop()

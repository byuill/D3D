"""
AssignVaribleZlayers.py

Reads partition_zLayers.csv to determine the number of z-layers for each
partitioned Delft3D FM subdomain, then:

  1. Discovers all partitioned .mdu and their referenced _net.nc grid files.
  2. Reads bed elevation (node_z) from each partitioned grid.
  3. Computes equal-thickness z-layer intervals spanning from the domain's
     minimum bed elevation up to a fixed maximum water level (default 3.0 m).
  4. Writes updated [geometry] z-layer parameters (Kmx, DzTop, FloorLevTopLay,
     DzTopUniAboveZ, Layertype, NumTopSig) into each partitioned .mdu file.
  5. Saves a diagnostics figure (.png) showing per-subdomain statistics:
     domain area, 2-D cell count, z-layer count, min/max bed elevation, and
     computed layer interval.

CSV column convention (produced by CreatePolyPartitions.py):
    polygon_id, area, cells_2d, cells_3d
    z_layers = cells_3d / cells_2d for each row

Subdomain ↔ polygon mapping:
    D-Flow FM assigns domain 0 to cells outside all written polygons
    (= last polygon in the CSV, i.e. polygon_id = N-1) and domains 1…N-1 to
    the first N-1 written polygons (polygon_id 0…N-2).
    Subdomain file index ↔ polygon_id:
        subdomain 0000  →  polygon_id = N-1 (the remainder polygon)
        subdomain 0001  →  polygon_id = 0
        subdomain 0002  →  polygon_id = 1
        …
        subdomain NNNN  →  polygon_id = NNNN-1

Usage:  python AssignVaribleZlayers.py
        Two file-dialog prompts will appear (base .mdu, partition CSV).
"""

import os
import re
import sys
import csv
import math
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
import netCDF4 as nc4
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator

# ---------------------------------------------------------------------------
#  Constants
# ---------------------------------------------------------------------------

MAX_WATER_LEVEL = 3.0       # m (elevation) – maximum expected water surface
BED_FILL_THRESHOLD = -900.0  # node_z values below this are fill / no-data


# ---------------------------------------------------------------------------
#  File selection GUI
# ---------------------------------------------------------------------------

def select_inputs():
    """Open dialogs to select the base .mdu and the partition CSV."""
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)

    messagebox.showinfo(
        "Assign Variable Z-Layers",
        "Step 1: Select the BASE (un-partitioned) .mdu file.\n"
        "Step 2: Select the partition_zLayers.csv file.\n\n"
        "The partitioned .mdu files must exist in the same folder as the "
        "base .mdu (e.g. FlowFM_0000.mdu, FlowFM_0001.mdu …).",
        parent=root,
    )

    mdu_path = filedialog.askopenfilename(
        title="Select Base .mdu File",
        filetypes=[("MDU files", "*.mdu"), ("All files", "*.*")],
        parent=root,
    )
    if not mdu_path:
        root.destroy()
        sys.exit("No .mdu file selected.")

    csv_path = filedialog.askopenfilename(
        title="Select partition_zLayers.csv",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        initialdir=os.path.dirname(mdu_path),
        initialfile="partition_zLayers.csv",
        parent=root,
    )
    if not csv_path:
        root.destroy()
        sys.exit("No CSV file selected.")

    root.destroy()
    return mdu_path, csv_path


# ---------------------------------------------------------------------------
#  CSV reader
# ---------------------------------------------------------------------------

def read_partition_csv(csv_path):
    """Return list of dicts with keys polygon_id, area, cells_2d, cells_3d."""
    rows = []
    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                'polygon_id': int(row['polygon_id']),
                'area':       float(row['area']),
                'cells_2d':   int(row['cells_2d']),
                'cells_3d':   int(row['cells_3d']),
            })
    if not rows:
        raise ValueError(f"No data rows found in {csv_path}")
    return rows


def z_layers_from_row(row):
    """Derive z_layers count from a CSV row (cells_3d / cells_2d)."""
    if row['cells_2d'] == 0:
        return 1
    return max(1, round(row['cells_3d'] / row['cells_2d']))


# ---------------------------------------------------------------------------
#  MDU helpers
# ---------------------------------------------------------------------------

def read_mdu_value(mdu_text, key):
    """Return the value for a given key in the MDU text (case-insensitive)."""
    pattern = re.compile(
        r'^\s*' + re.escape(key) + r'\s*=\s*([^#\n]+)',
        re.IGNORECASE | re.MULTILINE,
    )
    m = pattern.search(mdu_text)
    if m:
        return m.group(1).strip()
    return None


def set_mdu_value(mdu_text, key, value):
    """Replace the value of *key* in the MDU text, preserving trailing comment."""
    pattern = re.compile(
        r'^(\s*' + re.escape(key) + r'\s*=\s*)([^#\n]*)([^\n]*)',
        re.IGNORECASE | re.MULTILINE,
    )

    def repl(m):
        lead    = m.group(1)           # "  Key                 = "
        old_val = m.group(2)           # "0   "
        comment = m.group(3)           # "  # some comment text"
        # Preserve the original whitespace width of the value field
        # so the file alignment stays readable
        padded = str(value).ljust(len(old_val.rstrip()))
        return lead + padded + comment

    new_text, n = pattern.subn(repl, mdu_text)
    if n == 0:
        # Key not present – append it inside [geometry] section
        new_text = _insert_in_geometry(new_text, key, value)
    return new_text


def _insert_in_geometry(mdu_text, key, value):
    """Insert a key=value line into the [geometry] section if missing."""
    # Find the end of the [geometry] block (next section or EOF)
    geom_match = re.search(r'^\[geometry\]', mdu_text, re.IGNORECASE | re.MULTILINE)
    if geom_match is None:
        return mdu_text + f'\n{key:<34}= {value}\n'
    next_section = re.search(r'^\[', mdu_text[geom_match.end():], re.MULTILINE)
    if next_section:
        insert_pos = geom_match.end() + next_section.start()
    else:
        insert_pos = len(mdu_text)
    line = f'{key:<34}= {value}\n'
    return mdu_text[:insert_pos] + line + mdu_text[insert_pos:]


def discover_partitioned_mdus(base_mdu_path):
    """
    Find all partitioned .mdu files next to the base .mdu.
    Expected pattern: {stem}_NNNN.mdu  (e.g. FlowFM_0000.mdu)
    Returns a sorted list of (subdomain_index, filepath) tuples.
    """
    folder = os.path.dirname(os.path.abspath(base_mdu_path))
    stem   = os.path.splitext(os.path.basename(base_mdu_path))[0]
    pattern = re.compile(r'^' + re.escape(stem) + r'_(\d+)\.mdu$', re.IGNORECASE)
    found = []
    for fname in os.listdir(folder):
        m = pattern.match(fname)
        if m:
            idx = int(m.group(1))
            found.append((idx, os.path.join(folder, fname)))
    found.sort(key=lambda t: t[0])
    return found


# ---------------------------------------------------------------------------
#  Grid reading
# ---------------------------------------------------------------------------

def read_bed_elevation(nc_path):
    """
    Read node/face bed elevation from a partitioned Delft3D FM _net.nc file.
    Returns (node_z_valid, face_x, face_y) where node_z_valid is a 1-D array
    of valid (non-fill) elevation values.
    """
    if not os.path.isfile(nc_path):
        return None, None, None

    ds = nc4.Dataset(nc_path, 'r')

    # --- locate mesh topology variable ---
    mesh_var = None
    for vname in ds.variables:
        if getattr(ds.variables[vname], 'cf_role', None) == 'mesh_topology':
            mesh_var = vname
            break
    if mesh_var is None:
        for candidate in ('mesh2d', 'Mesh2D', 'mesh', 'Mesh'):
            if candidate in ds.variables:
                mesh_var = candidate
                break

    prefix = mesh_var or 'mesh2d'

    # --- node elevation ---
    node_z = None
    fill_z = BED_FILL_THRESHOLD
    for zname in (f'{prefix}_node_z', 'mesh2d_node_z', 'node_z', 'NetNode_z'):
        if zname in ds.variables:
            v = ds.variables[zname]
            node_z = np.asarray(v[:], dtype=float)
            fv = getattr(v, '_FillValue',
                         getattr(v, 'missing_value', None))
            if fv is not None:
                fill_z = float(fv)
            break

    # --- face centres (for spatial plot) ---
    face_x = face_y = None
    for xn in (f'{prefix}_face_x', 'mesh2d_face_x', 'face_x'):
        if xn in ds.variables:
            face_x = np.asarray(ds.variables[xn][:])
            break
    for yn in (f'{prefix}_face_y', 'mesh2d_face_y', 'face_y'):
        if yn in ds.variables:
            face_y = np.asarray(ds.variables[yn][:])
            break

    ds.close()

    if node_z is None:
        print(f"  WARNING: no node elevation variable found in {nc_path}")
        return None, face_x, face_y

    valid = node_z[node_z > fill_z + 1.0]
    if len(valid) == 0:
        print(f"  WARNING: all node_z values are fill in {nc_path}")
        return None, face_x, face_y

    return valid, face_x, face_y


# ---------------------------------------------------------------------------
#  Z-layer parameter computation
# ---------------------------------------------------------------------------

def compute_zlayer_params(n_layers, min_bed_elev, max_wl=MAX_WATER_LEVEL):
    """
    Return (Kmx, DzTop, FloorLevTopLay, DzTopUniAboveZ) for equal-thickness
    z-layers spanning min_bed_elev → max_wl.

    Layer i bottom = min_bed_elev + i * dz
    Layer i top    = min_bed_elev + (i+1) * dz
    Top layer (i=Kmx-1) floor = max_wl - dz  → FloorLevTopLay
    Uniform above = min_bed_elev              → DzTopUniAboveZ
    """
    if n_layers < 1:
        n_layers = 1
    total_depth = max_wl - min_bed_elev
    if total_depth <= 0:
        total_depth = 1.0   # degenerate guard
    dz = total_depth / n_layers
    return {
        'Kmx':             n_layers,
        'DzTop':           round(dz, 6),
        'FloorLevTopLay':  round(max_wl - dz, 6),
        'DzTopUniAboveZ':  round(min_bed_elev, 6),
        'Layertype':       2,
        'NumTopSig':       0,
        'NumTopSigUniform': 0,
    }


# ---------------------------------------------------------------------------
#  MDU writer
# ---------------------------------------------------------------------------

def update_mdu_zlayers(mdu_path, params):
    """Read an MDU file, update z-layer keys, write it back in place."""
    with open(mdu_path, 'r') as f:
        text = f.read()

    for key, val in params.items():
        text = set_mdu_value(text, key, val)

    with open(mdu_path, 'w') as f:
        f.write(text)


# ---------------------------------------------------------------------------
#  Polygon → subdomain mapping
# ---------------------------------------------------------------------------

def map_polygon_to_subdomain(polygon_id, n_polygons):
    """
    Convert a CSV polygon_id to the D-Flow FM subdomain file index.

    D-Flow FM partition convention:
        subdomain 0  = cells NOT covered by any written polygon
                     = the LAST polygon in the CSV (polygon_id = N-1)
        subdomain i  = polygon_id = i-1   (for i >= 1)

    Returns the subdomain integer index.
    """
    n = n_polygons
    if polygon_id == n - 1:
        return 0
    return polygon_id + 1


# ---------------------------------------------------------------------------
#  Diagnostics figure
# ---------------------------------------------------------------------------

def make_diagnostics_figure(results, out_path, max_wl=MAX_WATER_LEVEL):
    """
    results: list of dicts, one per subdomain that was successfully processed:
        subdomain_idx, polygon_id, area, cells_2d, n_layers,
        min_bed, max_bed, dz, mdu_file, face_x, face_y
    out_path: where to save the figure (.png)
    """
    if not results:
        print("No results to plot.")
        return

    n = len(results)
    labels = [f'Sub {r["subdomain_idx"]:04d}' for r in results]
    polys  = [r['polygon_id']  for r in results]
    areas  = [r['area'] / 1e6   for r in results]   # km²
    c2d    = [r['cells_2d']    for r in results]
    layers = [r['n_layers']    for r in results]
    min_b  = [r['min_bed']     for r in results]
    max_b  = [r['max_bed']     for r in results]
    dz_v   = [r['dz']          for r in results]
    depths = [max_wl - mb      for mb in min_b]

    x = np.arange(n)
    bar_kw = dict(edgecolor='black', linewidth=0.6)
    cmap = plt.cm.get_cmap('tab10')
    colors = [cmap(i % 10) for i in range(n)]

    has_spatial = any(r.get('face_x') is not None for r in results)

    n_rows = 3 if not has_spatial else 4
    fig = plt.figure(figsize=(14, 4 * n_rows))
    gs  = gridspec.GridSpec(n_rows, 2, figure=fig,
                            hspace=0.55, wspace=0.38,
                            left=0.08, right=0.96,
                            top=0.93, bottom=0.06)

    # --- (row 0, col 0) Number of z-layers per subdomain ---
    ax0 = fig.add_subplot(gs[0, 0])
    bars = ax0.bar(x, layers, color=colors, **bar_kw)
    ax0.bar_label(bars, fmt='%d', fontsize=8, padding=2)
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, rotation=30, ha='right', fontsize=8)
    ax0.set_ylabel('Z-Layers (Kmx)')
    ax0.set_title('Z-Layers per Subdomain')
    ax0.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax0.grid(axis='y', linestyle='--', alpha=0.4)

    # --- (row 0, col 1) Layer interval (dz) per subdomain ---
    ax1 = fig.add_subplot(gs[0, 1])
    bars1 = ax1.bar(x, dz_v, color=colors, **bar_kw)
    ax1.bar_label(bars1, fmt='%.2f', fontsize=8, padding=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=30, ha='right', fontsize=8)
    ax1.set_ylabel('Layer Interval dz (m)')
    ax1.set_title('Equal Z-Layer Thickness per Subdomain')
    ax1.grid(axis='y', linestyle='--', alpha=0.4)

    # --- (row 1, col 0) Bed elevation range per subdomain ---
    ax2 = fig.add_subplot(gs[1, 0])
    for i in range(n):
        ax2.bar(i, max_b[i] - min_b[i], bottom=min_b[i],
                color=colors[i], **bar_kw, label=labels[i])
    ax2.axhline(max_wl, color='steelblue', ls='--', lw=1.5,
                label=f'Max WL = {max_wl:.1f} m')
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=30, ha='right', fontsize=8)
    ax2.set_ylabel('Elevation (m)')
    ax2.set_title('Bed Elevation Range per Subdomain')
    ax2.legend(fontsize=7, loc='upper right', ncol=2)
    ax2.grid(axis='y', linestyle='--', alpha=0.4)

    # --- (row 1, col 1) 2D cells per subdomain ---
    ax3 = fig.add_subplot(gs[1, 1])
    bars3 = ax3.bar(x, c2d, color=colors, **bar_kw)
    ax3.bar_label(bars3, fmt='%d', fontsize=8, padding=2)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, rotation=30, ha='right', fontsize=8)
    ax3.set_ylabel('2-D Cell Count')
    ax3.set_title('2-D Cells per Subdomain')
    ax3.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax3.grid(axis='y', linestyle='--', alpha=0.4)

    # --- (row 2, col 0) Total 3D cells per subdomain ---
    ax4 = fig.add_subplot(gs[2, 0])
    c3d = [c * l for c, l in zip(c2d, layers)]
    bars4 = ax4.bar(x, c3d, color=colors, **bar_kw)
    ax4.bar_label(bars4, fmt='%d', fontsize=7, padding=2)
    ax4.set_xticks(x)
    ax4.set_xticklabels(labels, rotation=30, ha='right', fontsize=8)
    ax4.set_ylabel('Total 3-D Cells')
    ax4.set_title('Total 3-D Cells per Subdomain (cells_2d × Kmx)')
    ax4.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax4.grid(axis='y', linestyle='--', alpha=0.4)

    # --- (row 2, col 1) Summary text table ---
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.set_axis_off()
    col_hdr = ['Subdomain', 'Poly ID', 'Area (km²)', 'Kmx',
               'dz (m)', 'Min bed (m)', 'Max bed (m)']
    rows_tbl = []
    for r in results:
        rows_tbl.append([
            f'{r["subdomain_idx"]:04d}',
            str(r['polygon_id']),
            f'{r["area"]/1e6:.2f}',
            str(r['n_layers']),
            f'{r["dz"]:.3f}',
            f'{r["min_bed"]:.2f}',
            f'{r["max_bed"]:.2f}',
        ])
    tbl = ax5.table(
        cellText=rows_tbl,
        colLabels=col_hdr,
        loc='center',
        cellLoc='center',
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1.0, 1.4)
    ax5.set_title('Summary Table', pad=10)

    # --- optional spatial subplots (one per subdomain on row 3) ---
    if has_spatial:
        ax_map = fig.add_subplot(gs[3, :])
        ax_map.set_title('Subdomain Cell Centre Locations (colour = bed elevation)')
        for i, r in enumerate(results):
            fx, fy = r.get('face_x'), r.get('face_y')
            if fx is None or fy is None:
                continue
            sc = ax_map.scatter(
                fx, fy,
                c=colors[i],
                s=1.5, alpha=0.5, rasterized=True,
                label=labels[i],
            )
        ax_map.set_xlabel('X')
        ax_map.set_ylabel('Y')
        ax_map.set_aspect('equal')
        ax_map.legend(markerscale=5, fontsize=8, loc='upper right')

    title = (
        f'Partition Z-Layer Diagnostics  —  {n} subdomains  |  '
        f'Max WL = {max_wl:.1f} m'
    )
    fig.suptitle(title, fontsize=12, fontweight='bold')

    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Diagnostics figure saved → {out_path}")
    plt.show()


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

def main():
    print('=' * 65)
    print('  Assign Variable Z-Layers to Partitioned Delft3D FM Subdomains')
    print('=' * 65)

    # --- inputs ---
    base_mdu_path, csv_path = select_inputs()
    work_dir = os.path.dirname(os.path.abspath(base_mdu_path))

    print(f"Base MDU : {base_mdu_path}")
    print(f"CSV      : {csv_path}")

    # --- read CSV ---
    csv_rows = read_partition_csv(csv_path)
    n_poly   = len(csv_rows)
    print(f"\nCSV contains {n_poly} polygon(s):")
    for row in csv_rows:
        zl = z_layers_from_row(row)
        print(f"  polygon {row['polygon_id']:>3d} : cells_2d={row['cells_2d']:>6,}  "
              f"cells_3d={row['cells_3d']:>7,}  z_layers={zl}")

    # Build polygon_id → row dict
    csv_by_poly = {r['polygon_id']: r for r in csv_rows}

    # --- discover partitioned .mdu files ---
    part_mdus = discover_partitioned_mdus(base_mdu_path)
    if not part_mdus:
        print(
            "\nNo partitioned .mdu files found next to the base .mdu.\n"
            "Run the D-Flow FM partitioner first to create the subdomain files,\n"
            "then re-run this script."
        )
        sys.exit(0)

    print(f"\nFound {len(part_mdus)} partitioned MDU file(s):")
    for idx, fp in part_mdus:
        print(f"  [{idx:04d}] {os.path.basename(fp)}")

    # --- process each subdomain ---
    results = []

    for subdomain_idx, mdu_path in part_mdus:
        print(f"\n--- Subdomain {subdomain_idx:04d}  ({os.path.basename(mdu_path)}) ---")

        # Map subdomain index → polygon_id using D-Flow FM convention
        polygon_id = (subdomain_idx - 1) if subdomain_idx > 0 else (n_poly - 1)

        if polygon_id not in csv_by_poly:
            print(f"  WARNING: polygon_id {polygon_id} not in CSV — skipping.")
            continue

        row      = csv_by_poly[polygon_id]
        n_layers = z_layers_from_row(row)
        area     = row['area']

        print(f"  → CSV polygon_id={polygon_id}  z_layers={n_layers}")

        # Read MDU to get the NetFile for this subdomain
        with open(mdu_path, 'r') as f:
            mdu_text = f.read()

        net_file_val = read_mdu_value(mdu_text, 'NetFile')
        if net_file_val:
            nc_path = os.path.join(work_dir, net_file_val.strip())
        else:
            nc_path = None

        # Read bed elevation from the partitioned grid
        node_z, face_x, face_y = None, None, None
        if nc_path and os.path.isfile(nc_path):
            print(f"  Grid: {os.path.basename(nc_path)}")
            node_z, face_x, face_y = read_bed_elevation(nc_path)
        else:
            # Try to infer the grid path from the base MDU's NetFile pattern
            base_mdu_text = open(base_mdu_path).read()
            base_net = read_mdu_value(base_mdu_text, 'NetFile')
            if base_net:
                base_stem = re.sub(r'_net\.nc$', '', base_net.strip(), flags=re.IGNORECASE)
                guess = os.path.join(work_dir,
                                     f'{base_stem}_{subdomain_idx:04d}_net.nc')
                if os.path.isfile(guess):
                    print(f"  Grid (guessed): {os.path.basename(guess)}")
                    node_z, face_x, face_y = read_bed_elevation(guess)

        if node_z is not None and len(node_z) > 0:
            min_bed = float(np.min(node_z))
            max_bed = float(np.max(node_z))
        else:
            print("  WARNING: bed elevation unavailable — using default min_bed = -10 m")
            min_bed = -10.0
            max_bed =   0.0

        print(f"  Bed elevation: min={min_bed:.2f} m  max={max_bed:.2f} m")

        # Compute z-layer parameters
        if min_bed >= MAX_WATER_LEVEL:
            print(f"  WARNING: min_bed ({min_bed:.2f}) >= max_wl ({MAX_WATER_LEVEL})  "
                  "— clamping to max_wl - 1 m")
            min_bed = MAX_WATER_LEVEL - max(1.0, n_layers)

        params = compute_zlayer_params(n_layers, min_bed)
        dz = params['DzTop']
        print(f"  Z-layer params: Kmx={params['Kmx']}  DzTop={dz:.4f} m  "
              f"FloorLevTopLay={params['FloorLevTopLay']:.4f}  "
              f"DzTopUniAboveZ={params['DzTopUniAboveZ']:.4f}")

        # Write updated MDU
        update_mdu_zlayers(mdu_path, params)
        print(f"  ✓ Updated {os.path.basename(mdu_path)}")

        results.append({
            'subdomain_idx': subdomain_idx,
            'polygon_id':    polygon_id,
            'area':          area,
            'cells_2d':      row['cells_2d'],
            'n_layers':      n_layers,
            'min_bed':       min_bed,
            'max_bed':       max_bed,
            'dz':            dz,
            'mdu_file':      mdu_path,
            'face_x':        face_x,
            'face_y':        face_y,
        })

    if not results:
        print("\nNo subdomains were processed.")
        sys.exit(0)

    print(f"\nProcessed {len(results)} subdomain(s) successfully.")

    # --- diagnostics figure ---
    fig_path = os.path.join(work_dir, 'partition_zLayers_diagnostics.png')
    make_diagnostics_figure(results, fig_path)

    # --- final summary ---
    print("\n--- Summary ---")
    print(f"{'Subdomain':<12} {'PolyID':<8} {'Kmx':<6} {'dz (m)':<10} "
          f"{'Min bed':<10} {'Max bed':<10} {'2D cells'}")
    print('-' * 70)
    for r in results:
        print(f"{r['subdomain_idx']:<12d} {r['polygon_id']:<8d} {r['n_layers']:<6d} "
              f"{r['dz']:<10.4f} {r['min_bed']:<10.2f} {r['max_bed']:<10.2f} "
              f"{r['cells_2d']:,}")
    print()
    print("Done.  Partitioned .mdu files have been updated for 3-D simulation.")


if __name__ == '__main__':
    main()

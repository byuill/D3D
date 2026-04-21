"""
CreatePolyPartitions.py

Converts a shapefile of polygons (e.g. exported from HEC-RAS 2025) into a
Delft3D FM .pol file for parallel domain partitioning.

Interactive tools:
  - Merge two polygons by clicking them
  - Split a polygon by drawing a polyline across it
  - Set z-layers per polygon to balance 3-D cell counts
  - Export to .pol format

Usage:  python CreatePolyPartitions.py
        File dialogs will appear to select the shapefile and grid.
"""

import sys
import os
import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox

import numpy as np

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from matplotlib import colormaps

import geopandas as gpd
import netCDF4 as nc4

from shapely.geometry import Point, LineString
from shapely.ops import split, unary_union


# ---------------------------------------------------------------------------
#  File I/O helpers
# ---------------------------------------------------------------------------

def select_files():
    """Open file dialogs to select the shapefile and the _net.nc grid."""
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)

    messagebox.showinfo(
        "Partition Creator",
        "Step 1: Select the polygon shapefile.\n"
        "Step 2: Select the Delft3D FM _net.nc grid file.",
        parent=root,
    )

    shp_path = filedialog.askopenfilename(
        title="Select Polygon Shapefile",
        filetypes=[("Shapefiles", "*.shp"), ("All files", "*.*")],
        parent=root,
    )
    if not shp_path:
        root.destroy()
        sys.exit("No shapefile selected.")

    net_path = filedialog.askopenfilename(
        title="Select Delft3D FM Grid File (_net.nc)",
        filetypes=[("NetCDF Grid", "*.nc"), ("All files", "*.*")],
        parent=root,
    )
    if not net_path:
        root.destroy()
        sys.exit("No grid file selected.")

    root.destroy()
    return shp_path, net_path


def read_shapefile(shp_path):
    """Return a list of shapely Polygon objects from a shapefile."""
    # Allow GDAL to rebuild a missing .shx index file automatically
    os.environ['SHAPE_RESTORE_SHX'] = 'YES'
    gdf = gpd.read_file(shp_path)
    polygons = []
    for geom in gdf.geometry:
        if geom is None:
            continue
        if geom.geom_type == 'Polygon':
            polygons.append(geom)
        elif geom.geom_type == 'MultiPolygon':
            for sub in geom.geoms:
                polygons.append(sub)
    if not polygons:
        raise ValueError("No polygons found in the shapefile.")
    print(f"Loaded {len(polygons)} polygon(s) from shapefile.")
    return polygons


def read_grid(net_path):
    """Return (face_x, face_y) arrays from a Delft3D FM _net.nc file."""
    ds = nc4.Dataset(net_path, 'r')

    # --- locate the UGRID mesh topology variable ---
    mesh_var = None
    for vname in ds.variables:
        v = ds.variables[vname]
        if getattr(v, 'cf_role', None) == 'mesh_topology':
            mesh_var = vname
            break
    if mesh_var is None:
        for candidate in ('mesh2d', 'Mesh2D', 'mesh', 'Mesh'):
            if candidate in ds.variables:
                mesh_var = candidate
                break
    if mesh_var is None:
        raise ValueError("Could not find a mesh topology variable in the grid file.")

    topo = ds.variables[mesh_var]
    prefix = mesh_var

    # --- try to read face coordinates directly ---
    face_x = face_y = None

    if hasattr(topo, 'face_coordinates'):
        fc = topo.face_coordinates.split()
        if len(fc) >= 2 and fc[0] in ds.variables and fc[1] in ds.variables:
            face_x = np.asarray(ds.variables[fc[0]][:])
            face_y = np.asarray(ds.variables[fc[1]][:])

    if face_x is None:
        for name in (f'{prefix}_face_x', 'mesh2d_face_x', 'face_x'):
            if name in ds.variables:
                face_x = np.asarray(ds.variables[name][:])
                break
        for name in (f'{prefix}_face_y', 'mesh2d_face_y', 'face_y'):
            if name in ds.variables:
                face_y = np.asarray(ds.variables[name][:])
                break

    # --- fall back: compute from node coordinates + face-node connectivity ---
    if face_x is None or face_y is None:
        print("Face coordinates not stored — computing from node/face connectivity …")

        # node coordinates
        node_x = node_y = None
        if hasattr(topo, 'node_coordinates'):
            names = topo.node_coordinates.split()
            if len(names) >= 2:
                node_x = np.asarray(ds.variables[names[0]][:])
                node_y = np.asarray(ds.variables[names[1]][:])
        if node_x is None:
            for nx in (f'{prefix}_node_x', 'mesh2d_node_x', 'node_x'):
                if nx in ds.variables:
                    node_x = np.asarray(ds.variables[nx][:])
                    break
            for ny in (f'{prefix}_node_y', 'mesh2d_node_y', 'node_y'):
                if ny in ds.variables:
                    node_y = np.asarray(ds.variables[ny][:])
                    break
        if node_x is None or node_y is None:
            ds.close()
            raise ValueError("Could not find node coordinates in the grid file.")

        # face-node connectivity
        fn_data = None
        fn_vname = None
        if hasattr(topo, 'face_node_connectivity'):
            fn_vname = topo.face_node_connectivity
            fn_data = ds.variables[fn_vname][:]
        else:
            for fn in (f'{prefix}_face_nodes', 'mesh2d_face_nodes', 'face_nodes'):
                if fn in ds.variables:
                    fn_vname = fn
                    fn_data = ds.variables[fn][:]
                    break
        if fn_data is None:
            ds.close()
            raise ValueError("Could not find face-node connectivity in the grid file.")

        start_idx = int(getattr(ds.variables[fn_vname], 'start_index', 0))
        fn = np.ma.filled(fn_data, fill_value=-1) - start_idx

        n_faces = fn.shape[0]
        face_x = np.zeros(n_faces)
        face_y = np.zeros(n_faces)
        for i in range(n_faces):
            nodes = fn[i]
            valid = nodes[(nodes >= 0) & (nodes < len(node_x))]
            if len(valid) > 0:
                face_x[i] = np.mean(node_x[valid])
                face_y[i] = np.mean(node_y[valid])

    n_faces = len(face_x)
    ds.close()
    print(f"Grid contains {n_faces:,} cells.")
    return face_x, face_y


def _estimate_cell_spacing(face_x, face_y, n_sample=2000):
    """
    Estimate the typical grid-cell spacing as the median nearest-neighbour
    distance among cell centres.  A random subsample is used for speed on
    large grids.
    """
    from scipy.spatial import cKDTree
    n = len(face_x)
    if n <= 1:
        return 1.0
    rng = np.random.default_rng(0)
    idx = rng.choice(n, min(n_sample, n), replace=False)
    pts = np.column_stack([face_x[idx], face_y[idx]])
    tree = cKDTree(pts)
    dists, _ = tree.query(pts, k=2)   # k=2: [self-distance=0, nearest neighbour]
    return float(np.median(dists[:, 1]))


def write_pol(filepath, polygons, face_x=None, face_y=None):
    """Write polygons to Delft3D FM .pol format.

    IMPORTANT – Delft3D FM domain numbering:
      The partitioner always reserves domain 0 for cells that fall outside
      every polygon in the .pol file.  N written polygons therefore produce
      N+1 subdomains (0 … N).  If every cell is covered by a polygon,
      domain 0 is empty and the partitioner errors out.

      To produce exactly N subdomains from N editor polygons, this function
      writes only N-1 polygons.  The last polygon is intentionally omitted;
      its cells fall outside all written polygons and are automatically
      assigned to domain 0 by the partitioner, giving N valid domains total.

    Polygons written to the file are:
      - Buffered outward by half the median cell spacing so boundaries
        slice through cell interiors rather than aligning with cell faces.
      - Made mutually exclusive (first polygon wins) via successive
        subtraction so no cell is claimed by two written polygons.
    """
    from scipy.spatial import cKDTree

    n = len(polygons)
    if n < 2:
        raise ValueError(
            "write_pol requires at least 2 polygons: N-1 are written to the "
            ".pol file and the Nth becomes the implicit domain 0 remainder."
        )

    # --- Step 1: flatten MultiPolygons to single largest piece --------------
    flat = []
    for poly in polygons:
        if poly.geom_type == 'MultiPolygon':
            poly = max(poly.geoms, key=lambda g: g.area)
        flat.append(poly)

    # --- Step 2: compute buffer distance from grid cell spacing -------------
    buf = 0.0
    if face_x is not None and face_y is not None and len(face_x) > 1:
        buf = 0.5 * _estimate_cell_spacing(face_x, face_y)
        print(f"Cell spacing ≈ {buf*2:.2f} units; applying {buf:.2f}-unit outward buffer.")

    def _safe_buffer(poly, dist):
        if dist <= 0:
            return poly
        b = poly.buffer(dist)
        if b.geom_type == 'MultiPolygon':
            b = max(b.geoms, key=lambda g: g.area)
        return b if (b.is_valid and b.area > 0) else poly

    buffered = [_safe_buffer(p, buf) for p in flat]

    # --- Step 3: make the first N-1 polygons mutually exclusive -------------
    # Only process the polygons that will actually be written (all but last).
    n_write = n - 1
    exclusive = []
    claimed = None
    for poly in buffered[:n_write]:
        if claimed is not None:
            diff = poly.difference(claimed)
            if diff.is_empty:
                diff = flat[len(exclusive)]
            if diff.geom_type == 'MultiPolygon':
                diff = max(diff.geoms, key=lambda g: g.area)
            exclusive.append(diff)
        else:
            exclusive.append(poly)
        claimed = exclusive[-1] if claimed is None else claimed.union(exclusive[-1])

    # --- Step 4: write N-1 polygons to file ---------------------------------
    # Domain 0 (remainder) = all cells outside these N-1 polygons
    #                       = the last polygon's territory
    with open(filepath, 'w') as f:
        for i, poly in enumerate(exclusive):
            _write_one(f, poly, f'Partition_{i:03d}')
    print(
        f"Wrote {n_write} polygon block(s) to {filepath}  "
        f"→ {n} subdomains total  "
        f"(domains 1–{n_write} from written polygons; "
        f"domain 0 = remainder cells outside written polygons)"
    )


def write_partition_csv(pol_filepath, polygons, cell_counts, z_layers):
    """Write partition_zLayers.csv in the same directory as the .pol file.

    Columns: polygon_id, area, cells_2d, cells_3d
    cells_3d = cells_2d * z_layers assigned to that polygon.
    """
    import csv
    csv_path = os.path.join(os.path.dirname(os.path.abspath(pol_filepath)),
                            'partition_zLayers.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['polygon_id', 'area', 'cells_2d', 'cells_3d'])
        for i, poly in enumerate(polygons):
            c2d = cell_counts[i] if i < len(cell_counts) else 0
            zl  = z_layers[i]  if i < len(z_layers)   else 1
            writer.writerow([i, poly.area, c2d, c2d * zl])
    print(f"Wrote partition CSV to {csv_path}")
    return csv_path


def _write_one(f, poly, name):
    """Write a single polygon block in Delft3D .pol format."""
    coords = list(poly.exterior.coords)

    # Guarantee explicit closure: the first and last coordinate pair must
    # be identical.  Shapely normally closes rings, but enforce it here
    # so the .pol file is always unambiguous.
    if coords[0] != coords[-1]:
        coords.append(coords[0])

    n = len(coords)
    f.write(f'{name}\n')
    f.write(f'{n:>6d}{2:>6d}\n')
    for x, y in coords:
        f.write(f'   {x:.15E}   {y:.15E}\n')


# ---------------------------------------------------------------------------
#  Interactive editor
# ---------------------------------------------------------------------------

class PartitionEditor:
    """Matplotlib-based interactive partition editor."""

    def __init__(self, polygons, face_x, face_y):
        self.polygons = list(polygons)
        self.face_x = face_x
        self.face_y = face_y
        self.z_layers = [1] * len(polygons)

        self.mode = 'view'          # 'view' | 'merge' | 'split'
        self.merge_sel = []
        self.split_pts = []

        self.cell_counts = []
        self.unassigned = 0

        self._count_cells()

    # ----- cell counting (geopandas spatial join) --------------------------

    def _count_cells(self):
        """Count how many grid cells fall in each polygon."""
        print("Counting cells per polygon …")
        pts = gpd.GeoDataFrame(
            geometry=gpd.points_from_xy(self.face_x, self.face_y),
        )
        polys = gpd.GeoDataFrame(
            {'pid': range(len(self.polygons))},
            geometry=self.polygons,
        )
        # Build spatial index for speed
        joined = gpd.sjoin(pts, polys, how='left', predicate='within')
        self.cell_counts = [
            int((joined['pid'] == i).sum()) for i in range(len(self.polygons))
        ]
        self.unassigned = int(joined['pid'].isna().sum())
        print("  " + "  ".join(
            f"P{i}={c:,}" for i, c in enumerate(self.cell_counts)
        ))
        if self.unassigned:
            print(f"  Unassigned cells: {self.unassigned:,}")

    # ----- drawing ---------------------------------------------------------

    def show(self):
        """Create the figure and enter the event loop."""
        self.fig, self.ax = plt.subplots(figsize=(15, 10))
        plt.subplots_adjust(bottom=0.18, right=0.72)

        # buttons
        kw = dict(hovercolor='0.85')
        self.btn_merge  = Button(plt.axes([0.04, 0.04, 0.11, 0.05]), 'Merge', **kw)
        self.btn_split  = Button(plt.axes([0.17, 0.04, 0.11, 0.05]), 'Split', **kw)
        self.btn_assign = Button(plt.axes([0.30, 0.04, 0.16, 0.05]), 'Clean', **kw)
        self.btn_zlayer = Button(plt.axes([0.48, 0.04, 0.14, 0.05]), 'Set Z-Layers', **kw)
        self.btn_export = Button(plt.axes([0.64, 0.04, 0.13, 0.05]), 'Export .pol', **kw)
        self.btn_done   = Button(plt.axes([0.79, 0.04, 0.11, 0.05]), 'Done', **kw)

        self.btn_merge.on_clicked(self._on_merge_btn)
        self.btn_split.on_clicked(self._on_split_btn)
        self.btn_assign.on_clicked(self._on_clean_btn)
        self.btn_zlayer.on_clicked(self._on_zlayer_btn)
        self.btn_export.on_clicked(self._on_export_btn)
        self.btn_done.on_clicked(self._on_done_btn)

        # side panel
        self.info_ax = self.fig.add_axes([0.73, 0.04, 0.26, 0.92])
        self.info_ax.set_axis_off()

        self.fig.canvas.mpl_connect('button_press_event', self._on_click)
        self.fig.canvas.mpl_connect('scroll_event', self._on_scroll)

        self._redraw()
        plt.show()

    def _get_colors(self):
        n = max(len(self.polygons), 1)
        cmap = colormaps.get_cmap('tab20')
        return [cmap(i % 20 / 20) for i in range(n)]

    def _redraw(self, keep_view=False):
        # Preserve current zoom so interactive edits (split/merge/assign)
        # don't snap back to the full-extent view.
        saved_xlim = saved_ylim = None
        if keep_view:
            xl = self.ax.get_xlim()
            yl = self.ax.get_ylim()
            # Only keep if the axes have real data limits (not matplotlib default 0-1)
            if xl != (0.0, 1.0) or yl != (0.0, 1.0):
                saved_xlim, saved_ylim = xl, yl

        self.ax.clear()
        colors = self._get_colors()

        # grid points (all)
        self.ax.scatter(self.face_x, self.face_y,
                        s=0.2, c='grey', alpha=0.15, zorder=1,
                        rasterized=True)

        # unassigned cells in black
        pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(self.face_x, self.face_y))
        polys = gpd.GeoDataFrame({'pid': range(len(self.polygons))}, geometry=self.polygons)
        joined = gpd.sjoin(pts, polys, how='left', predicate='within')
        unassigned_idx = joined.index[joined['pid'].isna()].to_numpy()
        if len(unassigned_idx) > 0:
            self.ax.scatter(self.face_x[unassigned_idx], self.face_y[unassigned_idx],
                            s=6, c='black', alpha=0.8, zorder=2, label='Unassigned')

        # polygons
        for i, poly in enumerate(self.polygons):
            c = colors[i]
            parts = list(poly.geoms) if poly.geom_type == 'MultiPolygon' else [poly]
            for p in parts:
                xs, ys = p.exterior.coords.xy
                self.ax.fill(xs, ys, alpha=0.25, color=c, zorder=2)
                self.ax.plot(xs, ys, '-', color=c, lw=1.5, zorder=3)
            cx, cy = poly.centroid.x, poly.centroid.y
            self.ax.text(cx, cy, str(i), fontsize=13, fontweight='bold',
                         ha='center', va='center', zorder=5,
                         bbox=dict(boxstyle='round,pad=0.3',
                                   fc=c, alpha=0.85, ec='black'))

        # highlight merge selections
        for idx in self.merge_sel:
            poly = self.polygons[idx]
            parts = list(poly.geoms) if poly.geom_type == 'MultiPolygon' else [poly]
            for p in parts:
                xs, ys = p.exterior.coords.xy
                self.ax.plot(xs, ys, 'r-', lw=3, zorder=4)

        # split polyline in progress
        if self.split_pts:
            sxs = [p[0] for p in self.split_pts]
            sys_ = [p[1] for p in self.split_pts]
            self.ax.plot(sxs, sys_, 'r-x', lw=2, ms=8, zorder=10)

        mode_label = self.mode.upper()
        if self.mode == 'merge':
            mode_label += f' (selected {len(self.merge_sel)}/2)'
        elif self.mode == 'split':
            mode_label += f' ({len(self.split_pts)} pts — right-click to cut)'
        self.ax.set_title(
            f'Partition Editor  —  {len(self.polygons)} polygons  |  '
            f'Mode: {mode_label}',
            fontsize=11,
        )
        self.ax.set_xlabel('X  (m)')
        self.ax.set_ylabel('Y  (m)')
        self.ax.set_aspect('equal')

        # Restore saved zoom after aspect is set
        if saved_xlim is not None:
            self.ax.set_xlim(saved_xlim)
            self.ax.set_ylim(saved_ylim)

        self._update_info()
        self.fig.canvas.draw_idle()

    def _update_info(self):
        self.info_ax.clear()
        self.info_ax.set_axis_off()

        hdr = f'{"ID":>3}  {"2D Cells":>9}  {"ZLay":>5}  {"3D Cells":>10}'
        sep = '-' * 34
        lines = ['Partition Summary', '=' * 34, '', hdr, sep]

        total_2d = total_3d = 0
        totals_3d = []
        for i in range(len(self.polygons)):
            c2d = self.cell_counts[i]
            zl  = self.z_layers[i]
            c3d = c2d * zl
            total_2d += c2d
            total_3d += c3d
            totals_3d.append(c3d)
            lines.append(f'{i:>3}  {c2d:>9,}  {zl:>5}  {c3d:>10,}')

        lines.append(sep)
        lines.append(f'{"SUM":>3}  {total_2d:>9,}  {"":>5}  {total_3d:>10,}')

        if self.unassigned:
            lines.append(f'\nUnassigned cells: {self.unassigned:,}')

        n = len(self.polygons)
        if total_3d > 0 and n > 0:
            ideal = total_3d / n
            lines.append(f'\nIdeal per partition: {ideal:,.0f}')
            if totals_3d:
                mn, mx = min(totals_3d), max(totals_3d)
                imbalance = (mx - mn) / mx * 100 if mx > 0 else 0
                lines.append(f'Min: {mn:>10,}   Max: {mx:>10,}')
                lines.append(f'Imbalance: {imbalance:.1f}%')

        self.info_ax.text(
            0.02, 0.98, '\n'.join(lines),
            transform=self.info_ax.transAxes,
            va='top', fontfamily='monospace', fontsize=9,
        )

    # ----- button callbacks ------------------------------------------------

    def _on_clean_btn(self, _event):
        """Remove zero-cell polygon artifacts and assign unassigned cells that
        fall inside a remaining polygon.  Cells outside all polygons are
        outside the model domain and are left unassigned."""

        # Step 1 – remove polygon artifacts that contain no grid cells.
        self._count_cells()
        keep_idx = [i for i, c in enumerate(self.cell_counts) if c > 0]
        removed = len(self.polygons) - len(keep_idx)
        if removed:
            self.polygons = [self.polygons[i] for i in keep_idx]
            self.z_layers = [self.z_layers[i] for i in keep_idx]
            print(f"Removed {removed} zero-cell polygon artifact(s).")

        if not self.polygons:
            print("No polygons remaining after cleaning.")
            self._count_cells()
            self._redraw(keep_view=True)
            return

        # Step 2 – assign unassigned cells that lie on a polygon boundary.
        # The primary sjoin uses 'within' (strict interior); cells sitting
        # exactly on an edge are missed.  A second pass with 'intersects'
        # catches those boundary cases.
        pts   = gpd.GeoDataFrame(geometry=gpd.points_from_xy(self.face_x, self.face_y))
        polys = gpd.GeoDataFrame({'pid': range(len(self.polygons))}, geometry=self.polygons)

        joined = gpd.sjoin(pts, polys, how='left', predicate='within')
        unassigned_idx = joined.index[joined['pid'].isna()].to_numpy()

        n_inside = n_outside = 0
        if len(unassigned_idx) > 0:
            unassigned_pts = pts.iloc[unassigned_idx]
            joined2 = gpd.sjoin(unassigned_pts, polys, how='left', predicate='intersects')
            # When a point touches multiple polygons keep only the first match.
            joined2 = joined2[~joined2.index.duplicated(keep='first')]

            inside_orig_idx  = joined2.index[joined2['pid'].notna()].to_numpy()
            n_inside  = len(inside_orig_idx)
            n_outside = int(joined2['pid'].isna().sum())

            if n_inside > 0:
                # Expand each polygon by a tiny buffer to formally include
                # the boundary cells so subsequent _count_cells picks them up.
                from shapely.geometry import MultiPoint
                for pid in range(len(self.polygons)):
                    mask = joined2.loc[inside_orig_idx, 'pid'] == pid
                    idxs = inside_orig_idx[mask.values]
                    if len(idxs):
                        mp = MultiPoint([pts.geometry.iloc[i] for i in idxs])
                        self.polygons[pid] = self.polygons[pid].union(mp.buffer(1e-4))
                print(f"Assigned {n_inside} boundary cell(s) to their enclosing polygon.")

        if n_outside:
            print(f"{n_outside} cell(s) are outside all polygons "
                  "(outside the model domain — excluded from partitioning).")

        self._count_cells()
        self._redraw(keep_view=True)

    def _on_merge_btn(self, _event):
        if self.mode == 'merge':
            self.mode = 'view'
            self.merge_sel.clear()
        else:
            self.mode = 'merge'
            self.merge_sel.clear()
            print("MERGE: click two polygons to merge them.")
        self._redraw(keep_view=True)

    def _on_split_btn(self, _event):
        if self.mode == 'split':
            if len(self.split_pts) >= 2:
                self._do_split()
            self.mode = 'view'
            self.split_pts.clear()
        else:
            self.mode = 'split'
            self.split_pts.clear()
            print("SPLIT: left-click to add points, right-click to cut.")
        self._redraw(keep_view=True)

    def _on_zlayer_btn(self, _event):
        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        current = ', '.join(str(z) for z in self.z_layers)
        msg = (
            f"Enter z-layers for each polygon (comma-separated).\n"
            f"Current values: {current}\n"
            f"Enter a single number to apply to all polygons."
        )
        ans = simpledialog.askstring("Z-Layers", msg, parent=root,
                                     initialvalue=current)
        root.destroy()
        if not ans:
            return
        try:
            vals = [int(v.strip()) for v in ans.split(',')]
        except ValueError:
            messagebox.showerror("Error", "Enter integers separated by commas.")
            return
        if len(vals) == 1:
            self.z_layers = vals * len(self.polygons)
        elif len(vals) == len(self.polygons):
            self.z_layers = vals
        else:
            messagebox.showerror(
                "Error",
                f"Expected 1 or {len(self.polygons)} values, got {len(vals)}.",
            )
            return
        self._redraw(keep_view=True)

    def _on_export_btn(self, _event):
        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        fp = filedialog.asksaveasfilename(
            title="Save .pol file",
            defaultextension=".pol",
            filetypes=[("Delft3D Polygon", "*.pol"), ("All files", "*.*")],
            parent=root,
        )
        root.destroy()
        if fp:
            write_pol(fp, self.polygons, self.face_x, self.face_y)
            csv_path = write_partition_csv(
                fp, self.polygons, self.cell_counts, self.z_layers
            )
            messagebox.showinfo(
                "Export",
                f"Saved {len(self.polygons)} partitions to:\n{fp}\n\n"
                f"Partition summary CSV:\n{csv_path}"
            )

    def _on_done_btn(self, _event):
        plt.close(self.fig)

    # ----- mouse handler ---------------------------------------------------

    def _on_scroll(self, event):
        """Scroll-wheel zoom — works in every mode including merge/split."""
        if event.inaxes is not self.ax or event.xdata is None:
            return
        factor = 0.80 if event.button == 'up' else 1.25
        x0, y0 = event.xdata, event.ydata
        xlim = self.ax.get_xlim()
        ylim = self.ax.get_ylim()
        self.ax.set_xlim([x0 + (x - x0) * factor for x in xlim])
        self.ax.set_ylim([y0 + (y - y0) * factor for y in ylim])
        self.fig.canvas.draw_idle()

    def _on_click(self, event):
        if event.inaxes is not self.ax or event.xdata is None:
            return
        # Let the matplotlib toolbar (zoom/pan) handle clicks when active
        toolbar = self.fig.canvas.toolbar
        if toolbar is not None and getattr(toolbar, 'mode', '') != '':
            return
        x, y = event.xdata, event.ydata

        if self.mode == 'merge':
            self._click_merge(x, y)
        elif self.mode == 'split':
            self._click_split(x, y, event.button)

    def _click_merge(self, x, y):
        pt = Point(x, y)
        hit = None
        for i, poly in enumerate(self.polygons):
            if poly.contains(pt):
                hit = i
                break
        if hit is None:
            return
        if hit in self.merge_sel:
            self.merge_sel.remove(hit)
        else:
            self.merge_sel.append(hit)
        if len(self.merge_sel) == 2:
            self._do_merge()
        else:
            self._redraw(keep_view=True)

    def _do_merge(self):
        i, j = sorted(self.merge_sel)
        merged = unary_union([self.polygons[i], self.polygons[j]])
        new_z = max(self.z_layers[i], self.z_layers[j])

        # remove high index first
        self.polygons.pop(j)
        self.polygons.pop(i)
        self.z_layers.pop(j)
        self.z_layers.pop(i)

        self.polygons.insert(i, merged)
        self.z_layers.insert(i, new_z)

        self.merge_sel.clear()
        self.mode = 'view'
        self._count_cells()
        self._redraw(keep_view=True)
        print(f"Merged polygon {i} and {j} → new polygon {i}")

    def _click_split(self, x, y, button):
        if button == 3:                       # right-click → execute
            if len(self.split_pts) >= 2:
                self._do_split()
            return
        self.split_pts.append((x, y))
        # draw incrementally
        self.ax.plot(x, y, 'rx', ms=8, zorder=10)
        if len(self.split_pts) > 1:
            p0 = self.split_pts[-2]
            self.ax.plot([p0[0], x], [p0[1], y], 'r-', lw=2, zorder=9)
        self.fig.canvas.draw_idle()

    def _do_split(self):
        if len(self.split_pts) < 2:
            return

        # extend the line well beyond the polygons so it fully crosses
        pts = list(self.split_pts)
        dx = pts[-1][0] - pts[0][0]
        dy = pts[-1][1] - pts[0][1]
        length = np.hypot(dx, dy)
        if length > 0:
            ext = length * 2.0
            ux, uy = dx / length, dy / length
            pts.insert(0, (pts[0][0] - ux * ext, pts[0][1] - uy * ext))
            pts.append((pts[-1][0] + ux * ext, pts[-1][1] + uy * ext))

        line = LineString(pts)
        did_split = False

        for i, poly in enumerate(self.polygons):
            if not line.intersects(poly):
                continue
            try:
                result = split(poly, line)
            except Exception as exc:
                print(f"  split failed on polygon {i}: {exc}")
                continue
            parts = [g for g in result.geoms
                     if g.geom_type == 'Polygon' and g.area > 0]
            if len(parts) < 2:
                continue

            old_z = self.z_layers[i]
            self.polygons.pop(i)
            self.z_layers.pop(i)
            for k, part in enumerate(parts):
                self.polygons.insert(i + k, part)
                self.z_layers.insert(i + k, old_z)
            did_split = True
            print(f"Split polygon {i} into {len(parts)} parts")
            break                                # split one polygon at a time

        if not did_split:
            print("Split line did not fully cross any polygon. "
                  "Make sure the line extends beyond the polygon edges.")

        self.split_pts.clear()
        self.mode = 'view'
        self._count_cells()
        self._redraw(keep_view=True)


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  Delft3D FM  —  Partition Polygon Creator")
    print("=" * 60)

    shp_path, net_path = select_files()
    print(f"Shapefile : {shp_path}")
    print(f"Grid file : {net_path}")

    polygons = read_shapefile(shp_path)
    face_x, face_y = read_grid(net_path)

    editor = PartitionEditor(polygons, face_x, face_y)

    print()
    print("--- Controls ---")
    print("  Merge      Click button → click 2 polygons")
    print("  Split      Click button → left-click points → right-click to cut")
    print("  Z-Layers   Enter layers per polygon (comma-separated or one value)")
    print("  Export      Save .pol file for Delft3D FM partitioning")
    print("  Done       Close the editor")
    print("-" * 40)

    editor.show()


if __name__ == '__main__':
    main()

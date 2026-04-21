"""
D3D_MapTopoBathy.py — Map GeoTIFF DEM to Delft3D Flexible Mesh (_net.nc)
=========================================================================

Interactive tool to sample a georeferenced .tif digital elevation model
onto the nodes of a D-Flow FM unstructured UGRID grid file.

Workflow
--------
1.  GUI file-picker for the .tif DEM and the _net.nc mesh.
2.  Choose a mapping method (closest, averaging, triangulation, IDW).
3.  Set a maximum distance threshold — nodes farther from any raster
    cell than this are assigned NaN.
4.  Gap-filling for any NaN nodes:
      a.  Uniform value
      b.  Linear extrapolation from valid neighbours
      c.  Interactive map editor (Uniform / Gradient / Smooth / Transform)
      d.  A different .tif file
5.  Optional Laplacian smoothing of the transition zone between the
    original DEM mapping and the gap-filled data.
6.  Save the updated _net.nc file (overwrite or save-as).

Dependencies
------------
numpy, scipy, netCDF4, matplotlib (TkAgg), tkinter
One of: rasterio  **or**  GDAL (osgeo)
"""

import os
import sys
import shutil
import numpy as np
import tkinter
from tkinter import filedialog, simpledialog, messagebox

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from matplotlib.widgets import Button, PolygonSelector
from matplotlib.path import Path

from scipy.spatial import cKDTree
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

import netCDF4 as nc4

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


# ═══════════════════════════════════════════════════════════════════════════
#  RASTER  I/O
# ═══════════════════════════════════════════════════════════════════════════

def load_geotiff(filepath):
    """Load a GeoTIFF file.

    Returns
    -------
    data : 2-D ndarray (rows, cols) — float64, nodata → NaN
    xs   : 1-D array — pixel-centre X for each column
    ys   : 1-D array — pixel-centre Y for each row
    """
    # --- try rasterio first ---------------------------------------------------
    try:
        import rasterio
        with rasterio.open(filepath) as src:
            data = src.read(1).astype(np.float64)
            t = src.transform
            nodata = src.nodata
            rows, cols = data.shape
            xs = t.c + (np.arange(cols) + 0.5) * t.a
            ys = t.f + (np.arange(rows) + 0.5) * t.e
            if nodata is not None:
                data[data == nodata] = np.nan
            return data, xs, ys
    except ImportError:
        pass

    # --- try GDAL -------------------------------------------------------------
    try:
        from osgeo import gdal
        gdal.UseExceptions()
        ds = gdal.Open(filepath)
        if ds is None:
            raise RuntimeError(f"GDAL could not open: {filepath}")
        band = ds.GetRasterBand(1)
        data = band.ReadAsArray().astype(np.float64)
        nodata = band.GetNoDataValue()
        gt = ds.GetGeoTransform()
        rows, cols = data.shape
        xs = gt[0] + (np.arange(cols) + 0.5) * gt[1]
        ys = gt[3] + (np.arange(rows) + 0.5) * gt[5]
        ds = None
        if nodata is not None:
            data[data == nodata] = np.nan
        return data, xs, ys
    except ImportError:
        pass

    raise ImportError(
        "Neither rasterio nor GDAL is installed.\n"
        "  Install with:  pip install rasterio   OR   pip install GDAL"
    )


def raster_to_points(data, xs, ys, extent=None, buffer=0):
    """Flatten a raster into (N, 2) coords + (N,) values, dropping NaN.

    Parameters
    ----------
    extent : (xmin, ymin, xmax, ymax) or None
        If given, clip raster pixels to this box (+ *buffer*) first.
    """
    rows, cols = data.shape
    cc, rr = np.meshgrid(np.arange(cols), np.arange(rows))
    rx = xs[cc.ravel()]
    ry = ys[rr.ravel()]
    rz = data.ravel()

    valid = ~np.isnan(rz)

    # Optional spatial clip
    if extent is not None:
        xmin, ymin, xmax, ymax = extent
        xmin -= buffer
        ymin -= buffer
        xmax += buffer
        ymax += buffer
        in_box = (rx >= xmin) & (rx <= xmax) & (ry >= ymin) & (ry <= ymax)
        valid &= in_box

    xy = np.column_stack([rx[valid], ry[valid]])
    vals = rz[valid]
    return xy, vals


# ═══════════════════════════════════════════════════════════════════════════
#  MESH  I/O
# ═══════════════════════════════════════════════════════════════════════════

def load_dfm_mesh(filepath):
    """Load a D-Flow FM UGRID _net.nc mesh.

    Returns
    -------
    node_x, node_y, node_z : 1-D float64 arrays
    face_nodes              : 2-D int32 array  (fill = -1)
    mesh_name               : str  (UGRID topology variable name)
    z_var_name              : str  (node-z variable name or default)
    """
    with nc4.Dataset(filepath, "r") as ds:
        # --- find topology variable ---
        mesh_name = None
        for vname in ds.variables:
            v = ds.variables[vname]
            if getattr(v, "cf_role", None) == "mesh_topology":
                mesh_name = vname
                break
        if mesh_name is None:
            if "mesh2d" in ds.variables:
                mesh_name = "mesh2d"
            else:
                raise ValueError("No UGRID mesh_topology variable found.")

        topo = ds.variables[mesh_name]

        # node coordinates
        coord_names = topo.node_coordinates.split()
        node_x = np.asarray(ds.variables[coord_names[0]][:], dtype=np.float64)
        node_y = np.asarray(ds.variables[coord_names[1]][:], dtype=np.float64)

        # node z (bathymetry) — may not exist yet
        z_var_name = f"{mesh_name}_node_z"
        if z_var_name in ds.variables:
            node_z = np.asarray(ds.variables[z_var_name][:], dtype=np.float64)
            fv = getattr(ds.variables[z_var_name], "_FillValue", -999.0)
            node_z[np.isclose(node_z, fv)] = np.nan
        else:
            node_z = np.full(len(node_x), np.nan)

        # face-node connectivity
        fn_name = topo.face_node_connectivity
        face_nodes = np.asarray(ds.variables[fn_name][:], dtype=np.int32)
        fn_fv = getattr(ds.variables[fn_name], "_FillValue", -999)
        face_nodes[face_nodes == fn_fv] = -1
        start_idx = int(getattr(ds.variables[fn_name], "start_index", 0))
        if start_idx == 1:
            face_nodes[face_nodes >= 0] -= 1

    return node_x, node_y, node_z, face_nodes, mesh_name, z_var_name


def write_updated_mesh(src_path, dst_path, new_node_z,
                       mesh_name="mesh2d", z_var_name="mesh2d_node_z"):
    """Write updated bathymetry into a _net.nc file.

    If *dst_path* differs from *src_path* the source file is copied first,
    preserving every other variable.  Then only ``mesh2d_node_z`` is updated.
    """
    if os.path.abspath(src_path) != os.path.abspath(dst_path):
        shutil.copy2(src_path, dst_path)

    new_z = np.nan_to_num(np.asarray(new_node_z, dtype=np.float64), nan=-999.0)

    with nc4.Dataset(dst_path, "a") as ds:
        if z_var_name in ds.variables:
            ds.variables[z_var_name][:] = new_z
        else:
            node_dim = ds.variables[mesh_name].node_dimension
            zvar = ds.createVariable(
                z_var_name, "f8", (node_dim,), fill_value=-999.0
            )
            zvar.units = "m"
            zvar.standard_name = "altitude"
            zvar.mesh = mesh_name
            zvar.location = "node"
            zvar.coordinates = ds.variables[mesh_name].node_coordinates
            zvar[:] = new_z

    print(f"[SUCCESS] Bathymetry written to: {dst_path}")


# ═══════════════════════════════════════════════════════════════════════════
#  MAPPING  METHODS
# ═══════════════════════════════════════════════════════════════════════════

def _apply_max_dist(vals, node_xy, tree, max_dist):
    """Set vals to NaN wherever the nearest raster pixel exceeds *max_dist*."""
    if max_dist is not None and max_dist > 0:
        dists, _ = tree.query(node_xy, k=1)
        vals[dists > max_dist] = np.nan
    return vals


def map_closest(raster_xy, raster_vals, node_xy, max_dist):
    """Nearest-neighbour: each node gets the value of the closest raster cell."""
    tree = cKDTree(raster_xy)
    dists, idxs = tree.query(node_xy, k=1)
    vals = raster_vals[idxs].copy()
    return _apply_max_dist(vals, node_xy, tree, max_dist)


def map_averaging(raster_xy, raster_vals, node_xy, max_dist, avg_radius):
    """Average all raster cells within *avg_radius* of each mesh node."""
    tree = cKDTree(raster_xy)
    vals = np.full(len(node_xy), np.nan)
    print("    Querying neighbours (this may take a moment) ...")
    results = tree.query_ball_point(node_xy, r=avg_radius)
    for i, neighbours in enumerate(results):
        if len(neighbours) > 0:
            vals[i] = np.nanmean(raster_vals[neighbours])
    return _apply_max_dist(vals, node_xy, tree, max_dist)


def map_triangulation(raster_xy, raster_vals, node_xy, max_dist):
    """Delaunay linear interpolation of the raster onto mesh nodes."""
    MAX_PTS = 5_000_000
    if len(raster_vals) > MAX_PTS:
        print(f"    Subsampling raster from {len(raster_vals):,} to "
              f"{MAX_PTS:,} points for triangulation ...")
        idx = np.random.default_rng(0).choice(
            len(raster_vals), MAX_PTS, replace=False
        )
        raster_xy = raster_xy[idx]
        raster_vals = raster_vals[idx]

    print("    Building Delaunay triangulation ...")
    interp = LinearNDInterpolator(raster_xy, raster_vals)
    vals = interp(node_xy).astype(np.float64)
    tree = cKDTree(raster_xy)
    return _apply_max_dist(vals, node_xy, tree, max_dist)


def map_idw(raster_xy, raster_vals, node_xy, max_dist,
            n_neighbours=8, power=2.0):
    """Inverse Distance Weighting from the *n_neighbours* nearest raster cells."""
    tree = cKDTree(raster_xy)
    k = min(n_neighbours, len(raster_vals))
    dists, idxs = tree.query(node_xy, k=k)
    if k == 1:
        dists = dists[:, np.newaxis]
        idxs = idxs[:, np.newaxis]

    vals = np.full(len(node_xy), np.nan)
    for i in range(len(node_xy)):
        d = dists[i]
        ix = idxs[i]
        valid = np.isfinite(d)
        if not np.any(valid):
            continue
        d = d[valid]
        ix = ix[valid]
        exact = d == 0
        if np.any(exact):
            vals[i] = raster_vals[ix[exact][0]]
        else:
            w = 1.0 / d ** power
            vals[i] = np.dot(w, raster_vals[ix]) / w.sum()

    return _apply_max_dist(vals, node_xy, tree, max_dist)


# ═══════════════════════════════════════════════════════════════════════════
#  GAP  FILLING  (non-interactive)
# ═══════════════════════════════════════════════════════════════════════════

def fill_uniform(node_z, value):
    z = node_z.copy()
    z[np.isnan(z)] = value
    return z


def fill_extrapolate(node_x, node_y, node_z):
    """Linear extrapolation, then nearest for remaining NaN."""
    z = node_z.copy()
    valid = ~np.isnan(z)
    if not np.any(valid):
        print("  [WARNING] No valid values — cannot extrapolate.")
        return z
    pts_valid = np.column_stack([node_x[valid], node_y[valid]])

    # Linear interpolation inside convex hull
    lin = LinearNDInterpolator(pts_valid, z[valid])
    missing = np.isnan(z)
    pts_missing = np.column_stack([node_x[missing], node_y[missing]])
    z[missing] = lin(pts_missing)

    # Nearest for anything still NaN (outside convex hull)
    still_nan = np.isnan(z)
    if np.any(still_nan):
        near = NearestNDInterpolator(pts_valid, node_z[valid])
        pts_nan = np.column_stack([node_x[still_nan], node_y[still_nan]])
        z[still_nan] = near(pts_nan)
    return z


def fill_from_tif(node_x, node_y, node_z, tif_path, method_idx="1",
                  max_dist=None, **kwargs):
    """Fill NaN nodes using a second GeoTIFF."""
    z = node_z.copy()
    nan_mask = np.isnan(z)
    if not np.any(nan_mask):
        return z

    data2, xs2, ys2 = load_geotiff(tif_path)
    extent = (node_x.min(), node_y.min(), node_x.max(), node_y.max())
    r2_xy, r2_vals = raster_to_points(data2, xs2, ys2, extent, buffer=500)
    if len(r2_vals) == 0:
        print("  [WARNING] Second TIF has no valid pixels in mesh extent.")
        return z

    nan_xy = np.column_stack([node_x[nan_mask], node_y[nan_mask]])

    if method_idx == "2":
        fill_vals = map_averaging(r2_xy, r2_vals, nan_xy, max_dist,
                                  kwargs.get("avg_radius", 50))
    elif method_idx == "3":
        fill_vals = map_triangulation(r2_xy, r2_vals, nan_xy, max_dist)
    elif method_idx == "4":
        fill_vals = map_idw(r2_xy, r2_vals, nan_xy, max_dist,
                            kwargs.get("n_neighbours", 8),
                            kwargs.get("idw_power", 2))
    else:
        fill_vals = map_closest(r2_xy, r2_vals, nan_xy, max_dist)

    z[nan_mask] = fill_vals
    return z


# ═══════════════════════════════════════════════════════════════════════════
#  TRANSITION  SMOOTHING
# ═══════════════════════════════════════════════════════════════════════════

def smooth_transitions(node_x, node_y, node_z, gap_mask,
                       radius=50.0, iterations=3):
    """Laplacian smooth in a band around the boundary of *gap_mask*.

    *gap_mask* is True for nodes that were originally NaN and have since
    been filled.  The transition zone includes filled nodes close to
    non-filled nodes and vice-versa.
    """
    z = node_z.copy()
    all_pts = np.column_stack([node_x, node_y])
    tree = cKDTree(all_pts)

    gap_idx = np.where(gap_mask)[0]
    orig_idx = np.where(~gap_mask)[0]
    if len(gap_idx) == 0 or len(orig_idx) == 0:
        return z

    # Find boundary nodes (gap nodes near original nodes and vice versa)
    orig_tree = cKDTree(all_pts[orig_idx])
    dists_g, _ = orig_tree.query(all_pts[gap_idx], k=1)
    border_gap = gap_idx[dists_g < radius * 2]

    gap_tree = cKDTree(all_pts[gap_idx])
    dists_o, _ = gap_tree.query(all_pts[orig_idx], k=1)
    border_orig = orig_idx[dists_o < radius * 2]

    trans_mask = np.zeros(len(node_z), dtype=bool)
    trans_mask[border_gap] = True
    trans_mask[border_orig] = True
    if not np.any(trans_mask):
        return z

    trans_idx = np.where(trans_mask)[0]
    trans_pts = all_pts[trans_idx]
    print(f"    Smoothing {len(trans_idx)} transition nodes ...")

    for _ in range(iterations):
        new_z = z.copy()
        neighbours = tree.query_ball_point(trans_pts, r=radius)
        for j, ni in enumerate(neighbours):
            if len(ni) > 1:
                vals = z[ni]
                ok = ~np.isnan(vals)
                if np.any(ok):
                    new_z[trans_idx[j]] = np.mean(vals[ok])
        z = new_z

    return z


# ═══════════════════════════════════════════════════════════════════════════
#  INTERACTIVE  MAP  EDITOR   (unstructured-mesh adaptation of
#  the Modify_Existing_SpatialFile.py MapEditor)
# ═══════════════════════════════════════════════════════════════════════════

class MeshBathyEditor:
    """Interactive matplotlib editor for node bathymetry on a UGRID mesh.

    Toolbar buttons
    ---------------
    Uniform    — set / add / multiply on all-NaN, polygon, or entire domain.
    Gradient   — linear ramp using a nautical bearing.
    Smooth     — Laplacian spatial average within a radius.
    Transform  — click a node to read its value and replace matching nodes.
    Undo       — revert to the state before the last operation.
    Reset      — revert to the data supplied at construction.
    Done       — close the editor and return the current node_z array.
    """

    _POLY_MSG = (
        "Left-click = add vertex  |  Click 1st vertex / Enter = close  |  "
        "d = discard  |  Esc = cancel"
    )

    # ------------------------------------------------------------------
    def __init__(self, node_x, node_y, node_z, face_nodes=None):
        self.node_x = node_x.copy()
        self.node_y = node_y.copy()
        self.node_z = node_z.copy()
        self._original = node_z.copy()
        self._undo_state = None
        self.face_nodes = face_nodes

        self._mode = None
        self._poly_sel = None
        self._click_cid = None
        self._pending_tool = None
        self._cbar = None

        # Pre-compute triangulation for display
        self._triangles = self._faces_to_triangles()

    # ------------------------------------------------------------------
    #  Public
    # ------------------------------------------------------------------
    def run(self):
        """Open the editor (blocking) and return the final node_z."""
        self._build_figure()
        plt.show(block=True)
        return self.node_z

    # ------------------------------------------------------------------
    #  Triangle helper
    # ------------------------------------------------------------------
    def _faces_to_triangles(self):
        if self.face_nodes is None:
            return None
        tris = []
        for face in self.face_nodes:
            nodes = face[face >= 0]
            n = len(nodes)
            if n == 3:
                tris.append(nodes)
            elif n == 4:
                tris.append([nodes[0], nodes[1], nodes[2]])
                tris.append([nodes[0], nodes[2], nodes[3]])
            elif n > 4:
                for k in range(1, n - 1):
                    tris.append([nodes[0], nodes[k], nodes[k + 1]])
        return np.array(tris, dtype=int) if tris else None

    # ------------------------------------------------------------------
    #  Figure
    # ------------------------------------------------------------------
    def _build_figure(self):
        self.fig = plt.figure(figsize=(14, 10))
        self.fig.patch.set_facecolor("#efefef")
        self.ax = self.fig.add_axes([0.05, 0.14, 0.80, 0.80])
        self._cbar_ax = self.fig.add_axes([0.87, 0.14, 0.02, 0.80])
        self._draw_mesh()
        self._add_buttons()
        self.fig.canvas.mpl_connect("close_event", lambda _: None)

    def _draw_mesh(self):
        self.ax.clear()
        z = self.node_z.copy()
        valid = ~np.isnan(z)
        vmin = float(np.nanmin(z)) if np.any(valid) else 0
        vmax = float(np.nanmax(z)) if np.any(valid) else 1
        if vmin == vmax:
            vmax = vmin + 1.0

        if self._triangles is not None:
            mask = np.any(np.isnan(z[self._triangles]), axis=1)
            tri = Triangulation(self.node_x, self.node_y,
                                self._triangles, mask=mask)
            self._img = self.ax.tripcolor(
                tri, z, cmap="terrain", shading="gouraud",
                vmin=vmin, vmax=vmax,
            )
        else:
            self._img = self.ax.scatter(
                self.node_x, self.node_y, c=z, s=1,
                cmap="terrain", vmin=vmin, vmax=vmax,
            )

        # Mark NaN nodes
        nan_mask = np.isnan(self.node_z)
        if np.any(nan_mask):
            self.ax.plot(
                self.node_x[nan_mask], self.node_y[nan_mask],
                "rx", markersize=3, alpha=0.5,
                label=f"NaN ({nan_mask.sum():,} nodes)",
            )
            self.ax.legend(loc="upper right", fontsize=8)

        if self._cbar is not None:
            try:
                self._cbar.remove()
            except Exception:
                pass
        self._cbar_ax.clear()
        self._cbar = self.fig.colorbar(self._img, cax=self._cbar_ax)
        self._cbar.set_label("Elevation (m)", fontsize=9)

        self.ax.set_xlabel("Easting (m)")
        self.ax.set_ylabel("Northing (m)")
        self.ax.set_aspect("equal")
        self._update_title()
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def _update_title(self, extra=""):
        nan_count = int(np.isnan(self.node_z).sum())
        subtitle = extra if extra else "Select a tool from the buttons below."
        self.ax.set_title(
            f"Mesh Bathymetry Editor  |  NaN nodes: {nan_count:,}\n{subtitle}",
            fontsize=10,
        )
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def _refresh(self):
        self._draw_mesh()

    def _save_undo(self):
        self._undo_state = self.node_z.copy()

    # ------------------------------------------------------------------
    #  Buttons
    # ------------------------------------------------------------------
    def _add_buttons(self):
        y, h = 0.025, 0.065
        defs = [
            ("uniform",   [0.03, y, 0.08, h],  "#4a90d9", "Uniform"),
            ("gradient",  [0.12, y, 0.08, h],  "#8e44ad", "Gradient"),
            ("smooth",    [0.21, y, 0.075, h], "#27ae60", "Smooth"),
            ("transform", [0.295, y, 0.09, h], "#c0392b", "Transform"),
            ("undo",      [0.50, y, 0.07, h],  "#7f8c8d", "Undo"),
            ("reset",     [0.58, y, 0.07, h],  "#7f8c8d", "Reset"),
            ("done",      [0.78, y, 0.09, h],  "#16a085", "Done"),
        ]
        self._btns = {}
        for key, pos, colour, label in defs:
            bax = self.fig.add_axes(pos)
            btn = Button(bax, label, color=colour, hovercolor="#f0d060")
            btn.label.set_fontsize(9)
            btn.label.set_color("white")
            self._btns[key] = btn

        self._btns["uniform"].on_clicked(self._activate_uniform)
        self._btns["gradient"].on_clicked(self._activate_gradient)
        self._btns["smooth"].on_clicked(self._activate_smooth)
        self._btns["transform"].on_clicked(self._activate_transform)
        self._btns["undo"].on_clicked(self._do_undo)
        self._btns["reset"].on_clicked(self._do_reset)
        self._btns["done"].on_clicked(lambda _: plt.close(self.fig))

    # ------------------------------------------------------------------
    #  Polygon selector
    # ------------------------------------------------------------------
    def _attach_polygon_selector(self):
        self._detach_polygon_selector()
        try:
            self._poly_sel = PolygonSelector(
                self.ax, self._on_polygon_complete, useblit=True,
                props=dict(color="cyan", linestyle="-", linewidth=2, alpha=0.85),
                handle_props=dict(marker="o", markersize=6,
                                  color="white", alpha=0.90),
            )
        except TypeError:  # older matplotlib
            self._poly_sel = PolygonSelector(
                self.ax, self._on_polygon_complete, useblit=True,
                lineprops=dict(color="cyan", linestyle="-", linewidth=2,
                               alpha=0.85),
                markerprops=dict(marker="o", markersize=6,
                                 color="white", alpha=0.90),
            )

    def _detach_polygon_selector(self):
        if self._poly_sel is not None:
            try:
                self._poly_sel.disconnect_events()
                self._poly_sel.set_visible(False)
            except Exception:
                pass
            self._poly_sel = None

    def _poly_node_mask(self, verts):
        path = Path(verts)
        pts = np.column_stack([self.node_x, self.node_y])
        return path.contains_points(pts)

    def _on_polygon_complete(self, verts):
        if len(verts) < 3:
            return
        mask = self._poly_node_mask(verts)
        self._detach_polygon_selector()
        if mask.sum() == 0:
            self._update_title("Polygon contained no nodes.  Try again.")
            return
        tool = self._pending_tool
        self._pending_tool = None
        self._mode = None
        if tool == "uniform":
            self._apply_uniform(mask)
        elif tool == "gradient":
            self._apply_gradient(mask)
        elif tool == "smooth":
            self._apply_smooth(mask)

    def _cancel_active(self):
        self._detach_polygon_selector()
        if self._click_cid is not None:
            try:
                self.fig.canvas.mpl_disconnect(self._click_cid)
            except Exception:
                pass
            self._click_cid = None
        self._pending_tool = None
        self._mode = None

    # ------------------------------------------------------------------
    #  Uniform tool
    # ------------------------------------------------------------------
    def _activate_uniform(self, _event):
        self._cancel_active()
        scope = simpledialog.askstring(
            "Uniform",
            "Apply to:\n  1 = all NaN nodes\n"
            "  2 = draw polygon\n  3 = entire domain",
            initialvalue="1",
        )
        if scope is None:
            return
        scope = scope.strip()
        if scope == "2":
            self._pending_tool = "uniform"
            self._mode = "poly"
            self._attach_polygon_selector()
            self._update_title("Uniform (polygon): " + self._POLY_MSG)
        elif scope == "3":
            self._apply_uniform(np.ones(len(self.node_z), dtype=bool))
        else:
            nan_m = np.isnan(self.node_z)
            if not np.any(nan_m):
                messagebox.showinfo("Uniform", "No NaN nodes to fill.")
                return
            self._apply_uniform(nan_m)

    def _apply_uniform(self, mask):
        mode = simpledialog.askstring(
            "Uniform",
            "Operation:\n  set = replace values\n"
            "  add = add to values\n  mul = multiply values",
            initialvalue="set",
        )
        if mode is None:
            return
        mode = mode.strip().lower()
        val_s = simpledialog.askstring("Uniform", "Enter value:")
        if val_s is None:
            return
        try:
            val = float(val_s)
        except ValueError:
            messagebox.showerror("Uniform", "Invalid number.")
            return
        self._save_undo()
        if mode == "add":
            self.node_z[mask] += val
        elif mode == "mul":
            self.node_z[mask] *= val
        else:
            self.node_z[mask] = val
        self._refresh()
        self._update_title(f"Uniform ({mode} {val}) → {mask.sum():,} nodes")

    # ------------------------------------------------------------------
    #  Gradient tool
    # ------------------------------------------------------------------
    def _activate_gradient(self, _event):
        self._cancel_active()
        scope = simpledialog.askstring(
            "Gradient",
            "Apply to:\n  1 = all NaN nodes\n  2 = draw polygon",
            initialvalue="1",
        )
        if scope is None:
            return
        if scope.strip() == "2":
            self._pending_tool = "gradient"
            self._mode = "poly"
            self._attach_polygon_selector()
            self._update_title("Gradient (polygon): " + self._POLY_MSG)
        else:
            nan_m = np.isnan(self.node_z)
            if not np.any(nan_m):
                messagebox.showinfo("Gradient", "No NaN nodes.")
                return
            self._apply_gradient(nan_m)

    def _apply_gradient(self, mask):
        minv_s = simpledialog.askstring("Gradient", "Minimum value:")
        if minv_s is None:
            return
        maxv_s = simpledialog.askstring("Gradient", "Maximum value:")
        if maxv_s is None:
            return
        bear_s = simpledialog.askstring(
            "Gradient",
            "Bearing (0=N, 90=E, 180=S, 270=W)\n"
            "Values increase toward this direction.",
            initialvalue="0",
        )
        if bear_s is None:
            return
        try:
            minv = float(minv_s)
            maxv = float(maxv_s)
            bearing = float(bear_s) % 360.0
        except ValueError:
            messagebox.showerror("Gradient", "Invalid number.")
            return

        th = np.radians(bearing)
        proj = self.node_x * np.sin(th) + self.node_y * np.cos(th)
        p_vals = proj[mask]
        pmin, pmax = p_vals.min(), p_vals.max()

        self._save_undo()
        if pmax == pmin:
            self.node_z[mask] = maxv
        else:
            norm = (p_vals - pmin) / (pmax - pmin)
            self.node_z[mask] = minv + (maxv - minv) * norm
        self._refresh()
        self._update_title(
            f"Gradient {minv}→{maxv}  bearing {bearing:.0f}°  "
            f"({mask.sum():,} nodes)"
        )

    # ------------------------------------------------------------------
    #  Smooth tool  (Laplacian on unstructured mesh)
    # ------------------------------------------------------------------
    def _activate_smooth(self, _event):
        self._cancel_active()
        scope = simpledialog.askstring(
            "Smooth",
            "Apply to:\n  1 = entire domain\n  2 = draw polygon",
            initialvalue="1",
        )
        if scope is None:
            return
        if scope.strip() == "2":
            self._pending_tool = "smooth"
            self._mode = "poly"
            self._attach_polygon_selector()
            self._update_title("Smooth (polygon): " + self._POLY_MSG)
        else:
            self._apply_smooth(np.ones(len(self.node_z), dtype=bool))

    def _apply_smooth(self, mask):
        radius_s = simpledialog.askstring(
            "Smooth", "Smoothing radius (m):", initialvalue="50"
        )
        if radius_s is None:
            return
        iters_s = simpledialog.askstring(
            "Smooth", "Iterations:", initialvalue="3"
        )
        if iters_s is None:
            return
        try:
            radius = float(radius_s)
            iters = int(iters_s)
        except ValueError:
            messagebox.showerror("Smooth", "Invalid input.")
            return

        self._save_undo()
        tree = cKDTree(np.column_stack([self.node_x, self.node_y]))
        z = self.node_z.copy()
        idxs = np.where(mask)[0]
        pts = np.column_stack([self.node_x[idxs], self.node_y[idxs]])

        for _ in range(iters):
            new_z = z.copy()
            nbrs = tree.query_ball_point(pts, r=radius)
            for j, ni in enumerate(nbrs):
                if len(ni) > 1:
                    vals = z[ni]
                    ok = ~np.isnan(vals)
                    if np.any(ok):
                        new_z[idxs[j]] = np.mean(vals[ok])
            z = new_z

        self.node_z = z
        self._refresh()
        self._update_title(f"Smooth (r={radius} m, {iters} iters) applied")

    # ------------------------------------------------------------------
    #  Transform tool  (click-to-change)
    # ------------------------------------------------------------------
    def _activate_transform(self, _event):
        self._cancel_active()
        self._mode = "transform"
        self._click_cid = self.fig.canvas.mpl_connect(
            "button_press_event", self._on_transform_click
        )
        self._update_title("Transform: click any node to read its value")

    def _on_transform_click(self, event):
        if event.inaxes is not self.ax or event.button != 1:
            return
        # Find closest node to click
        dists = np.hypot(self.node_x - event.xdata,
                         self.node_y - event.ydata)
        idx = int(np.argmin(dists))
        val = self.node_z[idx]

        proceed = messagebox.askyesno(
            "Transform",
            f"Nearest node #{idx}\n"
            f"Value = {val:.6g}\n\nProceed?",
        )
        if not proceed:
            return

        scope_s = simpledialog.askstring(
            "Transform",
            "Scope:\n  1 = All nodes with this value\n"
            "  2 = Only NaN nodes",
            initialvalue="1",
        )
        if scope_s is None:
            return

        tol_s = simpledialog.askstring(
            "Transform", "Tolerance (0 = exact match):", initialvalue="0"
        )
        if tol_s is None:
            return
        newval_s = simpledialog.askstring(
            "Transform", "New value:", initialvalue=str(val)
        )
        if newval_s is None:
            return
        try:
            tol = float(tol_s)
            newval = float(newval_s)
        except ValueError:
            messagebox.showerror("Transform", "Invalid number.")
            return

        if scope_s.strip() == "2":
            match = np.isnan(self.node_z)
        elif np.isnan(val):
            match = np.isnan(self.node_z)
        else:
            if tol > 0:
                match = np.abs(self.node_z - val) <= tol
            else:
                eps = max(abs(val) * 1e-9, 1e-12)
                match = np.abs(self.node_z - val) <= eps

        n = int(match.sum())
        if not messagebox.askyesno(
            "Transform", f"{n:,} nodes will be set to {newval:.6g}.\nConfirm?"
        ):
            return

        self._save_undo()
        self.node_z[match] = newval
        self._cancel_active()
        self._refresh()
        self._update_title(f"Transform: {n:,} nodes → {newval:.6g}")

    # ------------------------------------------------------------------
    #  Undo / Reset
    # ------------------------------------------------------------------
    def _do_undo(self, _event):
        if self._undo_state is None:
            messagebox.showinfo("Undo", "Nothing to undo.")
            return
        self.node_z = self._undo_state.copy()
        self._undo_state = None
        self._refresh()
        self._update_title("Undo applied.")

    def _do_reset(self, _event):
        if not messagebox.askyesno("Reset", "Discard all changes?"):
            return
        self._save_undo()
        self.node_z = self._original.copy()
        self._refresh()
        self._update_title("Reset to original.")


# ═══════════════════════════════════════════════════════════════════════════
#  OUTPUT  FILENAME  HELPER
# ═══════════════════════════════════════════════════════════════════════════

import re as _re

def _next_output_path(nc_path):
    """Return the lowest-numbered *_NNN_net.nc* path not already on disk.

    Scans the directory of *nc_path* for any filename containing the pattern
    ``_\d{3}_net.nc`` and picks the first integer (000, 001, …) that is not
    already represented, regardless of the file stem.
    """
    dirpath = os.path.dirname(nc_path) or "."
    basename = os.path.basename(nc_path)
    # Strip the trailing _net.nc (or .nc) to get the stem
    if basename.lower().endswith("_net.nc"):
        stem = basename[:-7]
    else:
        stem = os.path.splitext(basename)[0]

    # Collect all 3-digit numbers already used in the directory
    used = set()
    pat = _re.compile(r'_(\d{3})_net\.nc$', _re.IGNORECASE)
    for fname in os.listdir(dirpath):
        m = pat.search(fname)
        if m:
            used.add(int(m.group(1)))

    for i in range(1000):
        if i not in used:
            return os.path.join(dirpath, f"{stem}_{i:03d}_net.nc")
    raise RuntimeError("All numbered slots 000-999 are already in use.")


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN  WORKFLOW
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 64)
    print("  D3D_MapTopoBathy")
    print("  Map GeoTIFF DEM  →  Delft3D Flexible Mesh (_net.nc)")
    print("=" * 64)

    # ── 1. File selection ─────────────────────────────────────────────
    root = tkinter.Tk()
    root.withdraw()

    tif_path = filedialog.askopenfilename(
        title="Select GeoTIFF DEM file",
        initialdir=SCRIPT_DIR,
        filetypes=[("GeoTIFF", "*.tif *.tiff"), ("All files", "*.*")],
    )
    if not tif_path:
        print("No DEM selected — exiting.")
        root.destroy()
        return

    nc_path = filedialog.askopenfilename(
        title="Select D-Flow FM grid file (_net.nc)",
        initialdir=SCRIPT_DIR,
        filetypes=[("NetCDF mesh", "*_net.nc *.nc"), ("All files", "*.*")],
    )
    if not nc_path:
        print("No mesh selected — exiting.")
        root.destroy()
        return
    root.destroy()

    # ── 2. Load mesh ──────────────────────────────────────────────────
    print(f"\n  Mesh : {os.path.basename(nc_path)}")
    node_x, node_y, node_z, face_nodes, mesh_name, z_var = load_dfm_mesh(nc_path)
    print(f"    Nodes : {len(node_x):,}")
    print(f"    Faces : {face_nodes.shape[0]:,}")
    print(f"    X range : {node_x.min():.2f} – {node_x.max():.2f}")
    print(f"    Y range : {node_y.min():.2f} – {node_y.max():.2f}")
    mesh_extent = (node_x.min(), node_y.min(), node_x.max(), node_y.max())

    # ── 3. Load raster (clip to mesh extent) ──────────────────────────
    print(f"\n  DEM  : {os.path.basename(tif_path)}")
    raster_data, raster_xs, raster_ys = load_geotiff(tif_path)
    print(f"    Shape : {raster_data.shape}")
    print(f"    X range : {raster_xs.min():.2f} – {raster_xs.max():.2f}")
    print(f"    Y range : {raster_ys.min():.2f} – {raster_ys.max():.2f}")

    # Check overlap
    rast_extent = (raster_xs.min(), raster_ys.min(),
                   raster_xs.max(), raster_ys.max())
    no_overlap = (mesh_extent[2] < rast_extent[0] or
                  mesh_extent[0] > rast_extent[2] or
                  mesh_extent[3] < rast_extent[1] or
                  mesh_extent[1] > rast_extent[3])
    if no_overlap:
        print("\n  [WARNING] Mesh and raster extents do NOT overlap!")
        print("  Check that both datasets use the same coordinate system.")
        if not messagebox.askyesno("Warning",
                                   "Mesh and raster extents do not overlap.\n"
                                   "Continue anyway?"):
            return

    buf = max(mesh_extent[2] - mesh_extent[0],
              mesh_extent[3] - mesh_extent[1]) * 0.05
    raster_xy, raster_vals = raster_to_points(
        raster_data, raster_xs, raster_ys, mesh_extent, buffer=buf
    )
    print(f"    Valid pixels in mesh area : {len(raster_vals):,}")
    if len(raster_vals) == 0:
        print("  [ERROR] No raster data covers the mesh.  Exiting.")
        return

    # ── 4. Mapping parameters ─────────────────────────────────────────
    root2 = tkinter.Tk()
    root2.withdraw()

    method = simpledialog.askstring(
        "Mapping Method",
        "Select mapping method:\n"
        "  1 = Closest value\n"
        "  2 = Averaging nearby values\n"
        "  3 = Triangulation (linear)\n"
        "  4 = Inverse Distance Weighting (IDW)",
        initialvalue="1",
    )
    if method is None:
        root2.destroy()
        return
    method = method.strip()

    dist_s = simpledialog.askstring(
        "Distance Threshold",
        "Max distance (m) to nearest raster cell.\n"
        "Nodes farther than this receive NaN.\n"
        "(0 = no threshold)",
        initialvalue="0",
    )
    if dist_s is None:
        root2.destroy()
        return
    max_dist = float(dist_s) if float(dist_s) > 0 else None

    # Method-specific parameters
    avg_radius = 50.0
    n_neighbours = 8
    idw_power = 2.0
    if method == "2":
        s = simpledialog.askstring("Averaging", "Averaging radius (m):",
                                   initialvalue="50")
        if s:
            avg_radius = float(s)
    elif method == "4":
        s = simpledialog.askstring("IDW", "Number of neighbours:",
                                   initialvalue="8")
        if s:
            n_neighbours = int(s)
        s = simpledialog.askstring("IDW", "Power parameter:",
                                   initialvalue="2")
        if s:
            idw_power = float(s)

    root2.destroy()

    # ── 5. Perform mapping ────────────────────────────────────────────
    method_names = {"1": "Closest", "2": "Averaging",
                    "3": "Triangulation", "4": "IDW"}
    print(f"\n  Mapping with method: {method_names.get(method, method)} ...")

    node_xy = np.column_stack([node_x, node_y])

    if method == "2":
        new_z = map_averaging(raster_xy, raster_vals, node_xy,
                              max_dist, avg_radius)
    elif method == "3":
        new_z = map_triangulation(raster_xy, raster_vals, node_xy, max_dist)
    elif method == "4":
        new_z = map_idw(raster_xy, raster_vals, node_xy, max_dist,
                        n_neighbours, idw_power)
    else:
        new_z = map_closest(raster_xy, raster_vals, node_xy, max_dist)

    nan_count = int(np.isnan(new_z).sum())
    mapped_count = len(new_z) - nan_count
    print(f"    Mapped  : {mapped_count:,} nodes")
    print(f"    NaN     : {nan_count:,} nodes")

    # ── 6. Gap filling  (loop until no NaN or user accepts remaining) ─
    gap_mask = np.isnan(new_z).copy()

    while True:
        nan_count = int(np.isnan(new_z).sum())
        if nan_count == 0:
            break

        root3 = tkinter.Tk()
        root3.withdraw()
        fill = simpledialog.askstring(
            "Gap Filling",
            f"{nan_count:,} nodes still have no value.\n"
            "Fill gaps with:\n"
            "  1 = Uniform value\n"
            "  2 = Linear extrapolation from neighbours\n"
            "  3 = Interactive map editor\n"
            "  4 = Different .tif file\n"
            "  5 = Accept remaining NaN / -999 and continue",
            initialvalue="1",
        )
        if fill is None:
            fill = "5"
        fill = fill.strip()

        if fill == "1":
            val_s = simpledialog.askstring(
                "Uniform Fill", "Fill value:", initialvalue="0"
            )
            root3.destroy()
            if val_s:
                new_z = fill_uniform(new_z, float(val_s))
                print(f"    Filled {nan_count:,} nodes with {val_s}")

        elif fill == "2":
            root3.destroy()
            print("    Extrapolating ...")
            new_z = fill_extrapolate(node_x, node_y, new_z)
            rem = int(np.isnan(new_z).sum())
            print(f"    Remaining NaN : {rem:,}")

        elif fill == "3":
            root3.destroy()
            print("    Opening interactive editor ...")
            editor = MeshBathyEditor(node_x, node_y, new_z, face_nodes)
            new_z = editor.run()
            rem = int(np.isnan(new_z).sum())
            print(f"    Editor closed.  Remaining NaN : {rem:,}")

        elif fill == "4":
            tif_fill_path = filedialog.askopenfilename(
                title="Select GeoTIFF for gap filling",
                initialdir=os.path.dirname(tif_path),
                filetypes=[("GeoTIFF", "*.tif *.tiff"), ("All", "*.*")],
            )
            root3.destroy()
            if tif_fill_path:
                print(f"    Loading DEM : {os.path.basename(tif_fill_path)}")
                new_z = fill_from_tif(
                    node_x, node_y, new_z, tif_fill_path,
                    method_idx=method, max_dist=max_dist,
                    avg_radius=avg_radius, n_neighbours=n_neighbours,
                    idw_power=idw_power,
                )
                rem = int(np.isnan(new_z).sum())
                print(f"    Remaining NaN : {rem:,}")

        else:  # "5" — user accepts remaining NaN
            root3.destroy()
            print(f"    {nan_count:,} NaN nodes accepted — continuing.")
            break

    # ── 7. Transition smoothing ───────────────────────────────────────
    filled = gap_mask & ~np.isnan(new_z)
    filled_count = int(filled.sum())
    if filled_count > 0:
        root4 = tkinter.Tk()
        root4.withdraw()
        do_smooth = messagebox.askyesno(
            "Smooth Transitions",
            f"Smooth the transition between original DEM data\n"
            f"and gap-filled data ({filled_count:,} filled nodes)?",
        )
        if do_smooth:
            rad_s = simpledialog.askstring(
                "Smoothing", "Smoothing radius (m):", initialvalue="50"
            )
            it_s = simpledialog.askstring(
                "Smoothing", "Iterations:", initialvalue="3"
            )
            if rad_s and it_s:
                print("    Smoothing transitions ...")
                new_z = smooth_transitions(
                    node_x, node_y, new_z, gap_mask,
                    radius=float(rad_s), iterations=int(it_s),
                )
                print("    Done.")
        root4.destroy()

    # ── 8. Save ───────────────────────────────────────────────────────
    auto_path = _next_output_path(nc_path)
    root5 = tkinter.Tk()
    root5.withdraw()
    save_choice = simpledialog.askstring(
        "Save Output",
        f"Choose output option:\n"
        f"  1 = Overwrite original file\n"
        f"       ({os.path.basename(nc_path)})\n"
        f"  2 = Auto-numbered copy\n"
        f"       ({os.path.basename(auto_path)})\n"
        f"  3 = Custom save-as (file browser)",
        initialvalue="2",
    )
    if save_choice is None:
        root5.destroy()
        print("  Save cancelled.")
        return
    save_choice = save_choice.strip()

    if save_choice == "1":
        out_path = nc_path
    elif save_choice == "3":
        out_path = filedialog.asksaveasfilename(
            title="Save mapped mesh as ...",
            initialdir=os.path.dirname(nc_path),
            initialfile=os.path.basename(auto_path),
            defaultextension=".nc",
            filetypes=[("NetCDF", "*.nc"), ("All", "*.*")],
        )
    else:
        out_path = auto_path
    root5.destroy()

    if not out_path:
        print("  Save cancelled.")
        return

    write_updated_mesh(nc_path, out_path, new_z, mesh_name, z_var)

    # ── 9. Final preview ──────────────────────────────────────────────
    print("\n  Displaying final result ...")
    fig, ax = plt.subplots(figsize=(12, 8))
    z_plot = new_z.copy()
    valid = ~np.isnan(z_plot)
    vmin = float(np.nanmin(z_plot)) if np.any(valid) else 0
    vmax = float(np.nanmax(z_plot)) if np.any(valid) else 1
    if vmin == vmax:
        vmax = vmin + 1.0

    # Build triangulation for display
    tris = []
    for face in face_nodes:
        nodes = face[face >= 0]
        n = len(nodes)
        if n == 3:
            tris.append(nodes)
        elif n == 4:
            tris.append([nodes[0], nodes[1], nodes[2]])
            tris.append([nodes[0], nodes[2], nodes[3]])
        elif n > 4:
            for k in range(1, n - 1):
                tris.append([nodes[0], nodes[k], nodes[k + 1]])
    if tris:
        tris_arr = np.array(tris, dtype=int)
        mask = np.any(np.isnan(z_plot[tris_arr]), axis=1)
        tri = Triangulation(node_x, node_y, tris_arr, mask=mask)
        ax.tripcolor(tri, z_plot, cmap="terrain", shading="gouraud",
                     vmin=vmin, vmax=vmax)
    else:
        ax.scatter(node_x, node_y, c=z_plot, s=1, cmap="terrain",
                   vmin=vmin, vmax=vmax)

    ax.set_aspect("equal")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.set_title(f"Mapped Bathymetry — {os.path.basename(out_path)}")
    sm = plt.cm.ScalarMappable(cmap="terrain",
                               norm=plt.Normalize(vmin=vmin, vmax=vmax))
    fig.colorbar(sm, ax=ax, label="Elevation (m)")
    plt.tight_layout()
    plt.show()

    print("\n  Done.\n")


if __name__ == "__main__":
    main()

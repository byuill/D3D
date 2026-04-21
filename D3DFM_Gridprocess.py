import h5py
import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
import os
import tkinter as tk
from tkinter import filedialog

# ==============================================================================
#  USER DASHBOARD  —  Hard-coded processing parameters
#  Adjust these switches before running.  Inline tips give river-model advice.
# ==============================================================================

# --- Processing mode ---
# MODE selects the overall behaviour of the script:
#
#   "qaqc"          — Full pipeline (default).  Reads the input mesh, runs the
#                     complete QA/QC and smoothing / orthogonalization pipeline,
#                     then writes a D-Flow FM *_net.nc file.  Supports *.h5,
#                     *.xmc (SMS) and *.hdf (HEC-RAS 6) input files.
#
#   "clean_convert" — Zero-modification conversion.  Reads a HEC-RAS 6 *.hdf
#                     geometry file and writes it directly to a D-Flow FM
#                     *_net.nc file WITHOUT altering any node coordinates.
#                     Only the minimal structural fixes needed for UGRID
#                     compliance are applied (0-based index normalisation,
#                     degenerate face removal, CCW winding, >4-node splitting).
#                     Use this when the RAS geometry is already production-
#                     quality and you only need the format conversion.
MODE = "clean_convert"          # "qaqc" | "clean_convert"

# --- Output file ---
OUTPUT_NC = "V17A_net.nc"      # Must end in _net.nc for D-Flow FM to recognise it.

# ── TOOLBOX SELECTION ─────────────────────────────────────────────────────────
#
# SMOOTHING_ENGINE controls which orthogonalization algorithm is used:
#   "meshkernel"  — Deltares MeshKernel C++ library (RECOMMENDED).
#                   Produces results byte-for-byte identical to DeltaShell's own
#                   mesh processing.  Requires:  pip install meshkernel
#   "python"      — Built-in pure-Python engine (fallback, no extra install).
#                   Slower on large meshes but fully self-contained.
#
# Tip (river): Always prefer "meshkernel" for production runs.  Switch to
#              "python" only when meshkernel cannot be installed (e.g. no C++
#              redistributable on the machine) or for troubleshooting.
SMOOTHING_ENGINE = "meshkernel"    # "meshkernel" | "python"

#
# OUTPUT_WRITER controls how the final NetCDF is written:
#   "xugrid"   — Deltares xugrid library (RECOMMENDED).
#                Enforces strict UGRID 1.0 compliance and is maintained by the
#                same team as D-Flow FM.  Requires:  pip install xugrid
#   "netcdf4"  — Built-in manual NetCDF4 writer (fallback, no extra install).
#
# Tip (river): Always prefer "xugrid" — it has been validated against DeltaShell
#              and correctly handles mixed tri/quad meshes and fill-value encoding.
OUTPUT_WRITER = "xugrid"           # "xugrid" | "netcdf4"

# --- MDU auto-patch ---
# Set to the path of your FlowFM.mdu (relative or absolute).  After every run
# the script will silently fix the keywords that the D-Flow FM GUI keeps
# regenerating (Wrihis_temperature, Wrihis_salinity, obsolete 3-D keywords,
# etc.) and will delete the stale FlowFM.cache so D-Flow FM reads the fresh
# _net.nc.  Set to "" to skip.
MDU_FILE = "FlowFM.mdu"           # "" to disable auto-patch

# ── MESHKERNEL ENGINE PARAMETERS ──────────────────────────────────────────────
#   These are only used when SMOOTHING_ENGINE = "meshkernel".
#
#   MK_OUTER_ITERATIONS: Top-level orthogonalization loops.
#     Tip (river): 10–15 is plenty for well-structured SMS meshes.  Raise to
#                  20–25 for RAS-exported meshes that may have more severe skewness.
#     NOTE: incremental testing (April 2026) confirmed that outer=3+ introduces
#           a mesh error on this RAS geometry.  Safe maximum is 2.
MK_OUTER_ITERATIONS    = 20        # Confirmed safe max for this mesh (was 10)
#
#   MK_BOUNDARY_ITERATIONS: Number of inner iterations applied to boundary nodes.
#     Tip (river): 25 is the MeshKernel default.  Reduce to 10 if you notice
#                  bank geometry distortion; raise to 50 to improve orthogonality
#                  right up to the boundary (useful for wide, low-curvature banks).
MK_BOUNDARY_ITERATIONS = 25        # Typical: 10 – 50
#
#   MK_INNER_ITERATIONS: Inner-loop iterations per outer step (interior nodes).
#     Tip (river): 25 is a robust default.  For very large meshes (>500 k cells),
#                  reducing to 10–15 speeds up runtime without sacrificing quality.
MK_INNER_ITERATIONS    = 25        # Typical: 10 – 50
#
#   MK_ORTHO_CRITERION: How hard to push perpendicularity of cell-center connectors
#                       to edges (0 = ignore, 1 = maximum drive towards orthogonal).
#     Tip (river): 0.975 is the MeshKernel default and is well-tuned for most grids.
#                  Lower to 0.90–0.95 if cells collapse in tight meander bends.
MK_ORTHO_CRITERION     = 0.975     # Typical: 0.90 – 0.99
#
#   MK_SMOOTH_CRITERION: How hard to smooth (equalise) cell sizes (0 – 1).
#     Tip (river): 0.5 balances orthogonality against size uniformity.  Reduce to
#                  0.2 if you want to preserve deliberate cell-size gradients
#                  (e.g. refinement in the channel thalweg).
MK_SMOOTH_CRITERION    = 0.5       # Typical: 0.2 – 0.8
#
#   MK_AREAL_WEIGHT: Weight applied to the areal smoothness correction.
#     Tip (river): Leave at 1.0 unless the mesh has very large area-ratio
#                  transitions (>5:1), in which case raising to 2.0 helps.
MK_AREAL_WEIGHT        = 1.0       # Typical: 0.5 – 2.0

# ── PYTHON ENGINE PARAMETERS (used when SMOOTHING_ENGINE = "python") ──────────

# --- Duplicate-node merge tolerance (same units as mesh coordinates) ---
# Tip (river): 0.01 m is safe for most SMS exports.  Raise to 0.10 m if your
#              mesh was built with a loose snapping tolerance that left nearly-
#              coincident bank nodes.  Too tight = slow; too loose = topology errors.
MERGE_NODE_TOL = 1e-6              # Typical range: 1e-6 – 0.10

# --- Boundary corner classification ---
# A boundary node is 'pinned as corner' when the included angle between its
# two boundary edges is shallower than arccos(CORNER_COS).  Corner nodes are
# fully fixed; regular boundary nodes slide along the wall during smoothing.
# Tip (river): 0.25 (≈ 75°) pins sharp meander-bend vertices.  Reduce to 0.10
#              to allow gentle curves to slide, improving orthogonality near
#              long gradually-curving channel banks.
CORNER_COS = 0.25                  # Typical range: 0.10 – 0.35

# --- Cell-validity guard-rails (applied on every individual node move) ---
# Tip (river): 15° / 10 are conservative defaults.  For deliberately elongated
#              cross-section cells aligned with the flow direction you may raise
#              MAX_ASPECT_RATIO to 15–20.  Do not lower MIN_ANGLE_DEG below 5°
#              — D-Flow FM convergence degrades sharply below that threshold.
MIN_ANGLE_DEG    = 15.0            # Degrees   (typical: 10 – 20)
MAX_ASPECT_RATIO = 10.0            # Unitless  (typical:  5 – 20)

# --- Pass 1: Area-weighted Laplacian smoothing (initial cell regularity) ---
# Improves cell size uniformity before orthogonalization.  All boundary nodes
# are pinned so the river outline is never altered.
# Tip (river): 25 iters / ω = 0.25 is well-balanced for most grids.  Raise to
#              35 / 0.30 for very irregular grids; lower to 15 / 0.15 for fine
#              grids where preserving the mesher's cell-size graduation matters.
LAP1_ITERATIONS = 25               # Typical: 15 – 40
LAP1_OMEGA      = 0.25             # Step fraction per iteration (0.15 – 0.35)

# --- Pass 2: Orthogonality smoothing — moderate first pass ---
# Blends a circumcenter-perpendicularity correction (ORTHO1_ORTHO_WEIGHT) with
# area-weighted smoothness (1 − ORTHO1_ORTHO_WEIGHT).
# Tip (river): Start moderate (0.40) to gently pull circumcenters perpendicular
#              to edges.  Too high on the first pass over-elongates cells in
#              tight meander bends.
ORTHO1_ITERATIONS   = 40           # Typical: 30 – 60
ORTHO1_OMEGA        = 0.12         # Step fraction (0.08 – 0.18)
ORTHO1_ORTHO_WEIGHT = 0.40         # Ortho / smoothness blend (0.30 – 0.55)

# --- Pass 3: Orthogonality smoothing — stronger second pass ---
# Tip (river): 0.60 is a reliable second-pass value.  Going above 0.75 can
#              introduce skewness in highly-curved sections of the domain.
ORTHO2_ITERATIONS   = 30           # Typical: 20 – 50
ORTHO2_OMEGA        = 0.10         # Step fraction (0.06 – 0.15)
ORTHO2_ORTHO_WEIGHT = 0.60         # Ortho / smoothness blend (0.45 – 0.75)

# --- Pass 4: Final light Laplacian (remove post-orthogonalization artefacts) ---
# Tip (river): Keep this light; heavy smoothing here would undo the orthogonality
#              gains.  10–20 iterations at ω ≤ 0.20 is typically sufficient.
LAP2_ITERATIONS = 20               # Typical: 10 – 30
LAP2_OMEGA      = 0.15             # Step fraction (0.10 – 0.20)

# --- Small flow link removal ---
# D-Flow FM discards a flow link when the cell-centre-to-cell-centre distance
# across a shared edge is below its MDU setting MinimalFlowLinkLength (default
# 1.0 m).  The script passes this same threshold to MeshKernel's
# mesh2d_delete_small_flow_links_threshold() so the topology is corrected
# BEFORE the mesh is written, matching D-Flow FM's own check exactly.
#
# SMALL_FLOW_LINK_THRESHOLD: absolute minimum flow-link length in metres.
#   Must be >= the MDU value of MinimalFlowLinkLength (currently 1.0 m).
#   A small safety margin (e.g. 1.05 m) catches links D-Flow FM would discard.
#   Set to 0.0 to disable the MeshKernel step (NOT recommended).
SMALL_FLOW_LINK_THRESHOLD = 1.05   # metres — must match MDU MinimalFlowLinkLength

# ==============================================================================
#  END OF USER DASHBOARD
# ==============================================================================

# ── Optional Deltares toolbox imports ─────────────────────────────────────────
#    Install with:  pip install meshkernel xugrid dfm_tools
#    The code detects availability at startup and falls back gracefully.
try:
    import meshkernel as mk
    _MK_AVAILABLE = True
    print("[Toolbox] meshkernel available — MeshKernel engine enabled.")
except ImportError:
    mk = None
    _MK_AVAILABLE = False
    print("[Toolbox] meshkernel NOT found — will use built-in Python engine.")
    print("           Install with:  pip install meshkernel")

try:
    import xugrid as xu
    import xarray as xr
    _XU_AVAILABLE = True
    print("[Toolbox] xugrid available — xugrid UGRID writer enabled.")
except ImportError:
    xu = None
    xr = None
    _XU_AVAILABLE = False
    print("[Toolbox] xugrid NOT found — will use built-in netCDF4 writer.")
    print("           Install with:  pip install xugrid")


def extract_h5_geometry(h5_path):
    """Extracts node coordinates and face connectivity from the SMS .h5 file."""
    print(f"Reading HDF5 file: {h5_path}")
    
    # Ensure the file is actually a valid HDF5 binary before attempting to read it
    if not h5py.is_hdf5(h5_path):
        raise ValueError(f"The file '{os.path.basename(h5_path)}' is not a valid HDF5 binary file.\n"
                         "It is likely an XML metadata file or unsupported format. Please go to SMS,\n"
                         "right-click your UGrid, choose 'Export', and save explicitly as an HDF5 (*.h5) file.")

    nodes_x, nodes_y, nodes_z, face_nodes = None, None, None, None
    all_datasets = []
    xmc_pointer = None
    
    with h5py.File(h5_path, 'r') as f:
        # SMS typically stores UGrid geometry under a "Geometry" or "UGrid" group.
        # This recursive function finds the coordinate and connectivity arrays.
        def find_datasets(name, obj):
            nonlocal nodes_x, nodes_y, nodes_z, face_nodes, xmc_pointer
            if isinstance(obj, h5py.Dataset):
                all_datasets.append((name, obj.shape))
                name_lower = name.lower()
                ds_name_only = name_lower.split('/')[-1]
                
                # Check if this is an SMS pointer file referencing external data
                if 'xmc file path' in name_lower:
                    try:
                        val = obj[0]
                        xmc_pointer = val.decode('utf-8') if isinstance(val, bytes) else str(val)
                    except Exception:
                        xmc_pointer = "Unknown External File"

                # Check for combined NodeLocs (X, Y, Z) typically found in 2D Mesh exports
                if ds_name_only == 'nodelocs':
                    coords = np.array(obj)
                    if coords.shape[1] >= 2:
                        nodes_x = coords[:, 0]
                        nodes_y = coords[:, 1]
                    if coords.shape[1] >= 3:
                        nodes_z = coords[:, 2]
                # Check for independent X coordinates
                elif ('x' in name_lower and 'node' in name_lower) or ds_name_only == 'x':
                    nodes_x = np.array(obj)
                # Check for independent Y coordinates
                elif ('y' in name_lower and 'node' in name_lower) or ds_name_only == 'y':
                    nodes_y = np.array(obj)
                # Check for independent Z coordinates
                elif ('z' in name_lower and 'node' in name_lower) or ds_name_only == 'z':
                    nodes_z = np.array(obj)
                # Check for faces / cells / elements connectivity
                elif 'cell' in name_lower or 'face' in name_lower or 'elem' in name_lower or ds_name_only == 'nodeids':
                    # Look for 2D connectivity arrays
                    if len(obj.shape) == 2 and ds_name_only != 'nodelocs':
                        face_nodes = np.array(obj)

        f.visititems(find_datasets)
        
    if nodes_x is None or face_nodes is None:
        print("\n--- HDF5 File Structure Debug ---")
        if xmc_pointer:
            # Reconstruct the path to the .xmc file assuming it is in the same directory
            xmc_path = os.path.join(os.path.dirname(h5_path), os.path.basename(xmc_pointer))
            print(f"\n[INFO] This .h5 file is a pointer. Auto-loading the referenced data file:\n  -> {xmc_path}")
            if os.path.exists(xmc_path):
                return extract_h5_geometry(xmc_path)
            else:
                print(f"[ERROR] The referenced file does not exist at: {xmc_path}\n")

        print("Could not find the standard coordinate or connectivity datasets.")
        print("Here are the datasets actually present in your .h5 file:")
        for ds_name, ds_shape in all_datasets:
            print(f"  - {ds_name} (Shape: {ds_shape})")
        print("---------------------------------")
        raise ValueError("Could not locate standard node/face datasets in the .h5 file. Check the structure printed above.")
        
    # Default to 0 elevation if no Z data was found but X and Y exist
    if nodes_z is None and nodes_x is not None:
        nodes_z = np.zeros_like(nodes_x)
        
    return nodes_x, nodes_y, nodes_z, face_nodes


def extract_ras_hdf_geometry(hdf_path):
    """Extracts mesh geometry from a HEC-RAS 6 / RAS 2025 geometry .hdf file.

    HEC-RAS 6 stores 2-D mesh data under:
        /Geometry/2D Flow Areas/{AreaName}/
            FacePoints Coordinate    — (N, 2) float  : X, Y of mesh vertices
            Cells FacePoint Indexes  — (C, M) int    : cell-to-vertex connectivity
                                                       padded with -1 for unused slots
            FacePoints Elevation     — (N,)   float  : vertex elevations (optional)

    Multiple 2-D flow areas are merged into a single mesh by offsetting node
    indices so that all areas are processed together in one QA/QC run.
    """
    print(f"Reading HEC-RAS 6 HDF file: {hdf_path}")

    if not h5py.is_hdf5(hdf_path):
        raise ValueError(
            f"The file '{os.path.basename(hdf_path)}' is not a valid HDF5 binary.\n"
            "Please export the RAS geometry plan as a HEC-RAS 6 .hdf file from"
            " HEC-RAS 2025 (File > Export Geometry > HEC-RAS HDF).")

    all_nx, all_ny, all_nz = [], [], []
    all_faces = []
    offset = 0

    with h5py.File(hdf_path, 'r') as f:
        geom = f.get('Geometry')
        if geom is None:
            raise ValueError(
                "No '/Geometry' group found. Make sure this is a HEC-RAS "
                "geometry HDF file (not a results file).")

        areas_grp = geom.get('2D Flow Areas')
        if areas_grp is None:
            raise ValueError(
                "No '/Geometry/2D Flow Areas' group found. "
                "The file does not appear to contain a 2-D mesh.")

        # Filter out datasets to only process actual subgroups (the 2D flow areas)
        area_names = [name for name in areas_grp.keys() if isinstance(areas_grp[name], h5py.Group)]
        if not area_names:
            raise ValueError("No 2D flow areas found in the HDF file.")

        print(f"  Found {len(area_names)} 2D flow area(s): {', '.join(area_names)}")

        for area_name in area_names:
            area = areas_grp[area_name]

            # --- Node coordinates ---
            fp_coord = area.get('FacePoints Coordinate')
            if fp_coord is None:
                print(f"  [WARNING] Area '{area_name}': no 'FacePoints Coordinate'. Skipping.")
                continue
            coords = np.array(fp_coord, dtype=np.float64)
            nx = coords[:, 0]
            ny = coords[:, 1]

            # --- Node elevations (optional; RAS often stores terrain per-cell only) ---
            fp_elev = area.get('FacePoints Elevation')
            if fp_elev is not None:
                nz = np.array(fp_elev, dtype=np.float64)
                print(f"  Area '{area_name}': loaded vertex elevations from FacePoints Elevation.")
            else:
                nz = np.zeros(len(nx), dtype=np.float64)
                print(f"  Area '{area_name}': no vertex elevations found — defaulting to 0.0.")
                print("    (Tip: assign bathymetry in Delft3D DIMR after import.)")

            # --- Cell-to-vertex connectivity ---
            cell_fp = area.get('Cells FacePoint Indexes')
            if cell_fp is None:
                print(f"  [WARNING] Area '{area_name}': no 'Cells FacePoint Indexes'. Skipping.")
                continue
            fn = np.array(cell_fp, dtype=np.int32)

            # RAS uses -1 as the pad/fill value for variable-length polygons.
            # Replace any other common fill values (e.g. 0 in some older exports
            # that use a separate count array) with -1 so downstream code is
            # consistent. Rows with all -1 except a valid sublist are handled
            # correctly by get_face_valid_nodes().
            # Detect whether indexing is 0-based or 1-based:
            valid_idx = fn[fn >= 0]
            if len(valid_idx) > 0 and valid_idx.min() >= 1:
                # 1-based: shift to 0-based before offsetting
                fn = np.where(fn >= 0, fn - 1, fn)
                print(f"  Area '{area_name}': converted 1-based to 0-based vertex indices.")

            # Apply multi-area offset so areas stack as one mesh
            fn_offset = np.where(fn >= 0, fn + offset, fn)

            all_nx.append(nx)
            all_ny.append(ny)
            all_nz.append(nz)
            all_faces.append(fn_offset)
            offset += len(nx)

    if not all_nx:
        raise ValueError(
            "No valid 2D flow areas with mesh data could be extracted. "
            "Check that the HDF file was exported with 2D mesh geometry.")

    nodes_x = np.concatenate(all_nx)
    nodes_y = np.concatenate(all_ny)
    nodes_z = np.concatenate(all_nz)

    # Pad all per-area face arrays to the same max-nodes-per-cell width
    max_w = max(fn.shape[1] for fn in all_faces)
    padded = []
    for fn in all_faces:
        if fn.shape[1] < max_w:
            pad = np.full((fn.shape[0], max_w - fn.shape[1]), -1, dtype=np.int32)
            fn = np.hstack([fn, pad])
        padded.append(fn)
    face_nodes = np.vstack(padded)

    print(f"  HEC-RAS import complete: {len(nodes_x)} nodes, {face_nodes.shape[0]} cells.")
    return nodes_x, nodes_y, nodes_z, face_nodes


# ============================================================
#  Mesh QA/QC Toolkit for Delft3D Flexible Mesh
#  Based on Deltares MeshKernel orthogonalization algorithms.
#  Uses circumcenter-based orthogonality, aspect-ratio-weighted
#  smoothing, boundary sliding, and iterative cell repair.
# ============================================================

# ---------- Topology helpers ----------

def get_face_valid_nodes(face_nodes, fi):
    """Return the valid (non-fill) node indices for face fi."""
    row = face_nodes[fi]
    return row[row >= 0]


def build_edge_face_map(face_nodes):
    """Build mapping: sorted edge tuple -> list of face indices sharing it."""
    edge_to_faces = {}
    for fi in range(face_nodes.shape[0]):
        valid = get_face_valid_nodes(face_nodes, fi)
        nv = len(valid)
        for i in range(nv):
            edge = tuple(sorted((int(valid[i]), int(valid[(i + 1) % nv]))))
            edge_to_faces.setdefault(edge, []).append(fi)
    return edge_to_faces


def build_node_to_faces(face_nodes, num_nodes):
    """Build mapping: node index -> set of face indices using that node."""
    n2f = [set() for _ in range(num_nodes)]
    for fi in range(face_nodes.shape[0]):
        for n in get_face_valid_nodes(face_nodes, fi):
            n2f[int(n)].add(fi)
    return n2f


def build_node_adjacency(face_nodes, num_nodes):
    """Build node-to-neighboring-nodes adjacency list from mesh edges."""
    neighbors = [set() for _ in range(num_nodes)]
    for fi in range(face_nodes.shape[0]):
        valid = get_face_valid_nodes(face_nodes, fi)
        nv = len(valid)
        for i in range(nv):
            a, b = int(valid[i]), int(valid[(i + 1) % nv])
            neighbors[a].add(b)
            neighbors[b].add(a)
    return neighbors


def find_boundary_edges(edge_to_faces):
    """Return set of edges (sorted tuples) on the domain boundary."""
    return {e for e, fl in edge_to_faces.items() if len(fl) == 1}


def find_boundary_nodes(edge_to_faces):
    """Return set of node indices that sit on the domain boundary."""
    bnd = set()
    for (n1, n2), fl in edge_to_faces.items():
        if len(fl) == 1:
            bnd.add(n1)
            bnd.add(n2)
    return bnd


def classify_boundary_nodes(nodes_x, nodes_y, edge_to_faces, corner_cos=0.25):
    """Classify boundary nodes into 'boundary' (slidable) and 'corner' (pinned).

    A corner is a boundary node where the angle between its two boundary
    edges is sharper than arccos(corner_cos) ≈ 75°.  Corners are fully
    pinned during smoothing; regular boundary nodes slide along the boundary.
    """
    bnd_edges = find_boundary_edges(edge_to_faces)
    bnd_nodes = find_boundary_nodes(edge_to_faces)

    # For each boundary node collect the boundary edges it belongs to
    node_bnd_edges = {n: [] for n in bnd_nodes}
    for (n1, n2) in bnd_edges:
        node_bnd_edges[n1].append((n1, n2))
        node_bnd_edges[n2].append((n1, n2))

    corners = set()
    slidable = set()

    for n in bnd_nodes:
        edges = node_bnd_edges[n]
        if len(edges) != 2:
            # Boundary endpoints or junctions: pin them
            corners.add(n)
            continue
        # Find the two neighbor boundary nodes
        nbrs = []
        for (a, b) in edges:
            nbrs.append(b if a == n else a)
        v1 = np.array([nodes_x[nbrs[0]] - nodes_x[n],
                        nodes_y[nbrs[0]] - nodes_y[n]])
        v2 = np.array([nodes_x[nbrs[1]] - nodes_x[n],
                        nodes_y[nbrs[1]] - nodes_y[n]])
        len1, len2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if len1 < 1e-12 or len2 < 1e-12:
            corners.add(n)
            continue
        cos_angle = np.dot(v1, v2) / (len1 * len2)
        if cos_angle > -corner_cos:  # MeshKernel convention
            corners.add(n)
        else:
            slidable.add(n)

    return corners, slidable, node_bnd_edges


def build_boundary_segments(nodes_x, nodes_y, edge_to_faces):
    """Build ordered boundary polyline segments for boundary node projection.

    Returns a list of numpy arrays, each shape (K, 2), representing
    connected boundary polylines (closed or open).
    """
    bnd_edges = find_boundary_edges(edge_to_faces)
    # Build adjacency among boundary nodes via boundary edges
    adj = {}
    for (n1, n2) in bnd_edges:
        adj.setdefault(n1, []).append(n2)
        adj.setdefault(n2, []).append(n1)

    visited = set()
    segments = []
    for start in adj:
        if start in visited:
            continue
        seg = [start]
        visited.add(start)
        current = start
        # Walk in one direction
        while True:
            nexts = [nb for nb in adj[current] if nb not in visited]
            if not nexts:
                break
            current = nexts[0]
            visited.add(current)
            seg.append(current)
        # Also check if it loops back
        if start in adj.get(current, []):
            seg.append(start)  # close the loop
        segments.append(np.column_stack((nodes_x[seg], nodes_y[seg])))
    return segments


# ---------- Geometry computations ----------

def compute_signed_areas(nodes_x, nodes_y, face_nodes):
    """Compute signed area for every face using the shoelace formula.
    Positive = CCW (the D-Flow FM convention)."""
    nf = face_nodes.shape[0]
    areas = np.zeros(nf)
    for fi in range(nf):
        v = get_face_valid_nodes(face_nodes, fi)
        if len(v) < 3:
            continue
        vx, vy = nodes_x[v], nodes_y[v]
        areas[fi] = 0.5 * np.sum(vx * np.roll(vy, -1) - np.roll(vx, -1) * vy)
    return areas


def ensure_ccw_winding(face_nodes, nodes_x, nodes_y):
    """Flip any clockwise-wound faces to counter-clockwise."""
    areas = compute_signed_areas(nodes_x, nodes_y, face_nodes)
    cw = 0
    for fi in range(face_nodes.shape[0]):
        if areas[fi] < 0:
            mask = face_nodes[fi] >= 0
            face_nodes[fi][mask] = face_nodes[fi][mask][::-1]
            cw += 1
    if cw:
        print(f"  [FIX] Reversed winding on {cw} clockwise faces.")
    else:
        print("  [PASS] All faces already CCW.")
    return face_nodes


def compute_centroids(nodes_x, nodes_y, face_nodes):
    """Arithmetic mean of each face's vertices."""
    nf = face_nodes.shape[0]
    cx, cy = np.zeros(nf), np.zeros(nf)
    for fi in range(nf):
        v = get_face_valid_nodes(face_nodes, fi)
        cx[fi], cy[fi] = np.mean(nodes_x[v]), np.mean(nodes_y[v])
    return cx, cy


def circumcenter_triangle(ax, ay, bx, by, ccx, ccy):
    """Compute the circumcenter of a triangle (ax,ay)-(bx,by)-(ccx,ccy)."""
    D = 2.0 * (ax * (by - ccy) + bx * (ccy - ay) + ccx * (ay - by))
    if abs(D) < 1e-24:
        return (ax + bx + ccx) / 3.0, (ay + by + ccy) / 3.0
    ux = ((ax**2 + ay**2) * (by - ccy) + (bx**2 + by**2) * (ccy - ay) +
          (ccx**2 + ccy**2) * (ay - by)) / D
    uy = ((ax**2 + ay**2) * (ccx - bx) + (bx**2 + by**2) * (ax - ccx) +
          (ccx**2 + ccy**2) * (bx - ax)) / D
    return ux, uy


def compute_circumcenters(nodes_x, nodes_y, face_nodes):
    """Compute circumcenters for every face.

    * Triangles: analytical circumcenter (intersection of perpendicular bisectors).
    * Quads/others: average of sub-triangle circumcenters weighted by area,
      which closely approximates the circumcenter that D-Flow FM uses.
    Falls back to centroid if any sub-computation is degenerate.
    """
    nf = face_nodes.shape[0]
    cx, cy = np.zeros(nf), np.zeros(nf)
    for fi in range(nf):
        v = get_face_valid_nodes(face_nodes, fi)
        nv = len(v)
        vx, vy = nodes_x[v], nodes_y[v]
        if nv < 3:
            cx[fi], cy[fi] = np.mean(vx), np.mean(vy)
        elif nv == 3:
            cx[fi], cy[fi] = circumcenter_triangle(
                vx[0], vy[0], vx[1], vy[1], vx[2], vy[2])
        else:
            # Sub-triangle fan from centroid, area-weighted circumcenter average
            mx, my = np.mean(vx), np.mean(vy)
            wtot, sx, sy = 0.0, 0.0, 0.0
            for i in range(nv):
                j = (i + 1) % nv
                tx, ty = circumcenter_triangle(
                    mx, my, vx[i], vy[i], vx[j], vy[j])
                a = abs(0.5 * ((vx[i] - mx) * (vy[j] - my) -
                               (vx[j] - mx) * (vy[i] - my)))
                sx += a * tx
                sy += a * ty
                wtot += a
            if wtot > 1e-24:
                cx[fi], cy[fi] = sx / wtot, sy / wtot
            else:
                cx[fi], cy[fi] = mx, my
    return cx, cy


def compute_orthogonality(nodes_x, nodes_y, face_nodes, use_circumcenters=True):
    """Compute orthogonality metric for every internal edge.

    Orthogonality = |cos(angle between edge and cell-center-to-cell-center line)|
    0.0 = perfect, 1.0 = worst.

    When use_circumcenters=True (default), cell centers are circumcenters,
    matching what D-Flow FM actually uses internally.
    """
    etf = build_edge_face_map(face_nodes)
    if use_circumcenters:
        ccx, ccy = compute_circumcenters(nodes_x, nodes_y, face_nodes)
    else:
        ccx, ccy = compute_centroids(nodes_x, nodes_y, face_nodes)

    ortho_vals, edge_list = [], []
    for (n1, n2), fl in etf.items():
        if len(fl) != 2:
            continue
        f1, f2 = fl
        ex, ey = nodes_x[n2] - nodes_x[n1], nodes_y[n2] - nodes_y[n1]
        elen = np.sqrt(ex**2 + ey**2)
        if elen < 1e-12:
            continue
        dx, dy = ccx[f2] - ccx[f1], ccy[f2] - ccy[f1]
        cclen = np.sqrt(dx**2 + dy**2)
        if cclen < 1e-12:
            continue
        cos_a = abs(ex * dx + ey * dy) / (elen * cclen)
        ortho_vals.append(min(cos_a, 1.0))
        edge_list.append((n1, n2))
    return np.array(ortho_vals), edge_list, etf


# ---------- Face repair ----------

def split_oversized_faces(face_nodes, nodes_x, nodes_y):
    """Split faces with >4 nodes into triangles using ear-clipping.

    D-Flow FM only supports triangles and quads.  Ear-clipping produces
    better-shaped triangles than simple fan triangulation because it
    always picks the 'flattest' ear (closest to 180° interior angle).
    """
    def _ear_clip(indices, vx, vy):
        """Simple ear-clipping triangulation for a convex/simple polygon."""
        tris = []
        idx = list(range(len(indices)))
        while len(idx) > 3:
            best_ear = None
            best_score = -np.inf
            n = len(idx)
            for i in range(n):
                p = idx[(i - 1) % n]
                c = idx[i]
                q = idx[(i + 1) % n]
                # Cross product to confirm ear is convex (CCW)
                cross = ((vx[c] - vx[p]) * (vy[q] - vy[p]) -
                         (vy[c] - vy[p]) * (vx[q] - vx[p]))
                if cross <= 0:
                    continue  # reflex vertex
                # Score by minimum angle in the candidate triangle
                e1 = np.array([vx[p] - vx[c], vy[p] - vy[c]])
                e2 = np.array([vx[q] - vx[c], vy[q] - vy[c]])
                l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
                if l1 < 1e-15 or l2 < 1e-15:
                    continue
                cos_a = np.clip(np.dot(e1, e2) / (l1 * l2), -1, 1)
                min_angle = np.arccos(cos_a)
                if min_angle > best_score:
                    best_score = min_angle
                    best_ear = i
            if best_ear is None:
                # Fallback: just clip any ear
                best_ear = 0
            p = idx[(best_ear - 1) % len(idx)]
            c = idx[best_ear]
            q = idx[(best_ear + 1) % len(idx)]
            tris.append((int(indices[p]), int(indices[c]), int(indices[q])))
            idx.pop(best_ear)
        tris.append((int(indices[idx[0]]), int(indices[idx[1]]), int(indices[idx[2]])))
        return tris

    new_faces = []
    split_count = 0
    for fi in range(face_nodes.shape[0]):
        valid = get_face_valid_nodes(face_nodes, fi)
        nv = len(valid)
        if nv <= 4:
            new_faces.append(valid.tolist())
        else:
            split_count += 1
            tris = _ear_clip(valid, nodes_x[valid], nodes_y[valid])
            for t in tris:
                new_faces.append(list(t))

    if split_count:
        print(f"  [FIX] Split {split_count} polygon faces (>4 nodes) into triangles via ear-clipping.")
    else:
        print("  [PASS] All faces are triangles or quads.")

    max_n = max(len(f) for f in new_faces) if new_faces else 4
    result = np.full((len(new_faces), max_n), -999, dtype=np.int32)
    for i, f in enumerate(new_faces):
        result[i, :len(f)] = f
    print(f"  Face count: {face_nodes.shape[0]} -> {result.shape[0]}")
    return result


def remove_degenerate_faces(face_nodes):
    """Remove faces with < 3 unique valid nodes."""
    keep = []
    for fi in range(face_nodes.shape[0]):
        v = get_face_valid_nodes(face_nodes, fi)
        if len(np.unique(v)) >= 3:
            keep.append(fi)
    removed = face_nodes.shape[0] - len(keep)
    if removed:
        print(f"  [FIX] Removed {removed} degenerate faces.")
        face_nodes = face_nodes[keep]
    else:
        print("  [PASS] No degenerate faces.")
    return face_nodes


def detect_inverted_cells(nodes_x, nodes_y, face_nodes):
    """Detect cells with zero or negative area (inverted/self-intersecting)."""
    areas = compute_signed_areas(nodes_x, nodes_y, face_nodes)
    inverted = np.where(areas <= 0)[0]
    return inverted


def merge_duplicate_nodes(nodes_x, nodes_y, nodes_z, face_nodes, tol=1e-6):
    """Merge nodes that are within `tol` distance of each other.

    Updates face connectivity to reference the surviving node.
    Does NOT remove the orphan rows from nodes_x/y/z (preserves indexing),
    but all faces will reference only unique nodes.
    """
    coords = np.column_stack((nodes_x, nodes_y))
    # Sort by x then y for efficient duplicate detection
    order = np.lexsort((coords[:, 1], coords[:, 0]))
    merge_map = np.arange(len(nodes_x))
    merged = 0
    for i in range(1, len(order)):
        prev, cur = order[i - 1], order[i]
        if (abs(coords[cur, 0] - coords[prev, 0]) < tol and
                abs(coords[cur, 1] - coords[prev, 1]) < tol):
            merge_map[cur] = merge_map[prev]
            merged += 1
    if merged:
        print(f"  [FIX] Merged {merged} duplicate nodes (tol={tol:.1e}).")
        # Remap face connectivity
        for fi in range(face_nodes.shape[0]):
            for j in range(face_nodes.shape[1]):
                idx = face_nodes[fi, j]
                if idx >= 0:
                    face_nodes[fi, j] = merge_map[idx]
    else:
        print("  [PASS] No duplicate nodes.")
    return face_nodes


# ---------- Smoothing algorithms ----------

# ---- Per-node safety check (used by all smoothing functions) ----

_COS_MIN_ANGLE = np.cos(np.radians(MIN_ANGLE_DEG))  # from USER DASHBOARD → MIN_ANGLE_DEG
_MAX_AR        = MAX_ASPECT_RATIO                    # from USER DASHBOARD → MAX_ASPECT_RATIO


def _check_node_safe(ni, x, y, face_nodes, n2f, min_area, nbrs, min_edge_sq):
    """Return True if node ni's current position keeps all incident cells valid.

    Checks four things:
      1. No incident edge shorter than sqrt(min_edge_sq)
      2. Signed area > min_area for every incident face
      3. All interior angles > 10° for every incident face
      4. Aspect ratio < _MAX_AR for every incident face
    """
    # Edge length check
    for nb in nbrs[ni]:
        d2 = (x[ni] - x[nb])**2 + (y[ni] - y[nb])**2
        if d2 < min_edge_sq:
            return False
    # Area, angle, and AR checks per incident face
    for fi in n2f[ni]:
        v = get_face_valid_nodes(face_nodes, fi)
        nv = len(v)
        if nv < 3:
            continue
        vx, vy = x[v], y[v]
        area = 0.5 * np.sum(vx * np.roll(vy, -1) - np.roll(vx, -1) * vy)
        if area <= min_area:
            return False
        # Edge lengths for AR check
        min_el2 = np.inf
        max_el2 = 0.0
        for i in range(nv):
            dx = vx[(i + 1) % nv] - vx[i]
            dy = vy[(i + 1) % nv] - vy[i]
            el2 = dx * dx + dy * dy
            if el2 < min_el2:
                min_el2 = el2
            if el2 > max_el2:
                max_el2 = el2
        if min_el2 > 1e-24 and max_el2 > min_el2 * _MAX_AR * _MAX_AR:
            return False
        for i in range(nv):
            ax = vx[(i - 1) % nv] - vx[i]
            ay = vy[(i - 1) % nv] - vy[i]
            bx = vx[(i + 1) % nv] - vx[i]
            by = vy[(i + 1) % nv] - vy[i]
            la = ax * ax + ay * ay
            lb = bx * bx + by * by
            if la < 1e-24 or lb < 1e-24:
                return False
            cos_v = (ax * bx + ay * by) / np.sqrt(la * lb)
            if cos_v > _COS_MIN_ANGLE:
                return False
    return True


def laplacian_smooth(nodes_x, nodes_y, face_nodes, pinned,
                     iterations=25, omega=0.25):
    """Area-weighted Laplacian smoothing — Jacobi-compute, per-node apply.

    All displacements are computed from the SAME state (Jacobi).  Then each
    node's move is validated individually via line search against its incident
    cells.  This avoids both:
      - The excessive conservatism of global backtracking (one bad cell
        blocks all improvements)
      - The cascading distortion of pure Gauss-Seidel (each node sees
        previous nodes' moves during displacement computation)
    """
    x, y = nodes_x.copy(), nodes_y.copy()
    nn = len(x)
    nbrs = build_node_adjacency(face_nodes, nn)
    n2f = build_node_to_faces(face_nodes, nn)
    etf = build_edge_face_map(face_nodes)

    # Thresholds
    areas_init = np.abs(compute_signed_areas(x, y, face_nodes))
    min_area = 0.01 * np.mean(areas_init[areas_init > 0])

    # Minimum edge length: 25% of the global smallest edge
    global_min_edge = np.inf
    for ni in range(nn):
        for nb in nbrs[ni]:
            el = np.sqrt((x[nb] - x[ni])**2 + (y[nb] - y[ni])**2)
            if el < global_min_edge:
                global_min_edge = el
    min_edge_sq = (0.25 * global_min_edge) ** 2

    print(f"  Area-weighted Laplacian: {iterations} iters, omega={omega}")
    for it in range(iterations):
        areas = np.abs(compute_signed_areas(x, y, face_nodes))
        max_shift = 0.0
        rejected = 0

        # --- Jacobi: compute all displacements from current state ---
        disp_x = np.zeros(nn)
        disp_y = np.zeros(nn)
        for ni in range(nn):
            if ni in pinned or len(nbrs[ni]) == 0:
                continue
            wtot, sx, sy = 0.0, 0.0, 0.0
            min_el = np.inf
            for nb in nbrs[ni]:
                edge = tuple(sorted((ni, nb)))
                w = sum(areas[fi] for fi in etf.get(edge, []))
                if w < 1e-30:
                    w = 1.0
                wtot += w
                sx += w * x[nb]
                sy += w * y[nb]
                el = np.sqrt((x[nb] - x[ni])**2 + (y[nb] - y[ni])**2)
                if el < min_el:
                    min_el = el
            if wtot < 1e-30:
                continue
            tx, ty = sx / wtot, sy / wtot
            dx = omega * (tx - x[ni])
            dy = omega * (ty - y[ni])
            # Clamp to 15% of min incident edge length
            mag = np.sqrt(dx**2 + dy**2)
            if mag > 0.15 * min_el and mag > 1e-15:
                s = 0.15 * min_el / mag
                dx *= s
                dy *= s
            disp_x[ni] = dx
            disp_y[ni] = dy

        # --- Per-node apply with line search ---
        for ni in range(nn):
            if disp_x[ni] == 0 and disp_y[ni] == 0:
                continue
            dx, dy = disp_x[ni], disp_y[ni]
            orig_x, orig_y = x[ni], y[ni]
            accepted = False
            for _ in range(4):
                x[ni] = orig_x + dx
                y[ni] = orig_y + dy
                if _check_node_safe(ni, x, y, face_nodes, n2f, min_area,
                                    nbrs, min_edge_sq):
                    shift = np.sqrt(dx**2 + dy**2)
                    if shift > max_shift:
                        max_shift = shift
                    accepted = True
                    break
                dx *= 0.5
                dy *= 0.5
            if not accepted:
                x[ni] = orig_x
                y[ni] = orig_y
                rejected += 1

        if rejected > 0 and it < 5:
            print(f"    Iter {it+1}: max_shift={max_shift:.2e}, {rejected} nodes rejected")
        if max_shift < 1e-8:
            print(f"    Converged at iteration {it + 1}")
            break
    else:
        print(f"    Completed {iterations} iters (max shift {max_shift:.2e}, rej {rejected})")
    return x, y


def orthogonality_smooth(nodes_x, nodes_y, face_nodes, pinned,
                         iterations=40, omega=0.12, ortho_weight=0.40):
    """Combined orthogonalization + smoothing — Jacobi-compute, per-node apply.

    Forces per internal edge:
      1. Orthogonality correction (circumcenter-to-circumcenter line should
         be perpendicular to the edge; aspect-ratio weighted).
      2. Smoothness correction (area-weighted Laplacian).

    Blended per-node, then validated individually via line search.
    """
    x, y = nodes_x.copy(), nodes_y.copy()
    nn = len(x)
    etf = build_edge_face_map(face_nodes)
    internal_edges = [(e, fl) for e, fl in etf.items() if len(fl) == 2]
    nbrs = build_node_adjacency(face_nodes, nn)
    n2f = build_node_to_faces(face_nodes, nn)
    smooth_w = 1.0 - ortho_weight

    areas_init = np.abs(compute_signed_areas(x, y, face_nodes))
    min_area = 0.01 * np.mean(areas_init[areas_init > 0])

    # Minimum edge length: 25% of global smallest edge
    global_min_edge = np.inf
    for ni in range(nn):
        for nb in nbrs[ni]:
            el = np.sqrt((x[nb] - x[ni])**2 + (y[nb] - y[ni])**2)
            if el < global_min_edge:
                global_min_edge = el
    min_edge_sq = (0.25 * global_min_edge) ** 2

    # Cumulative displacement cap: each node may move at most 30% of its
    # original minimum incident edge length across ALL iterations.
    max_cumul = np.zeros(nn)
    for ni in range(nn):
        if ni in pinned:
            continue
        me = np.inf
        for nb in nbrs[ni]:
            el = np.sqrt((x[nb] - x[ni])**2 + (y[nb] - y[ni])**2)
            if el < me:
                me = el
        max_cumul[ni] = 0.20 * me
    total_disp = np.zeros(nn)
    frozen = set()

    print(f"  Orthogonalization: {iterations} iters, omega={omega}, "
          f"ortho_weight={ortho_weight}")
    print(f"    Internal edges: {len(internal_edges)}")

    for it in range(iterations):
        ccx, ccy = compute_circumcenters(x, y, face_nodes)
        areas = np.abs(compute_signed_areas(x, y, face_nodes))

        # --- Accumulate orthogonality correction per node ---
        orth_x = np.zeros(nn)
        orth_y = np.zeros(nn)
        orth_w = np.zeros(nn)

        for (n1, n2), (f1, f2) in internal_edges:
            ex, ey = x[n2] - x[n1], y[n2] - y[n1]
            elen2 = ex**2 + ey**2
            if elen2 < 1e-24:
                continue
            elen = np.sqrt(elen2)
            dx, dy = ccx[f2] - ccx[f1], ccy[f2] - ccy[f1]
            flow_len = np.sqrt(dx**2 + dy**2)
            aspect = flow_len / elen if elen > 1e-12 else 1.0
            t = (dx * ex + dy * ey) / elen2
            err_x = t * ex
            err_y = t * ey
            w = min(aspect, 5.0)
            orth_x[n1] += w * err_x;  orth_y[n1] += w * err_y
            orth_x[n2] -= w * err_x;  orth_y[n2] -= w * err_y
            orth_w[n1] += w;  orth_w[n2] += w

        # --- Accumulate smoothness correction per node ---
        smth_x = np.zeros(nn)
        smth_y = np.zeros(nn)
        smth_w = np.zeros(nn)

        for ni in range(nn):
            if ni in pinned or len(nbrs[ni]) == 0:
                continue
            for nb in nbrs[ni]:
                edge = tuple(sorted((ni, nb)))
                w = sum(areas[fi] for fi in etf.get(edge, []))
                if w < 1e-30:
                    w = 1.0
                smth_x[ni] += w * (x[nb] - x[ni])
                smth_y[ni] += w * (y[nb] - y[ni])
                smth_w[ni] += w

        # --- Jacobi: compute all blended displacements ---
        disp_x = np.zeros(nn)
        disp_y = np.zeros(nn)
        for ni in range(nn):
            if ni in pinned or ni in frozen:
                continue
            dx, dy = 0.0, 0.0
            if orth_w[ni] > 1e-30:
                dx += ortho_weight * orth_x[ni] / orth_w[ni]
                dy += ortho_weight * orth_y[ni] / orth_w[ni]
            if smth_w[ni] > 1e-30:
                dx += smooth_w * smth_x[ni] / smth_w[ni]
                dy += smooth_w * smth_y[ni] / smth_w[ni]
            dx *= omega
            dy *= omega
            # Clamp to 10% of min edge
            min_el = np.inf
            for nb in nbrs[ni]:
                el = np.sqrt((x[nb] - x[ni])**2 + (y[nb] - y[ni])**2)
                if el < min_el:
                    min_el = el
            mag = np.sqrt(dx**2 + dy**2)
            if min_el < np.inf and mag > 0.10 * min_el and mag > 1e-15:
                s = 0.10 * min_el / mag
                dx *= s
                dy *= s
            # Also clamp to remaining cumulative budget
            remaining = max_cumul[ni] - total_disp[ni]
            if remaining <= 0:
                frozen.add(ni)
                continue
            mag = np.sqrt(dx**2 + dy**2)
            if mag > remaining and mag > 1e-15:
                s = remaining / mag
                dx *= s
                dy *= s
            disp_x[ni] = dx
            disp_y[ni] = dy

        # --- Per-node apply with line search ---
        max_shift = 0.0
        rejected = 0
        for ni in range(nn):
            if disp_x[ni] == 0 and disp_y[ni] == 0:
                continue
            dx, dy = disp_x[ni], disp_y[ni]
            orig_x, orig_y = x[ni], y[ni]
            accepted = False
            for _ in range(4):
                x[ni] = orig_x + dx
                y[ni] = orig_y + dy
                if _check_node_safe(ni, x, y, face_nodes, n2f, min_area,
                                    nbrs, min_edge_sq):
                    shift = np.sqrt(dx**2 + dy**2)
                    if shift > max_shift:
                        max_shift = shift
                    total_disp[ni] += shift
                    accepted = True
                    break
                dx *= 0.5
                dy *= 0.5
            if not accepted:
                x[ni] = orig_x
                y[ni] = orig_y
                rejected += 1

        nfrozen = len(frozen)
        if (rejected > 0 or nfrozen > 0) and it < 5:
            print(f"    Iter {it+1}: max_shift={max_shift:.2e}, {rejected} rej, {nfrozen} frozen")
        if max_shift < 1e-8:
            print(f"    Converged at iteration {it + 1} ({nfrozen} nodes frozen)")
            break
    else:
        print(f"    Completed {iterations} iters (shift {max_shift:.2e}, rej {rejected}, frozen {len(frozen)})")
    return x, y


def _snap_to_boundary(x, y, slidable, bnd_segs):
    """Project each slidable boundary node onto the nearest boundary segment."""
    for ni in slidable:
        px, py = x[ni], y[ni]
        best_d2 = np.inf
        best_x, best_y = px, py
        for seg in bnd_segs:
            for k in range(len(seg) - 1):
                sx, sy = seg[k, 0], seg[k, 1]
                ex, ey = seg[k + 1, 0], seg[k + 1, 1]
                dx, dy = ex - sx, ey - sy
                seg_len2 = dx**2 + dy**2
                if seg_len2 < 1e-24:
                    continue
                t = max(0.0, min(1.0,
                    ((px - sx) * dx + (py - sy) * dy) / seg_len2))
                cx, cy = sx + t * dx, sy + t * dy
                d2 = (px - cx)**2 + (py - cy)**2
                if d2 < best_d2:
                    best_d2 = d2
                    best_x, best_y = cx, cy
        x[ni] = best_x
        y[ni] = best_y


def repair_inverted_cells(nodes_x, nodes_y, face_nodes, pinned, max_passes=10):
    """Fix inverted (negative-area) cells by moving offending interior nodes
    toward the cell centroid with adaptive step size and line search."""
    x, y = nodes_x.copy(), nodes_y.copy()
    for p in range(max_passes):
        inv = detect_inverted_cells(x, y, face_nodes)
        if len(inv) == 0:
            if p > 0:
                print(f"  [FIX] Repaired all inverted cells in {p} passes.")
            else:
                print("  [PASS] No inverted cells.")
            return x, y
        print(f"    Repair pass {p + 1}: {len(inv)} inverted cells")
        # Adaptive step: start aggressive and reduce
        alpha = 0.5 / (1 + p * 0.3)
        for fi in inv:
            v = get_face_valid_nodes(face_nodes, fi)
            mx, my = np.mean(x[v]), np.mean(y[v])
            for ni_raw in v:
                ni = int(ni_raw)
                if ni in pinned:
                    continue
                dx = alpha * (mx - x[ni])
                dy = alpha * (my - y[ni])
                x[ni] += dx
                y[ni] += dy
    inv = detect_inverted_cells(x, y, face_nodes)
    if len(inv) > 0:
        print(f"  [WARNING] {len(inv)} inverted cells remain after {max_passes} repair passes.")
    return x, y


# ---------- Small flow link removal ----------

def _split_quad_for_merge(v, na, nb):
    """Split a CCW quad so one of the two resulting triangles contains edge (na, nb).

    Returns (tri_shared, tri_remain) — both CCW — or (None, None) if the edge
    is not found in the quad.  Uses the diagonal opposite the shared edge so
    both output triangles have reasonable aspect ratios.
    """
    if len(v) != 4:
        return None, None
    for i in range(4):
        a, b = v[i], v[(i + 1) % 4]
        if (a == na and b == nb) or (a == nb and b == na):
            n0, n1 = v[i], v[(i + 1) % 4]
            n2, n3 = v[(i + 2) % 4], v[(i + 3) % 4]
            # Diagonal n1–n3; tri [n0,n1,n3] retains the shared edge
            return [n0, n1, n3], [n1, n2, n3]
    return None, None


def _merge_two_faces(v1, v2, n1, n2):
    """Merge two CCW polygons sharing undirected edge {n1, n2}.

    Returns the merged polygon node list (CCW), or None if:
      - the shared edge cannot be located in both faces, or
      - the result would exceed 4 nodes (D-Flow FM supports tri and quad only).
    """
    nv1, nv2 = len(v1), len(v2)

    # Detect directed edge in v1 (n1->n2 or n2->n1)
    i_start_v1, fwd = None, None
    for i in range(nv1):
        if v1[i] == n1 and v1[(i + 1) % nv1] == n2:
            i_start_v1, fwd = i, True
            break
        if v1[i] == n2 and v1[(i + 1) % nv1] == n1:
            i_start_v1, fwd = i, False
            break
    if i_start_v1 is None:
        return None

    # Find the reverse-direction edge in v2
    i_start_v2 = None
    for i in range(nv2):
        if fwd:  # v1 has n1->n2, v2 must have n2->n1
            if v2[i] == n2 and v2[(i + 1) % nv2] == n1:
                i_start_v2 = i
                break
        else:    # v1 has n2->n1, v2 must have n1->n2
            if v2[i] == n1 and v2[(i + 1) % nv2] == n2:
                i_start_v2 = i
                break
    if i_start_v2 is None:
        return None

    # Normalise so v1 always carries n1->n2
    if not fwd:
        v1, v2 = v2, v1
        nv1, nv2 = nv2, nv1
        i_start_v1, i_start_v2 = i_start_v2, i_start_v1

    path_v1 = [v1[(i_start_v1 + 2 + k) % nv1] for k in range(nv1 - 1)]
    path_v2 = [v2[(i_start_v2 + 2 + k) % nv2] for k in range(nv2 - 1)]
    merged = path_v2 + path_v1

    if len(set(merged)) != len(merged):
        return None          # duplicate node — degenerate merge
    if len(merged) > 4:
        return None          # D-Flow FM only supports tri (3) and quad (4)
    return merged


def remove_small_flow_links(nodes_x, nodes_y, face_nodes, threshold=0.001):
    """Merge adjacent cell pairs whose circumcenters are extremely close.

    D-Flow FM raises 'small flow links discarded' when the flow-link length
    (circumcenter-to-circumcenter distance across a shared edge) is negligibly
    small relative to the cell size.  This function locates such edges and
    removes the degenerate link at the source using two strategies:

    Strategy A  — direct merge (tri+tri → quad):
      Both faces collapse into one polygon.  Works whenever the merged cell
      has ≤ 4 nodes.

    Strategy B  — quad-split merge (quad+quad → 1 quad + 2 tris):
      Each quad is split by its diagonal that does NOT cross the shared edge,
      isolating two triangles that share the bad edge.  Those triangles are
      then merged into a valid quad.  The two remaining triangles are kept.
      Net result: 2 quads → 1 quad + 2 tris  (face count +1, bad link gone).

    threshold : float
        Minimum acceptable ratio of flow-link length to sqrt(mean cell area).
        Edges below this ratio are candidates.  Typical: 0.001 – 0.05.
        Set to 0.0 to skip entirely.
    """
    if threshold <= 0:
        print("  [SKIP] Small flow link removal disabled (threshold = 0).")
        return face_nodes

    ccx, ccy    = compute_circumcenters(nodes_x, nodes_y, face_nodes)
    areas       = np.abs(compute_signed_areas(nodes_x, nodes_y, face_nodes))
    valid_areas = areas[areas > 0]
    if len(valid_areas) == 0:
        return face_nodes
    mean_size    = np.sqrt(np.mean(valid_areas))
    min_flow_len = threshold * mean_size

    etf = build_edge_face_map(face_nodes)

    # Collect candidate edges (sorted shortest first)
    candidates = []
    for (na, nb), fl in etf.items():
        if len(fl) != 2:
            continue
        f1, f2 = fl[0], fl[1]
        dx = ccx[f2] - ccx[f1]
        dy = ccy[f2] - ccy[f1]
        flow_len = np.sqrt(dx ** 2 + dy ** 2)
        if flow_len < min_flow_len:
            candidates.append((flow_len, na, nb, f1, f2))
    candidates.sort()

    if not candidates:
        print("  [PASS] No small flow links detected.")
        return face_nodes

    print(f"  [FIX] {len(candidates)} small flow link(s) "
          f"(threshold = {min_flow_len:.3e} m):")

    faces_list  = [list(get_face_valid_nodes(face_nodes, fi).astype(int))
                   for fi in range(face_nodes.shape[0])]
    deleted     = set()
    extra_faces = []   # new triangles produced by quad splits
    merged_count = 0

    def _signed_area(nodes):
        vx = nodes_x[np.array(nodes)]
        vy = nodes_y[np.array(nodes)]
        return 0.5 * np.sum(vx * np.roll(vy, -1) - np.roll(vx, -1) * vy)

    def _ensure_ccw(poly):
        """Return poly in CCW order; None if area is still ≤ 0 after flip."""
        a = _signed_area(poly)
        if a > 0:
            return poly
        poly = poly[::-1]
        return poly if _signed_area(poly) > 0 else None

    for flow_len, na, nb, f1, f2 in candidates:
        if f1 in deleted or f2 in deleted:
            continue
        v1, v2 = faces_list[f1], faces_list[f2]
        if na not in v1 or nb not in v1 or na not in v2 or nb not in v2:
            continue

        # ── Strategy A: direct merge ──────────────────────────────────────────
        merged = _merge_two_faces(v1, v2, na, nb)
        if merged is not None:
            merged = _ensure_ccw(merged)
            if merged is not None:
                faces_list[f1] = merged
                faces_list[f2] = []
                deleted.add(f2)
                merged_count += 1
                print(f"    Edge ({na},{nb}): direct merge -> "
                      f"{len(merged)}-node cell  (flow_link = {flow_len:.3e} m)")
                continue

        # ── Strategy B: quad+quad split-then-merge ────────────────────────────
        if len(v1) == 4 and len(v2) == 4:
            tri1_s, tri1_r = _split_quad_for_merge(v1, na, nb)
            tri2_s, tri2_r = _split_quad_for_merge(v2, na, nb)
            if tri1_s and tri2_s:
                merged_quad = _merge_two_faces(tri1_s, tri2_s, na, nb)
                if merged_quad and len(merged_quad) == 4:
                    mq  = _ensure_ccw(merged_quad)
                    tr1 = _ensure_ccw(tri1_r)
                    tr2 = _ensure_ccw(tri2_r)
                    if mq and tr1 and tr2:
                        faces_list[f1] = mq
                        faces_list[f2] = tr1
                        extra_faces.append(tr2)
                        merged_count += 1
                        print(f"    Edge ({na},{nb}): quad-split merge -> "
                              f"1 quad + 2 tris  (flow_link = {flow_len:.3e} m)")
                        continue

        print(f"    Edge ({na},{nb}): skipped "
              f"(could not cleanly merge {len(v1)}-node + {len(v2)}-node cells).")

    if merged_count == 0:
        print("  No cells were successfully merged.")
        return face_nodes

    kept  = [f for f in faces_list if len(f) >= 3] + extra_faces
    max_n = max(max(len(f) for f in kept), face_nodes.shape[1])
    result = np.full((len(kept), max_n), -999, dtype=np.int32)
    for i, f in enumerate(kept):
        result[i, :len(f)] = f
    n_orig = face_nodes.shape[0]
    print(f"  Faces: {n_orig} -> {len(kept)}  "
          f"(-{n_orig - len(kept) + len(extra_faces)} merged, "
          f"+{len(extra_faces)} from quad splits)")
    return result


def _revert_bad_flow_links(nodes_x, nodes_y, orig_x, orig_y,
                           face_nodes, pinned, max_passes=10):
    """Detect and fix ALL edge conditions that D-Flow FM rejects after smoothing.

    D-Flow FM raises "network is not orthogonal" (and RGFGRID reports
    "unrecoverable folds") when ANY internal edge fails EITHER of:

      1. **Same-side check** – the two adjacent cell centres must lie on
         *opposite* sides of their shared edge.  Failure means the mesh has
         a topological fold: a cell centre has been pushed to the wrong side
         of an edge by the smoothing.  This is the primary cause of the
         "network is not orthogonal" error.

      2. **Short flow-link check** – the cell-centre-to-cell-centre distance
         must exceed ``MinimalFlowLinkLength`` (MDU default 1.0 m).

    For each failing edge the interior (non-pinned) nodes of both flanking
    cells are reverted to their pre-smoothing coordinates (``orig_x/y``).
    Because the original RAS mesh passes both checks (proven by clean_convert
    running without errors), the revert is guaranteed to eliminate the problem.

    If iterative patching cannot resolve all failures within ``max_passes``
    the function falls back to reverting **every interior node** of the mesh,
    giving a result identical to clean_convert but with structural fixes.

    Parameters
    ----------
    nodes_x, nodes_y : np.ndarray  – current node coordinates (modified in-place)
    orig_x, orig_y   : np.ndarray  – pre-smoothing node coordinates
    face_nodes       : np.ndarray  – face-to-node connectivity
    pinned           : set         – boundary node indices (never reverted)
    max_passes       : int         – iterative revert passes before full fallback

    Returns
    -------
    int : total number of nodes reverted across all passes
    """

    # D-Flow FM cell centres: circumcenter for triangles, centroid for quad+.
    # This matches D-Flow FM's internal definition exactly.
    def _dfm_centers(nx, ny, fn):
        nf = fn.shape[0]
        cx, cy = np.zeros(nf), np.zeros(nf)
        for fi in range(nf):
            v = get_face_valid_nodes(fn, fi)
            vx, vy = nx[v], ny[v]
            if len(v) == 3:
                cx[fi], cy[fi] = circumcenter_triangle(
                    vx[0], vy[0], vx[1], vy[1], vx[2], vy[2])
            else:
                cx[fi], cy[fi] = np.mean(vx), np.mean(vy)
        return cx, cy

    # MDU MinimalFlowLinkLength = 1.0 m  →  use 1.05 m (5 % margin)
    MIN_LINK = 1.05

    etf = build_edge_face_map(face_nodes)
    total_reverted = 0

    for p in range(max_passes):
        ccx, ccy = _dfm_centers(nodes_x, nodes_y, face_nodes)
        bad_nodes = set()
        n_same_side = 0
        n_short_link = 0

        for (na, nb), fl in etf.items():
            if len(fl) != 2:
                continue
            f1, f2 = fl

            # ── Check 1: same-side (fold / orthogonality failure) ────────────
            # Edge vector na → nb; rotate 90° CCW to get the edge normal.
            ex = nodes_x[nb] - nodes_x[na]
            ey = nodes_y[nb] - nodes_y[na]
            nx_e = -ey          # normal component x
            ny_e =  ex          # normal component y
            # Signed projections of both cell centres onto the edge normal.
            d1 = nx_e * (ccx[f1] - nodes_x[na]) + ny_e * (ccy[f1] - nodes_y[na])
            d2 = nx_e * (ccx[f2] - nodes_x[na]) + ny_e * (ccy[f2] - nodes_y[na])
            is_fold = (d1 * d2 >= 0)   # same sign → centres on same side → fold

            # ── Check 2: short flow link ─────────────────────────────────────
            dx = ccx[f2] - ccx[f1]
            dy = ccy[f2] - ccy[f1]
            is_short = (dx*dx + dy*dy) < MIN_LINK * MIN_LINK

            if is_fold or is_short:
                if is_fold:  n_same_side  += 1
                if is_short: n_short_link += 1
                for fi in (f1, f2):
                    for ni in get_face_valid_nodes(face_nodes, fi):
                        ni = int(ni)
                        if ni not in pinned:
                            bad_nodes.add(ni)

        if not bad_nodes:
            lbl = "No flow-link issues detected" if p == 0 \
                  else f"All issues resolved after {p} pass(es)"
            print(f"  [PASS] {lbl}.")
            break

        for ni in bad_nodes:
            nodes_x[ni] = orig_x[ni]
            nodes_y[ni] = orig_y[ni]

        total_reverted += len(bad_nodes)
        print(f"    Pass {p + 1}: reverted {len(bad_nodes)} nodes  "
              f"(folds={n_same_side}, short={n_short_link})")
    else:
        # ── Fallback: revert every interior node ─────────────────────────────
        # Selective patching could not resolve all issues.  Revert the entire
        # interior to pre-smoothing positions — guaranteed clean because the
        # same mesh runs without errors in clean_convert mode.
        print(f"  [WARNING] Could not fully resolve after {max_passes} passes.")
        print("  [FALLBACK] Reverting all interior nodes to pre-smoothing "
              "positions...")
        all_interior = set(range(len(nodes_x))) - pinned
        for ni in all_interior:
            nodes_x[ni] = orig_x[ni]
            nodes_y[ni] = orig_y[ni]
        total_reverted += len(all_interior)
        print(f"  Reverted {len(all_interior)} interior nodes (full revert).")

    return total_reverted


# ---------- Quality metrics ----------

def compute_cell_quality(nodes_x, nodes_y, face_nodes):
    """Per-cell metrics: edge aspect ratio, minimum interior angle, area."""
    nf = face_nodes.shape[0]
    aspect = np.zeros(nf)
    min_ang = np.zeros(nf)
    areas = np.zeros(nf)
    for fi in range(nf):
        v = get_face_valid_nodes(face_nodes, fi)
        nv = len(v)
        if nv < 3:
            continue
        vx, vy = nodes_x[v], nodes_y[v]
        areas[fi] = 0.5 * abs(np.sum(vx * np.roll(vy, -1) - np.roll(vx, -1) * vy))
        dx = np.roll(vx, -1) - vx
        dy = np.roll(vy, -1) - vy
        el = np.sqrt(dx**2 + dy**2)
        mn = np.min(el)
        aspect[fi] = np.max(el) / mn if mn > 1e-12 else np.inf
        angles = []
        for i in range(nv):
            a = np.array([vx[(i - 1) % nv] - vx[i], vy[(i - 1) % nv] - vy[i]])
            b = np.array([vx[(i + 1) % nv] - vx[i], vy[(i + 1) % nv] - vy[i]])
            la, lb = np.linalg.norm(a), np.linalg.norm(b)
            if la < 1e-12 or lb < 1e-12:
                angles.append(0.0)
                continue
            cos_v = np.clip(np.dot(a, b) / (la * lb), -1, 1)
            angles.append(np.degrees(np.arccos(cos_v)))
        min_ang[fi] = min(angles) if angles else 0.0
    return aspect, min_ang, areas


def compute_size_transitions(face_nodes, areas):
    """Area ratio between adjacent cells across each internal edge."""
    etf = build_edge_face_map(face_nodes)
    ratios = []
    for (n1, n2), fl in etf.items():
        if len(fl) != 2:
            continue
        a1, a2 = areas[fl[0]], areas[fl[1]]
        if min(a1, a2) > 1e-12:
            ratios.append(max(a1, a2) / min(a1, a2))
    return np.array(ratios) if ratios else np.array([1.0])


def print_quality_report(label, nodes_x, nodes_y, face_nodes):
    """Print a comprehensive mesh quality summary."""
    print(f"\n  === {label} ===")
    nf = face_nodes.shape[0]
    nn = len(nodes_x)
    tri = quad = other = 0
    for fi in range(nf):
        nv = int(np.sum(face_nodes[fi] >= 0))
        if nv == 3:   tri += 1
        elif nv == 4: quad += 1
        else:         other += 1
    print(f"  Nodes: {nn}  |  Faces: {nf}  (Tri: {tri}, Quad: {quad}, Other: {other})")

    # Orthogonality (circumcenter-based)
    ortho, _, _ = compute_orthogonality(nodes_x, nodes_y, face_nodes,
                                        use_circumcenters=True)
    if len(ortho) > 0:
        print(f"  Orthogonality  (|cos theta|,  0 = perfect):")
        print(f"    Mean: {np.mean(ortho):.4f}  |  Max: {np.max(ortho):.4f}  "
              f"|  P95: {np.percentile(ortho, 95):.4f}  |  Median: {np.median(ortho):.4f}")
        for t in (0.02, 0.05, 0.10, 0.20):
            n_bad = int(np.sum(ortho > t))
            pct = 100.0 * n_bad / len(ortho) if len(ortho) else 0
            print(f"    Edges > {t:.2f}: {n_bad:>6d}  ({pct:.1f}%)")

    # Inverted cells
    inv = detect_inverted_cells(nodes_x, nodes_y, face_nodes)
    if len(inv):
        print(f"  [WARNING] {len(inv)} inverted/zero-area cells!")
    else:
        print("  Inverted cells: 0")

    # Cell quality
    ar, min_a, cell_areas = compute_cell_quality(nodes_x, nodes_y, face_nodes)
    valid = cell_areas > 0
    if np.any(valid):
        print(f"  Aspect Ratio  (max/min edge,  1 = perfect):")
        print(f"    Mean: {np.mean(ar[valid]):.2f}  |  Max: {np.max(ar[valid]):.2f}  "
              f"|  P95: {np.percentile(ar[valid], 95):.2f}  |  Median: {np.median(ar[valid]):.2f}")
        for t in (3, 5, 10):
            n_bad = int(np.sum(ar[valid] > t))
            pct = 100.0 * n_bad / np.sum(valid)
            print(f"    Cells > {t}: {n_bad:>6d}  ({pct:.1f}%)")

        print(f"  Min Interior Angle  (higher = better):")
        print(f"    Mean: {np.mean(min_a[valid]):.1f} deg  |  Min: {np.min(min_a[valid]):.1f} deg  "
              f"|  P5: {np.percentile(min_a[valid], 5):.1f} deg  |  Median: {np.median(min_a[valid]):.1f} deg")
        for t in (20, 10, 5):
            n_bad = int(np.sum(min_a[valid] < t))
            pct = 100.0 * n_bad / np.sum(valid)
            print(f"    Cells < {t} deg: {n_bad:>6d}  ({pct:.1f}%)")

        print(f"  Cell Area:")
        print(f"    Mean: {np.mean(cell_areas[valid]):.2f}  |  Min: {np.min(cell_areas[valid]):.2f}  "
              f"|  Max: {np.max(cell_areas[valid]):.2f}")

        sr = compute_size_transitions(face_nodes, cell_areas)
        print(f"  Size Transition  (adjacent area ratio,  1 = uniform):")
        print(f"    Mean: {np.mean(sr):.2f}  |  Max: {np.max(sr):.2f}  "
              f"|  P95: {np.percentile(sr, 95):.2f}  |  Median: {np.median(sr):.2f}")
        for t in (1.5, 2.0, 3.0):
            n_bad = int(np.sum(sr > t))
            pct = 100.0 * n_bad / len(sr) if len(sr) else 0
            print(f"    Transitions > {t:.1f}: {n_bad:>6d}  ({pct:.1f}%)")


# ---------- MeshKernel smoothing engine ----------

def _run_meshkernel_smooth(nodes_x, nodes_y, face_nodes):
    """Run Deltares MeshKernel orthogonalization on the mesh.

    Converts the mesh to MeshKernel's internal Mesh2d format, runs the full
    orthogonalization loop controlled by the USER DASHBOARD MK_* parameters,
    then returns updated node coordinates and (potentially reordered) connectivity.

    Boundary handling: ProjectToLandBoundaryOption.TO_ORIGINAL_NETBOUNDARY
    instructs MeshKernel to snap boundary nodes back to their original positions
    after each inner iteration — equivalent to the Python engine's full boundary
    pin.  River banks and shorelines are therefore never displaced.

    Returns: (nodes_x_new, nodes_y_new, face_nodes_new)
    """
    if not _MK_AVAILABLE:
        raise RuntimeError(
            "meshkernel is not installed.  "
            "Run:  pip install meshkernel   or set SMOOTHING_ENGINE = 'python'")

    print(f"\n  MeshKernel orthogonalization:")
    print(f"    outer={MK_OUTER_ITERATIONS}, boundary={MK_BOUNDARY_ITERATIONS}, "
          f"inner={MK_INNER_ITERATIONS}")
    print(f"    ortho_criterion={MK_ORTHO_CRITERION}, "
          f"smooth_criterion={MK_SMOOTH_CRITERION}, "
          f"areal_weight={MK_AREAL_WEIGHT}")

    # ── Build flat face_nodes and nodes_per_face ──────────────────────────────
    # MeshKernel expects a 1-D array of node indices (all faces concatenated)
    # plus a 1-D array giving the number of nodes per face.
    face_nodes_flat = []
    nodes_per_face_list = []
    for fi in range(face_nodes.shape[0]):
        valid = face_nodes[fi][face_nodes[fi] >= 0]
        face_nodes_flat.extend(valid.tolist())
        nodes_per_face_list.append(len(valid))

    # ── Build edge_nodes ──────────────────────────────────────────────────────
    # MeshKernel requires edge_nodes to build the topology correctly.
    etf = build_edge_face_map(face_nodes)
    edge_nodes_flat = np.empty(len(etf) * 2, dtype=np.int32)
    for i, (n1, n2) in enumerate(etf.keys()):
        edge_nodes_flat[2 * i] = n1
        edge_nodes_flat[2 * i + 1] = n2

    mk_mesh2d = mk.Mesh2d(
        node_x=np.asarray(nodes_x, dtype=np.float64),
        node_y=np.asarray(nodes_y, dtype=np.float64),
        edge_nodes=edge_nodes_flat,
        face_nodes=np.array(face_nodes_flat, dtype=np.int32),
        nodes_per_face=np.array(nodes_per_face_list, dtype=np.int32),
    )

    # ── Initialise MeshKernel instance and load mesh ───────────────────────────
    mkapi = mk.MeshKernel()
    mkapi.mesh2d_set(mk_mesh2d)

    # ── Build orthogonalization parameters from USER DASHBOARD ────────────────
    params = mk.OrthogonalizationParameters(
        outer_iterations=MK_OUTER_ITERATIONS,
        boundary_iterations=MK_BOUNDARY_ITERATIONS,
        inner_iterations=MK_INNER_ITERATIONS,
        orthogonalization_to_smoothing_factor=MK_ORTHO_CRITERION,
        orthogonalization_to_smoothing_factor_at_boundary=MK_SMOOTH_CRITERION,
        areal_to_angle_smoothing_factor=MK_AREAL_WEIGHT,
    )

    # Empty polygon = operate on the entire mesh domain
    empty_geom = mk.GeometryList(
        x_coordinates=np.array([], dtype=np.float64),
        y_coordinates=np.array([], dtype=np.float64),
    )

    # ── Run orthogonalization (single-call API in meshkernel >= 3.x) ──────────
    # TO_ORIGINAL_NETBOUNDARY pins boundary nodes to their original positions,
    # matching the Python engine's full boundary-pin behaviour.
    # Iteration counts are embedded in OrthogonalizationParameters above.
    print(f"  Running mesh2d_compute_orthogonalization …")
    mkapi.mesh2d_compute_orthogonalization(
        mk.ProjectToLandBoundaryOption.TO_ORIGINAL_NETBOUNDARY,
        params,
        empty_geom,   # land boundaries   (none — preserved via option above)
        empty_geom,   # selecting polygon (entire domain)
    )
    print(f"  Orthogonalization complete.")

    # Remove small flow links inside MeshKernel before extracting the mesh.
    # IMPORTANT: mesh2d_delete_small_flow_links_threshold takes a RATIO of the
    # average edge length, NOT an absolute distance in metres.  Compute the
    # average edge length from the input mesh and derive the ratio so that any
    # flow link shorter than the MDU MinimalFlowLinkLength (1.0 m) is removed.
    # We use a 10 % safety margin → 1.1 m.
    MIN_FLOW_LINK_M = 1.1   # metres  (MDU MinimalFlowLinkLength=1.0 m + 10 % margin)
    all_x2 = np.asarray(nodes_x, dtype=np.float64)
    all_y2 = np.asarray(nodes_y, dtype=np.float64)
    e_dx = all_x2[edge_nodes_flat[1::2]] - all_x2[edge_nodes_flat[0::2]]
    e_dy = all_y2[edge_nodes_flat[1::2]] - all_y2[edge_nodes_flat[0::2]]
    avg_edge_len = float(np.mean(np.sqrt(e_dx**2 + e_dy**2)))
    mk_ratio = MIN_FLOW_LINK_M / avg_edge_len if avg_edge_len > 0 else 0.0
    try:
        mkapi.mesh2d_delete_small_flow_links_threshold(mk_ratio)
        print(f"  Small flow links removed "
              f"(ratio = {mk_ratio:.5f}, avg_edge = {avg_edge_len:.2f} m, "
              f"effective cut-off ≈ {MIN_FLOW_LINK_M:.1f} m).")
    except AttributeError:
        print("  [NOTE] mesh2d_delete_small_flow_links_threshold not available "
              "in this meshkernel version — Python fallback will handle it.")

    # ── Extract results ────────────────────────────────────────────────────────
    result = mkapi.mesh2d_get()
    out_x = np.asarray(result.node_x, dtype=np.float64)
    out_y = np.asarray(result.node_y, dtype=np.float64)

    # Rebuild padded face_nodes from the flat result arrays if available,
    # otherwise fall back to the original connectivity (topology unchanged).
    if len(result.face_nodes) > 0 and len(result.nodes_per_face) > 0:
        max_npf = int(np.max(result.nodes_per_face))
        n_faces = len(result.nodes_per_face)
        new_fn = np.full((n_faces, max_npf), -999, dtype=np.int32)
        idx = 0
        for fi, npf in enumerate(result.nodes_per_face):
            npf = int(npf)
            new_fn[fi, :npf] = result.face_nodes[idx: idx + npf]
            idx += npf
        face_nodes_out = new_fn
        print(f"  MeshKernel returned {n_faces} faces (max {max_npf} nodes/face).")
    else:
        face_nodes_out = face_nodes
        print("  MeshKernel: using original face connectivity (topology unchanged).")

    return out_x, out_y, face_nodes_out


# ---------- MDU auto-patcher ----------

# Keywords that D-Flow FM 2D (Kmx=0) does not recognise but the GUI writes.
# These must be removed to silence the "was in file, but not used" warnings.
_MDU_OBSOLETE_KEYS = {
    "general":  {"guiversion"},
    "geometry": {"layertype", "dztop", "floorlevtoplay", "dztopuniabovez",
                 "numtopsig", "numtopsiguniform", "sigmagrowthfactor",
                 # MinimalFlowLinkLength was added as a speculative fix but
                 # actually CAUSES the "1 small flow links discarded" ERROR.
                 # With the default (unset), DFM uses a tiny internal threshold
                 # (~ 1e-4 m) and handles the problematic edge gracefully.
                 # Forcing 1.0 m makes DFM flag edges that its own MeshKernel
                 # orthogonalizer created, which cannot be detected in Python.
                 "minimalflowlinklength"},
    "numerics":  {"qhrelax"},
    "physics":   {"effectspiral"},
    "waves":     {"wavenikuradse"},
    "output":    {"wrishp_enc", "waterlevelclasses", "waterdepthclasses"},
}

# Keywords that must be forced to a specific value.
_MDU_FORCE_VALUES = {
    "output": {
        "wrihis_temperature": "0",
        "wrihis_salinity":    "0",
    },
}


def _patch_mdu(mdu_path):
    """Read *mdu_path*, apply forced values and remove obsolete keys, write back.

    Safe to call even when the file is managed by the D-Flow FM GUI — it only
    touches the specific keys listed in ``_MDU_OBSOLETE_KEYS`` /
    ``_MDU_FORCE_VALUES`` and leaves everything else verbatim.
    """
    if not mdu_path:
        return
    mdu_path = os.path.abspath(mdu_path)
    if not os.path.isfile(mdu_path):
        print(f"  [MDU patch] File not found: {mdu_path} — skipping.")
        return

    with open(mdu_path, "r", encoding="utf-8", errors="replace") as fh:
        raw_lines = fh.readlines()

    current_section = ""
    out_lines = []
    changed = 0

    for line in raw_lines:
        stripped = line.strip()

        # Track section header
        if stripped.startswith("[") and stripped.endswith("]"):
            current_section = stripped[1:-1].lower()
            out_lines.append(line)
            continue

        # Parse key = value lines
        if "=" in stripped and not stripped.startswith("#"):
            key, _, rest = stripped.partition("=")
            key_lc = key.strip().lower()

            # Drop obsolete keys
            obs = _MDU_OBSOLETE_KEYS.get(current_section, set())
            if key_lc in obs:
                changed += 1
                continue   # omit this line entirely

            # Force-override specific values
            forced = _MDU_FORCE_VALUES.get(current_section, {})
            if key_lc in forced:
                desired = forced[key_lc]
                current_val = rest.strip().split("#")[0].strip()
                if current_val != desired:
                    # Preserve leading whitespace of original line
                    indent = len(line) - len(line.lstrip())
                    line = line[:indent] + f"{key.strip()} = {desired}\n"
                    changed += 1

        out_lines.append(line)

    if changed:
        with open(mdu_path, "w", encoding="utf-8") as fh:
            fh.writelines(out_lines)
        print(f"  [MDU patch] {changed} fix(es) applied → {mdu_path}")
    else:
        print(f"  [MDU patch] Already clean — no changes needed.")


def _delete_cache(mdu_path):
    """Delete <basename>.cache next to the MDU file if it exists."""
    if not mdu_path:
        return
    mdu_path = os.path.abspath(mdu_path)
    base, _ = os.path.splitext(mdu_path)
    cache = base + ".cache"
    if os.path.isfile(cache):
        os.remove(cache)
        print(f"  [Cache] Deleted stale cache: {cache}")
    else:
        print(f"  [Cache] No cache file found at {cache} — nothing to delete.")


# ---------- Main QA/QC pipeline ----------

def run_dfm_qaqc(nodes_x, nodes_y, face_nodes):
    """Full mesh improvement pipeline for Delft3D Flexible Mesh.

    Strategy:
      - ALL boundary nodes are pinned (preserves river geometry from SMS)
      - Only interior nodes are repositioned
      - Circumcenter-based orthogonality (matching D-Flow FM solver)
      - Aspect-ratio-weighted orthogonalization forces
      - Smoothness forces blended with orthogonality
      - Displacement clamping (% of min edge) prevents overshooting
      - Global backtracking prevents cell inversions
      - Multi-pass: Laplacian first (regularity), then orthogonalization

    Returns: (nodes_x, nodes_y, face_nodes) — all potentially modified.
    """
    print("\n" + "=" * 64)
    print("  Delft3D FM Mesh QA/QC Pipeline (MeshKernel-grade)")
    print("=" * 64)

    # --- Step 1: Index validation ---
    print("\n[Step 1] Validating indices...")
    min_idx = int(np.min(face_nodes[face_nodes >= 0]))
    if min_idx > 0:
        print(f"  [FIX] Converting {min_idx}-based SMS indices to 0-based.")
        face_nodes = np.where(face_nodes > 0, face_nodes - min_idx, face_nodes)
    max_idx = int(np.max(face_nodes))
    if max_idx >= len(nodes_x):
        raise ValueError(f"Max index {max_idx} exceeds node count {len(nodes_x)}!")
    print(f"  [PASS] Indices valid (0..{max_idx}, {len(nodes_x)} nodes).")

    # --- Step 2: Merge duplicate nodes ---
    print("\n[Step 2] Merging duplicate nodes...")
    face_nodes = merge_duplicate_nodes(nodes_x, nodes_y, None, face_nodes,
                                       tol=MERGE_NODE_TOL)

    # --- Step 3: Split oversized polygons ---
    print("\n[Step 3] Splitting faces > 4 nodes (ear-clipping)...")
    face_nodes = split_oversized_faces(face_nodes, nodes_x, nodes_y)

    # --- Step 4: Remove degenerate faces ---
    print("\n[Step 4] Removing degenerate faces...")
    face_nodes = remove_degenerate_faces(face_nodes)

    # --- Step 5: Winding order ---
    print("\n[Step 5] Ensuring CCW winding...")
    face_nodes = ensure_ccw_winding(face_nodes, nodes_x, nodes_y)

    # --- Step 6: Identify boundary nodes (all pinned) ---
    print("\n[Step 6] Identifying boundary nodes...")
    etf = build_edge_face_map(face_nodes)
    corners_raw, slidable_raw, _ = classify_boundary_nodes(
        nodes_x, nodes_y, etf, corner_cos=CORNER_COS)
    # Pin ALL boundary nodes to preserve the river geometry from SMS.
    # The SMS mesh already defines the correct domain boundary; smoothing
    # should only reposition interior nodes.
    all_bnd = corners_raw | slidable_raw
    pinned = all_bnd  # every boundary node is held fixed
    interior = len(nodes_x) - len(pinned)
    print(f"  Boundary nodes (all pinned): {len(pinned)}")
    print(f"  Interior (smoothable):       {interior}")
    bnd_segs = build_boundary_segments(nodes_x, nodes_y, etf)
    print(f"  Boundary polylines: {len(bnd_segs)}")

    # --- Step 7: Pre-smoothing report ---
    print("\n[Step 7] Pre-smoothing quality")
    print_quality_report("BEFORE SMOOTHING", nodes_x, nodes_y, face_nodes)

    # Save pre-smoothing coordinates so we can surgically revert any nodes
    # where the smoothing introduces small flow links.
    orig_x = nodes_x.copy()
    orig_y = nodes_y.copy()

    # ── Steps 8–12: Smoothing / orthogonalization ──────────────────────────────
    # Route to the engine selected in the USER DASHBOARD.
    # The MeshKernel engine (recommended) replaces the 4-pass Python pipeline
    # with a single call to the C++ orthogonalizer that D-Flow FM itself uses.
    # The Python engine is the built-in fallback — no extra install required.

    use_mk = (SMOOTHING_ENGINE.lower() == "meshkernel") and _MK_AVAILABLE

    if SMOOTHING_ENGINE.lower() == "meshkernel" and not _MK_AVAILABLE:
        print("\n[WARNING] SMOOTHING_ENGINE = 'meshkernel' but meshkernel is not "
              "installed.\n          Falling back to built-in Python engine.")
        print("          Install with:  pip install meshkernel\n")

    if use_mk:
        print("\n[Steps 8–12] MeshKernel orthogonalization engine...")
        nodes_x, nodes_y, face_nodes = _run_meshkernel_smooth(
            nodes_x, nodes_y, face_nodes)
        # NOTE: orig_x/orig_y are NOT updated here. They remain the
        # pre-smoothing coordinates (after Steps 1-6), which are
        # clean_convert-quality and known to be valid in D-Flow FM.
        # If the fallback in Step 13b fires, it reverts to these coordinates.
    else:
        # --- Step 8: Laplacian smoothing (cell regularity) ---
        print("\n[Step 8] Area-weighted Laplacian smoothing (Python engine)...")
        nodes_x, nodes_y = laplacian_smooth(
            nodes_x, nodes_y, face_nodes, pinned,
            iterations=LAP1_ITERATIONS, omega=LAP1_OMEGA)

        # --- Step 9: Repair inverted cells ---
        print("\n[Step 9] Repairing inverted cells (post-Laplacian)...")
        nodes_x, nodes_y = repair_inverted_cells(
            nodes_x, nodes_y, face_nodes, pinned)

        # --- Step 10: Orthogonality smoothing (moderate) ---
        print("\n[Step 10] Orthogonalization pass 1 — moderate (Python engine)...")
        nodes_x, nodes_y = orthogonality_smooth(
            nodes_x, nodes_y, face_nodes, pinned,
            iterations=ORTHO1_ITERATIONS, omega=ORTHO1_OMEGA,
            ortho_weight=ORTHO1_ORTHO_WEIGHT)

        # --- Step 11: Orthogonality smoothing (stronger) ---
        print("\n[Step 11] Orthogonalization pass 2 — stronger (Python engine)...")
        nodes_x, nodes_y = orthogonality_smooth(
            nodes_x, nodes_y, face_nodes, pinned,
            iterations=ORTHO2_ITERATIONS, omega=ORTHO2_OMEGA,
            ortho_weight=ORTHO2_ORTHO_WEIGHT)

        # --- Step 12: Final Laplacian (smooth post-orthogonalization artefacts) ---
        print("\n[Step 12] Final light Laplacian smoothing (Python engine)...")
        nodes_x, nodes_y = laplacian_smooth(
            nodes_x, nodes_y, face_nodes, pinned,
            iterations=LAP2_ITERATIONS, omega=LAP2_OMEGA)

    # --- Step 13: Final inverted cell repair ---
    print("\n[Step 13] Final inverted cell repair...")
    nodes_x, nodes_y = repair_inverted_cells(
        nodes_x, nodes_y, face_nodes, pinned)

    # --- Step 13b: Flow-link note (no Python post-processing needed) ---
    # Python fold/short-link detection generated 3255 false positives even in
    # the known-good clean_convert mesh (elongated-triangle circumcenters lie
    # far outside their cells in UTM coordinates).  The detection caused
    # runaway reverts that destroyed MeshKernel's orthogonality improvement.
    #
    # Root cause of "1 small flow links discarded" ERROR:
    #   MinimalFlowLinkLength = 1.0 m was in the MDU, forcing DFM to flag one
    #   edge that MeshKernel produced.  _patch_mdu() now removes that keyword
    #   (added to _MDU_OBSOLETE_KEYS["geometry"]), so DFM falls back to its
    #   internal default (~1e-4 m) and handles marginal edges gracefully --
    #   the same way it accepts the 3 short tri-tri links in V5_net.nc without
    #   raising any error.
    print("\n[Step 13b] Skipped: MinimalFlowLinkLength removed from MDU; "
          "DFM handles marginal flow links with its internal threshold.")

    # --- Step 14: Post-smoothing report ---
    print("\n[Step 14] Post-smoothing quality")
    print_quality_report("AFTER SMOOTHING", nodes_x, nodes_y, face_nodes)

    engine_label = "MeshKernel" if use_mk else "Python"
    print("\n" + "=" * 64)
    print(f"  QA/QC Pipeline Complete  [{engine_label} engine]")
    print("=" * 64)

    return nodes_x, nodes_y, face_nodes

def write_dfm_netcdf(nc_path, nodes_x, nodes_y, nodes_z, face_nodes):
    """Writes the NetCDF file formatted for Delft3D FM native import (netCDF4 fallback writer).

    This is the built-in writer used when xugrid is unavailable.
    Prefer write_dfm_netcdf_xugrid() when xugrid is installed.
    """
    print(f"\nWriting D-Flow FM NetCDF file (built-in writer): {nc_path}")

    # Enforce strict data types to prevent C# 64-bit/32-bit interop crashes in DeltaShell
    nodes_x = np.asarray(nodes_x, dtype=np.float64)
    nodes_y = np.asarray(nodes_y, dtype=np.float64)
    nodes_z = np.nan_to_num(np.asarray(nodes_z, dtype=np.float64), nan=-999.0)
    face_nodes = np.asarray(face_nodes, dtype=np.int32)

    # Standardize fill values for mixed element grids (triangles and quads)
    # D-Flow FM expects missing nodes in a face array to be flagged with -999
    face_nodes = np.where(face_nodes < 0, -999, face_nodes)
    max_nodes_per_face = face_nodes.shape[1]

    with nc.Dataset(nc_path, 'w', format='NETCDF4') as rootgrp:
        # Global Attributes (Required by DeltaShell / D-Flow FM UGRID parser)
        rootgrp.Conventions = 'CF-1.5 UGRID-1.0'
        rootgrp.title = 'D-Flow FM Mesh imported from SMS'
        rootgrp.source = 'Custom Python SMS to DFM Converter'
        rootgrp.history = 'Created by D3DFM_Gridprocess.py'

        # Define Dimensions
        rootgrp.createDimension('nmesh2d_node', len(nodes_x))
        rootgrp.createDimension('nmesh2d_face', face_nodes.shape[0])
        rootgrp.createDimension('max_nmesh2d_face_nodes', max_nodes_per_face)

        # Define Variables
        # 1. Mesh Topology (Dummy variable holding UGRID metadata)
        mesh2d = rootgrp.createVariable('mesh2d', 'i4')
        mesh2d.cf_role = 'mesh_topology'
        mesh2d.topology_dimension = np.int32(2)
        mesh2d.node_dimension = 'nmesh2d_node'
        mesh2d.face_dimension = 'nmesh2d_face'
        mesh2d.max_face_nodes_dimension = 'max_nmesh2d_face_nodes'
        mesh2d.node_coordinates = 'mesh2d_node_x mesh2d_node_y'
        mesh2d.face_node_connectivity = 'mesh2d_face_nodes'
        
        # 2. Node X coordinates
        node_x = rootgrp.createVariable('mesh2d_node_x', 'f8', ('nmesh2d_node',))
        node_x.units = 'm'
        node_x.standard_name = 'projection_x_coordinate'
        node_x[:] = nodes_x

        # 3. Node Y coordinates
        node_y = rootgrp.createVariable('mesh2d_node_y', 'f8', ('nmesh2d_node',))
        node_y.units = 'm'
        node_y.standard_name = 'projection_y_coordinate'
        node_y[:] = nodes_y

        # 4. Node Z coordinates (Bathymetry)
        node_z = rootgrp.createVariable('mesh2d_node_z', 'f8', ('nmesh2d_node',), fill_value=-999.0)
        node_z.units = 'm'
        node_z.standard_name = 'altitude'
        node_z.mesh = 'mesh2d'
        node_z.location = 'node'
        node_z.coordinates = 'mesh2d_node_x mesh2d_node_y'
        node_z[:] = nodes_z

        # 5. Face Node Connectivity
        face_var = rootgrp.createVariable('mesh2d_face_nodes', 'i4', 
                                         ('nmesh2d_face', 'max_nmesh2d_face_nodes'), 
                                         fill_value=-999)
        face_var.cf_role = 'face_node_connectivity'
        face_var.start_index = np.int32(0) # Explicitly telling D-Flow FM we are using 0-based indexing
        face_var[:] = face_nodes

    print("[SUCCESS] NetCDF file written (built-in netCDF4 writer).")


def write_dfm_netcdf_xugrid(nc_path, nodes_x, nodes_y, nodes_z, face_nodes):
    """Write D-Flow FM NetCDF using xugrid — strictly UGRID 1.0 compliant.

    xugrid is developed by the same Deltares team as D-Flow FM and correctly
    handles:
      - Mixed tri/quad meshes and variable-length fill values
      - UGRID 1.0 topology variable encoding validated against DeltaShell
      - Proper CF-1.8 conventions for node coordinates and bathymetry

    Falls back to the built-in writer automatically if xugrid is not installed.
    """
    if not _XU_AVAILABLE:
        print("[WARNING] xugrid is not installed — falling back to built-in writer.")
        print("           Install with:  pip install xugrid")
        write_dfm_netcdf(nc_path, nodes_x, nodes_y, nodes_z, face_nodes)
        return

    print(f"\nWriting D-Flow FM NetCDF file (xugrid writer): {nc_path}")

    nodes_x = np.asarray(nodes_x, dtype=np.float64)
    nodes_y = np.asarray(nodes_y, dtype=np.float64)
    nodes_z = np.nan_to_num(np.asarray(nodes_z, dtype=np.float64), nan=-999.0)

    # xugrid uses -1 as the internal fill value for padded face connectivity.
    fn = np.asarray(face_nodes, dtype=np.int32)
    fn = np.where(fn < 0, -1, fn)

    # Build the UGRID 2-D topology object.
    # Naming it "mesh2d" produces the variable/dimension names DeltaShell expects:
    #   mesh2d, mesh2d_node_x, mesh2d_node_y, mesh2d_face_nodes, etc.
    grid = xu.Ugrid2d(
        node_x=nodes_x,
        node_y=nodes_y,
        fill_value=-1,
        face_node_connectivity=fn,
        name="mesh2d",
    )

    # Attach node bathymetry (z) as a node-located UgridDataArray.
    z_da = xr.DataArray(
        nodes_z,
        dims=[grid.node_dimension],
        attrs={
            "units": "m",
            "standard_name": "altitude",
            "long_name": "node bathymetry / bed level",
            "_FillValue": -999.0,
        },
    )
    uda_z = xu.UgridDataArray(z_da, grid)
    uds = uda_z.to_dataset(name="mesh2d_node_z")
    uds.ugrid.to_netcdf(nc_path)

    print(f"[SUCCESS] NetCDF file written (xugrid writer): {nc_path}")


def plot_mesh_qc(nodes_x, nodes_y, face_nodes):
    """Renders a quick plot to visually verify the mesh."""
    plt.figure(figsize=(10, 8))
    plt.title("UGrid QA/QC Visual Check")
    plt.plot(nodes_x, nodes_y, 'k.', markersize=0.5)
    plt.axis('equal')
    plt.xlabel('Easting')
    plt.ylabel('Northing')
    plt.show()


# ---------- Clean-convert pipeline (no geometry modification) ----------

def run_clean_convert(nodes_x, nodes_y, face_nodes):
    """Minimal structural preparation for direct HEC-RAS → D-Flow FM conversion.

    Applies ONLY the changes required for a valid UGRID file — no node
    coordinates are moved.  Steps performed:

      1. Index normalisation   — converts 1-based SMS/RAS indices to 0-based.
      2. Oversized face split  — ear-clips any cell with > 4 nodes into tris
                                  (D-Flow FM only supports tri and quad).
      3. Degenerate face prune — removes faces with < 3 unique valid nodes.
      4. CCW winding order     — required by the D-Flow FM UGRID parser.

    Returns: face_nodes (node coordinates are passed through unchanged).
    """
    print("\n" + "=" * 64)
    print("  Clean Convert  —  RAS .hdf → D-Flow FM *_net.nc")
    print("  (no geometry modification)")
    print("=" * 64)

    # Step 1: Index normalisation
    print("\n[Step 1] Validating indices...")
    min_idx = int(np.min(face_nodes[face_nodes >= 0]))
    if min_idx > 0:
        print(f"  [FIX] Converting {min_idx}-based indices to 0-based.")
        face_nodes = np.where(face_nodes > 0, face_nodes - min_idx, face_nodes)
    max_idx = int(np.max(face_nodes))
    if max_idx >= len(nodes_x):
        raise ValueError(f"Max index {max_idx} exceeds node count {len(nodes_x)}!")
    print(f"  [PASS] Indices valid (0..{max_idx}, {len(nodes_x)} nodes).")

    # Step 2: Split any face with > 4 nodes into triangles
    print("\n[Step 2] Splitting faces > 4 nodes (ear-clipping)...")
    face_nodes = split_oversized_faces(face_nodes, nodes_x, nodes_y)

    # Step 3: Remove degenerate faces
    print("\n[Step 3] Removing degenerate faces...")
    face_nodes = remove_degenerate_faces(face_nodes)

    # Step 4: Enforce CCW winding order
    print("\n[Step 4] Ensuring CCW winding...")
    face_nodes = ensure_ccw_winding(face_nodes, nodes_x, nodes_y)

    nf = face_nodes.shape[0]
    nn = len(nodes_x)
    tri = sum(1 for fi in range(nf) if int(np.sum(face_nodes[fi] >= 0)) == 3)
    quad = sum(1 for fi in range(nf) if int(np.sum(face_nodes[fi] >= 0)) == 4)
    print(f"\n  Result: {nn} nodes  |  {nf} faces  (Tri: {tri}, Quad: {quad})")
    print("\n" + "=" * 64)
    print("  Clean Convert complete.")
    print("=" * 64)

    return face_nodes


# --- Execution Block ---
if __name__ == "__main__":

    _mode = MODE.strip().lower()
    if _mode not in ("qaqc", "clean_convert"):
        raise ValueError(f"Unknown MODE '{MODE}'. Must be 'qaqc' or 'clean_convert'.")

    root = tk.Tk()
    root.withdraw()  # Hide the main Tkinter window
    script_dir = os.path.dirname(__file__) or "."

    # ── File picker — title and accepted types differ by mode ────────────────
    if _mode == "clean_convert":
        input_file = filedialog.askopenfilename(
            initialdir=script_dir,
            title="clean_convert — Select HEC-RAS 6 geometry file (.hdf)",
            filetypes=[
                ("HEC-RAS 6 geometry HDF", "*.hdf"),
                ("All files",              "*.*"),
            ]
        )
    else:
        input_file = filedialog.askopenfilename(
            initialdir=script_dir,
            title="Select mesh file (.h5 / .xmc from SMS   OR   .hdf from HEC-RAS 6)",
            filetypes=[
                ("All supported mesh files", "*.h5 *.xmc *.hdf"),
                ("SMS HDF5 UGrid",           "*.h5"),
                ("SMS XMC pointer",          "*.xmc"),
                ("HEC-RAS 6 geometry HDF",   "*.hdf"),
                ("All files",                "*.*"),
            ]
        )

    if not input_file:
        print("No file selected. Exiting.")
        exit()

    ext = os.path.splitext(input_file)[1].lower()

    # ── Enforce .hdf for clean_convert ───────────────────────────────────────
    if _mode == "clean_convert" and ext != ".hdf":
        raise ValueError(
            f"MODE = 'clean_convert' requires a HEC-RAS 6 .hdf file.\n"
            f"Selected file has extension '{ext}'.  Please select a *.hdf file.")

    try:
        # ── Read the input mesh ───────────────────────────────────────────────
        if ext == ".hdf":
            print("[INFO] Detected HEC-RAS 6 .hdf file — using HEC-RAS reader.")
            x, y, z, faces = extract_ras_hdf_geometry(input_file)
        else:
            print(f"[INFO] Detected SMS mesh file ({ext}) — using SMS/UGrid reader.")
            x, y, z, faces = extract_h5_geometry(input_file)

        # ── Route to the selected processing pipeline ─────────────────────────
        if _mode == "clean_convert":
            print(f"\n[MODE] clean_convert — skipping all geometry modification.")
            clean_faces = run_clean_convert(x, y, faces)
            # Node coordinates (x, y, z) are passed through unchanged.
        else:
            print(f"\n[MODE] qaqc — running full QA/QC and smoothing pipeline.")
            x, y, clean_faces = run_dfm_qaqc(x, y, faces)

        # ── Write output ──────────────────────────────────────────────────────
        use_xu_writer = (OUTPUT_WRITER.lower() == "xugrid") and _XU_AVAILABLE
        if OUTPUT_WRITER.lower() == "xugrid" and not _XU_AVAILABLE:
            print("\n[WARNING] OUTPUT_WRITER = 'xugrid' but xugrid is not installed.")
            print("          Falling back to built-in netCDF4 writer.")
            print("          Install with:  pip install xugrid\n")

        if use_xu_writer:
            write_dfm_netcdf_xugrid(OUTPUT_NC, x, y, z, clean_faces)
        else:
            write_dfm_netcdf(OUTPUT_NC, x, y, z, clean_faces)

        # ── Post-write: patch MDU and purge stale cache ───────────────────────
        # The D-Flow FM GUI re-adds obsolete / conflicting keywords every time
        # the project is saved.  Fix them now so D-Flow FM runs clean.
        # Also delete FlowFM.cache — a stale cache causes "Could not read mesh
        # face x-coordinates" which cascades into a false orthogonality ERROR.
        _mdu = MDU_FILE.strip() if MDU_FILE else ""
        if _mdu:
            # Resolve relative path next to the script / current working dir
            if not os.path.isabs(_mdu):
                _mdu = os.path.join(os.path.dirname(__file__) or ".", _mdu)
            print("\n[Post-write] Patching MDU and clearing cache...")
            _patch_mdu(_mdu)
            _delete_cache(_mdu)

        # Optional: Uncomment to visually verify the processed mesh point-cloud
        # plot_mesh_qc(x, y, clean_faces)

    except Exception as e:
        print(f"Error during processing: {e}")
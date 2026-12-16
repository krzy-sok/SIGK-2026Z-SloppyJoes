import math
import numpy as np
import torch
import trimesh
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, label
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
from torch_geometric.data import Data


def extract_face_graph(mesh: trimesh.Trimesh) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a face-based graph representation from a triangle mesh.

    Nodes: faces (triangles).
    Edges: bidirectional face adjacency along shared mesh edges.
    Node features (11D per face):
        [0]    sqrt(face_area)
        [1:4]  sorted interior angles / pi
        [4:7]  unit face normal (nx, ny, nz)
        [7:10] face centroid (cx, cy, cz)
        [10]   mean edge length
    """
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    num_faces = len(faces)

    if num_faces == 0:
        return torch.zeros((0, 11), dtype=torch.float32), torch.zeros((2, 0), dtype=torch.long)

    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]

    e0 = v1 - v0
    e1 = v2 - v1
    e2 = v0 - v2

    len0 = np.linalg.norm(e0, axis=1)
    len1 = np.linalg.norm(e1, axis=1)
    len2 = np.linalg.norm(e2, axis=1)

    cross = np.cross(v1 - v0, v2 - v0)
    cross_norm = np.linalg.norm(cross, axis=1)
    areas = 0.5 * cross_norm
    sqrt_area = np.sqrt(np.maximum(areas, 0.0))[:, None]

    normals = np.divide(
        cross,
        np.maximum(cross_norm[:, None], 1e-8),
    )

    # Interior angles at v0, v1, v2 (sorted for permutation invariance within face)
    def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        na = np.maximum(np.linalg.norm(a, axis=1), 1e-8)
        nb = np.maximum(np.linalg.norm(b, axis=1), 1e-8)
        cos_val = np.clip(np.sum(a * b, axis=1) / (na * nb), -1.0, 1.0)
        return np.arccos(cos_val)

    ang0 = _angle(v1 - v0, v2 - v0)
    ang1 = _angle(v0 - v1, v2 - v1)
    ang2 = _angle(v0 - v2, v1 - v2)
    angles = np.sort(np.stack([ang0, ang1, ang2], axis=1), axis=1) / math.pi

    centroids = (v0 + v1 + v2) / 3.0
    mean_edge = ((len0 + len1 + len2) / 3.0)[:, None]

    features = np.concatenate([sqrt_area, angles, normals, centroids, mean_edge], axis=1)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    adj = np.asarray(mesh.face_adjacency, dtype=np.int64)
    if len(adj) > 0:
        src = np.concatenate([adj[:, 0], adj[:, 1]])
        dst = np.concatenate([adj[:, 1], adj[:, 0]])
        edge_index = np.stack([src, dst], axis=0)
    else:
        idx = np.arange(num_faces, dtype=np.int64)
        edge_index = np.stack([idx, idx], axis=0)

    return torch.from_numpy(features), torch.from_numpy(edge_index)


def compute_robust_sdf_grid(
    mesh: trimesh.Trimesh,
    grid_res: int = 64,
    bound: float = 1.15,
    surface_samples: int = 30000,
    shell_voxels: float = 1.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a smooth, watertight SDF grid robust to non-watertight ModelNet10 meshes.

    Uses dense surface unsigned distance + exterior flood-fill + exact 3D EDT:
    - Closed volumes receive negative interior SDF (no double walls).
    - Open / zero-thickness sheets receive a clean ~1-voxel shell so Marching Cubes never drops them.
    """
    pts_surf, _ = trimesh.sample.sample_surface(mesh, surface_samples)
    tree = cKDTree(pts_surf)

    coords = np.linspace(-bound, bound, grid_res, dtype=np.float32)
    voxel_size = float(coords[1] - coords[0])
    gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="ij")
    grid_pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)

    udf, _ = tree.query(grid_pts, workers=-1)
    udf_grid = udf.reshape(grid_res, grid_res, grid_res).astype(np.float32)

    # Mark thin surface shell and flood-fill exterior from the 6 bounding box faces
    occupied = udf_grid <= (shell_voxels * voxel_size)
    free = ~occupied
    labeled, _ = label(free)

    border_labels = set()
    border_labels.update(np.unique(labeled[0, :, :]).tolist())
    border_labels.update(np.unique(labeled[-1, :, :]).tolist())
    border_labels.update(np.unique(labeled[:, 0, :]).tolist())
    border_labels.update(np.unique(labeled[:, -1, :]).tolist())
    border_labels.update(np.unique(labeled[:, :, 0]).tolist())
    border_labels.update(np.unique(labeled[:, :, -1]).tolist())
    border_labels.discard(0)

    exterior = np.isin(labeled, list(border_labels))
    solid = ~exterior

    dist_out = distance_transform_edt(~solid) * voxel_size
    dist_in = distance_transform_edt(solid) * voxel_size
    sdf_grid = (dist_out - dist_in).astype(np.float32)
    return sdf_grid, coords


def sdf_grid_to_mesh(sdf_grid: np.ndarray, bound: float = 1.15, level: float = 0.0) -> trimesh.Trimesh:
    """Extract a triangle mesh from a 3D SDF grid via Marching Cubes."""
    grid_res = sdf_grid.shape[0]
    spacing = (2.0 * bound) / (grid_res - 1)
    verts, faces, normals, _ = marching_cubes(sdf_grid, level=level, spacing=(spacing, spacing, spacing))
    verts = verts - bound
    return trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals, process=False)


def sample_sdf_supervision(
    mesh: trimesh.Trimesh,
    sdf_grid: np.ndarray,
    coords: np.ndarray,
    num_surface: int = 2048,
    num_near_tight: int = 2048,
    num_near_wide: int = 2048,
    num_uniform: int = 2048,
    bound: float = 1.10,
    rng: np.random.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Sample surface, near-surface, and uniform 3D points with ground-truth SDF and normals."""
    if rng is None:
        rng = np.random.default_rng()

    interp = RegularGridInterpolator(
        (coords, coords, coords),
        sdf_grid,
        method="linear",
        bounds_error=False,
        fill_value=float(bound),
    )

    surf_pts, face_idx = trimesh.sample.sample_surface(mesh, num_surface)
    surf_normals = np.asarray(mesh.face_normals[face_idx], dtype=np.float32)
    surf_pts = np.asarray(surf_pts, dtype=np.float32)

    # Near-surface samples around the mesh at two Gaussian scales
    idx_tight = rng.integers(0, num_surface, size=num_near_tight)
    near_tight = surf_pts[idx_tight] + rng.normal(0.0, 0.03, size=(num_near_tight, 3)).astype(np.float32)

    idx_wide = rng.integers(0, num_surface, size=num_near_wide)
    near_wide = surf_pts[idx_wide] + rng.normal(0.0, 0.12, size=(num_near_wide, 3)).astype(np.float32)

    uniform_pts = rng.uniform(-bound, bound, size=(num_uniform, 3)).astype(np.float32)

    query_pts = np.concatenate([surf_pts, near_tight, near_wide, uniform_pts], axis=0)
    query_pts = np.clip(query_pts, float(coords[0]), float(coords[-1])).astype(np.float32)
    query_sdf = interp(query_pts).astype(np.float32)[:, None]

    return {
        "query_pts": torch.from_numpy(query_pts).unsqueeze(0),
        "query_sdf": torch.from_numpy(query_sdf).unsqueeze(0),
        "surface_pts": torch.from_numpy(surf_pts).unsqueeze(0),
        "surface_normals": torch.from_numpy(surf_normals).unsqueeze(0),
    }


def mesh_to_pyg_data(
    input_mesh: trimesh.Trimesh,
    target_mesh: trimesh.Trimesh | None = None,
    sdf_grid: np.ndarray | None = None,
    coords: np.ndarray | None = None,
    mesh_name: str = "",
    category: str = "",
    grid_res: int = 64,
    rng: np.random.Generator | None = None,
) -> Data:
    """Convert an input mesh (and optional target mesh for SDF supervision) into a PyG Data object."""
    x, edge_index = extract_face_graph(input_mesh)
    ref = target_mesh if target_mesh is not None else input_mesh

    if sdf_grid is None or coords is None:
        sdf_grid, coords = compute_robust_sdf_grid(ref, grid_res=grid_res)

    sup = sample_sdf_supervision(ref, sdf_grid, coords, rng=rng)

    return Data(
        x=x,
        edge_index=edge_index,
        query_pts=sup["query_pts"],
        query_sdf=sup["query_sdf"],
        surface_pts=sup["surface_pts"],
        surface_normals=sup["surface_normals"],
        mesh_name=mesh_name,
        category=category,
        num_faces=x.shape[0],
    )

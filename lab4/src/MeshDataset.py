import os
import math
import numpy as np
import torch
import trimesh
from torch.utils.data import Dataset
from .MeshAugmenter import subdivide

from .DatasetDecimator import clean_mesh, load_clean_mesh, normalize_mesh
from .MeshFeatureExtractor import compute_robust_sdf_grid, extract_face_graph, sample_sdf_supervision


def _parse_category(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    return "_".join(stem.split("_")[:-1])


def _safe_decimate(mesh: trimesh.Trimesh, ratio: float) -> trimesh.Trimesh | None:
    target_faces = int(len(mesh.faces) * ratio)
    if target_faces < 12 or target_faces >= len(mesh.faces):
        return None
    simplified = mesh.simplify_quadric_decimation(face_count=target_faces)
    simplified = clean_mesh(simplified)
    if len(simplified.faces) < 4:
        return None
    return normalize_mesh(simplified)


def _rotate_y(mesh: trimesh.Trimesh, angle_rad: float) -> trimesh.Trimesh:
    m = mesh.copy()
    rot = trimesh.transformations.rotation_matrix(angle_rad, [0.0, 1.0, 0.0])
    m.apply_transform(rot)
    return normalize_mesh(m)


def _perturb_vertices(mesh: trimesh.Trimesh, sigma: float, rng: np.random.Generator) -> trimesh.Trimesh:
    m = mesh.copy()
    m.vertices = m.vertices + rng.normal(0.0, sigma, size=m.vertices.shape)
    return normalize_mesh(m)


class MeshGraphDataset(Dataset):
    """PyTorch Geometric dataset of face-graphs paired with SDF supervision.

    Supports:
    - Exact split by original mesh file list (zero leakage between train/val/test).
    - Controlled augmentation (decimation levels, Y-axis rotations, small vertex jitter).
    - Disk caching of extracted graphs and SDF supervision grids.
    """

    def __init__(
        self,
        mesh_files: list[str],
        cache_path: str | None = None,
        augment: bool = False,
        subdivision_steps = 2,
        decimate_ratios: list[float] = [0.5, 0.25, 0.1],
        rotations_deg: list[float] = [0.0, 90.0, 180.0, 270.0],
        grid_res: int = 64,
        seed: int = 42,
        force_rebuild: bool = False,
    ):
        self.mesh_files = list(mesh_files)
        self.cache_path = cache_path
        if cache_path and os.path.isfile(cache_path) and not force_rebuild:
            self.samples = torch.load(cache_path, weights_only=False)
            return

        rng = np.random.default_rng(seed)
        self.samples = []

        for path in self.mesh_files:
            name = os.path.splitext(os.path.basename(path))[0]
            cat = _parse_category(path)
            base_mesh = load_clean_mesh(path, normalize=True)

            # Build orientation variants (only 0 deg when augment=False)
            angles = rotations_deg if augment else (0.0,)
            for deg in angles:
                oriented = base_mesh if deg == 0.0 else _rotate_y(base_mesh, math.radians(deg))
                sdf_grid, coords = compute_robust_sdf_grid(oriented, grid_res=grid_res)
                sup = sample_sdf_supervision(oriented, sdf_grid, coords, rng=rng)

                # Always keep encoder input <= 5000 faces while SDF supervision uses full original mesh
                if len(oriented.faces) > 5000:
                    capped_orig = normalize_mesh(clean_mesh(oriented.simplify_quadric_decimation(face_count=5000)))
                else:
                    capped_orig = oriented

                if augment:
                    variants: list[tuple[str, trimesh.Trimesh]] = [(f"{name}_rot{int(deg)}_orig", capped_orig)]
                    last_mesh = base_mesh
                    for n in range(subdivision_steps):
                        subdivision = subdivide(last_mesh)
                        last_mesh = subdivision
                        variants.append((f"{name}_subdivision_{n}",subdivision ))

                    for r in decimate_ratios:
                        dec = _safe_decimate(oriented, r)
                        if dec is not None:
                            if len(dec.faces) > 5000:
                                dec = normalize_mesh(clean_mesh(dec.simplify_quadric_decimation(face_count=5000)))
                            variants.append((f"{name}_rot{int(deg)}_dec{int(r*100)}", dec))
                    if deg == 0.0:
                        jittered = _perturb_vertices(capped_orig, sigma=0.005, rng=rng)
                        variants.append((f"{name}_jitter", jittered))
                else:
                    dec10 = _safe_decimate(oriented, 0.10)
                    input_m = dec10 if dec10 is not None else capped_orig
                    variants = [(name, input_m)]

                for var_name, in_mesh in variants:
                    x, edge_index = extract_face_graph(in_mesh)
                    from torch_geometric.data import Data

                    self.samples.append(
                        Data(
                            x=x,
                            edge_index=edge_index,
                            query_pts=sup["query_pts"],
                            query_sdf=sup["query_sdf"],
                            surface_pts=sup["surface_pts"],
                            surface_normals=sup["surface_normals"],
                            mesh_name=var_name,
                            base_name=name,
                            category=cat,
                            base_mesh = oriented
                        )
                    )


        if cache_path:
            os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
            torch.save(self.samples, cache_path)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]

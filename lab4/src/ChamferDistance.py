
import numpy as np
import torch
import trimesh


def chamfer_distance(
    mesh1: trimesh.Trimesh,
    mesh2: trimesh.Trimesh,
    num_samples: int = 10000,
    squared: bool = False,
    device: str = "cpu",
    chunk_size: int = 2048,
) -> float:
    """
    Calculate the symmetric Chamfer Distance between two trimesh meshes.

    Args:
        mesh1: First trimesh.Trimesh object.
        mesh2: Second trimesh.Trimesh object.
        num_samples: Number of surface points sampled from each mesh.
        squared: If True, calculate squared Euclidean distances.
        device: PyTorch device ('cpu' or 'cuda').
        chunk_size: Number of points processed per iteration.

    Returns:
        Symmetric Chamfer Distance as a Python float.

    Definition:
        CD(A, B) = mean(min_{b in B} d(a, b))
                 + mean(min_{a in A} d(b, a))

        If squared=True, squared Euclidean distances are used.
    """

    # Validate inputs
    if not isinstance(mesh1, trimesh.Trimesh):
        raise TypeError("mesh1 must be a trimesh.Trimesh object")

    if not isinstance(mesh2, trimesh.Trimesh):
        raise TypeError("mesh2 must be a trimesh.Trimesh object")

    if mesh1.is_empty or mesh2.is_empty:
        raise ValueError("Meshes must not be empty")

    if num_samples <= 0 or chunk_size <= 0:
        raise ValueError("num_samples and chunk_size must be positive")

    # Sample points uniformly from mesh surfaces
    points1, _ = trimesh.sample.sample_surface(mesh1, num_samples)
    points2, _ = trimesh.sample.sample_surface(mesh2, num_samples)

    # Convert to PyTorch tensors
    points1 = torch.as_tensor(
        points1, dtype=torch.float32, device=device
    )
    points2 = torch.as_tensor(
        points2, dtype=torch.float32, device=device
    )

    def nearest_neighbor_distance(source, target):
        distances = []

        # Process in chunks to reduce memory consumption
        for start in range(0, source.shape[0], chunk_size):
            source_chunk = source[start:start + chunk_size]

            # Pairwise Euclidean distances
            dist = torch.cdist(
                source_chunk.unsqueeze(0),
                target.unsqueeze(0),
                p=2
            ).squeeze(0)

            # Nearest neighbor for each source point
            min_dist = torch.min(dist, dim=1).values

            if squared:
                min_dist = min_dist ** 2

            distances.append(min_dist)

        return torch.cat(distances).mean()

    # Symmetric Chamfer Distance
    dist_1_to_2 = nearest_neighbor_distance(points1, points2)
    dist_2_to_1 = nearest_neighbor_distance(points2, points1)

    chamfer = dist_1_to_2 + dist_2_to_1

    return chamfer.item()

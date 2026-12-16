import os
import trimesh


def clean_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Clean duplicate vertices, duplicate/degenerate faces, and unreferenced vertices."""
    mesh = mesh.copy()
    mesh.merge_vertices()
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    return mesh


def normalize_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Normalize mesh vertices into the [-1, 1]^3 bounding box (per project spec)."""
    mesh = mesh.copy()
    mesh.vertices = mesh.vertices - mesh.bounding_box.centroid
    max_extent = float(mesh.extents.max())
    if max_extent > 0:
        mesh.vertices = mesh.vertices / (max_extent / 2.0)
    return mesh


def load_clean_mesh(input_path: str, normalize: bool = True) -> trimesh.Trimesh:
    mesh = trimesh.load(input_path, force="mesh")
    mesh = clean_mesh(mesh)
    if normalize:
        mesh = normalize_mesh(mesh)
    return mesh


def convert_to_obj(input_path: str, output_path: str, normalize: bool = True) -> trimesh.Trimesh:
    mesh = load_clean_mesh(input_path, normalize=normalize)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    mesh.export(output_path)
    return mesh


def decimate_mesh(input_path: str, output_path: str, ratio: float = 0.10, normalize: bool = True) -> trimesh.Trimesh:
    mesh = trimesh.load(input_path, force="mesh")

    # 1. Clean mesh
    mesh = clean_mesh(mesh)

    # 2. Compute target face count
    current_faces = len(mesh.faces)
    target_faces = int(current_faces * ratio)

    if target_faces < 4:
        raise ValueError(
            f"Mesh is too small to decimate further (currently {current_faces} faces)."
        )

    # 3. Quadric Error Metrics (QEM) decimation
    mesh_simplified = mesh.simplify_quadric_decimation(face_count=target_faces)

    # 4. Optional normalization to [-1, 1]^3 bounding box
    if normalize:
        mesh_simplified = normalize_mesh(mesh_simplified)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    mesh_simplified.export(output_path)
    return mesh_simplified


def decimate_dataset(
    folder_original: str,
    folder_processed: str,
    folder_decimated: str,
    ratio: float = 0.10,
    normalize: bool = True,
):
    folder_original = os.path.abspath(folder_original)
    folder_processed = os.path.abspath(folder_processed)
    folder_decimated = os.path.abspath(folder_decimated)
    os.makedirs(folder_processed, exist_ok=True)
    os.makedirs(folder_decimated, exist_ok=True)

    for f in sorted(os.listdir(folder_original)):
        if not f.lower().endswith((".off", ".obj")):
            continue
        src_path = os.path.join(folder_original, f)
        stem = os.path.splitext(f)[0]
        processed_path = os.path.join(folder_processed, f"{stem}.obj")
        decimated_path = os.path.join(folder_decimated, f"{stem}.obj")
        convert_to_obj(src_path, processed_path, normalize=normalize)
        decimate_mesh(src_path, decimated_path, ratio=ratio, normalize=normalize)

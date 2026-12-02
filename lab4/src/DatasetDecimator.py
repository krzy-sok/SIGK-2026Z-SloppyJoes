import trimesh
import os
import datasets

def decimate_dataset(folder_original, folder_processed, folder_decimated):
    folder_original = os.path.abspath(folder_original)
    folder_decimated  =os.path.abspath(folder_decimated)
    for f in os.listdir(folder_original):
        img_path = os.path.join(folder_original, f)
        processed_path = os.path.join(folder_processed, f)+".obj"
        decimated_path = os.path.join(folder_decimated, f)+".obj"
        # breakpoint()
        convert_to_obj(img_path, processed_path)
        decimate_mesh(img_path, decimated_path)

def convert_to_obj(input_path, output_path):
    breakpoint()
    mesh = trimesh.load(input_path, force='mesh')
    mesh.merge_vertices()
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    mesh.export(output_path)


def decimate_mesh(input_path, output_path, ratio=0.10, normalize=True):
    breakpoint()
    mesh = trimesh.load(input_path, force='mesh')
    # 1. Clean mesh
    mesh.merge_vertices()
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    # 2. Compute target face count
    current_faces = len(mesh.faces)
    target_faces = int(current_faces * ratio)
    if target_faces < 4:
        raise ValueError(f"Mesh is too small to decimate further "
            f"(currently {current_faces} faces).")
    # 3. Quadric Error Metrics (QEM) decimation
    mesh_simplified = (
        mesh.simplify_quadric_decimation(face_count=target_faces)
    )
    # 4. Optional normalization to [-1, 1]^3 bounding box
    if normalize:
        mesh_simplified.vertices -= mesh_simplified.bounding_box.centroid
        max_extent = mesh_simplified.extents.max()
        if max_extent > 0:
            mesh_simplified.vertices /= (max_extent / 2.0)
    mesh_simplified.export(output_path)
    return mesh_simplified
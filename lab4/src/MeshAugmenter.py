import trimesh

def augment_mesh(mesh: trimesh.Trimesh, subdivide_levels, decimate_ratios):
    subdivided = [mesh]
    for level in range(subdivide_levels):
        subdivided.append(subdivide(subdivided[-1]))
    decimated = []
    for ratio in decimate_ratios:
        for divided in subdivided:
            decimated.append(decimate(divided, ratio))
    return subdivided, decimated
    

def subdivide(mesh: trimesh.Trimesh):
    subdivided_mesh = mesh.copy()
    return subdivided_mesh.subdivide()
        

def decimate(mesh: trimesh.Trimesh, ratio=0.10, normalize=True):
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
    return mesh_simplified
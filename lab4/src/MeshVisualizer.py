import trimesh
import numpy as np
import math
import os
import pathlib


def visualize_mesh(img_path, random_colors = True):
    # breakpoint()
    img_path = os.path.abspath(img_path)
    mesh = trimesh.load(img_path, force='mesh')
    if random_colors:
        # mesh.visual = mesh.visual.to_color()
        for facet in mesh.facets:
            mesh.visual.face_colors[facet] = trimesh.visual.random_color()
    mesh.show()
    m_scene = trimesh.Scene()
    key = pathlib.Path(img_path).stem
    m_scene.add_geometry(mesh, geom_name=key)
    corners = m_scene.bounds_corners[key]   
    r_e = trimesh.transformations.euler_matrix(
        math.radians(45),
        math.radians(45),
        math.radians(45),
        "ryxz",
    )

    t_r = m_scene.camera.look_at(corners, rotation=r_e)
    m_scene.camera_transform = t_r
    data = m_scene.save_image(resolution=(1080,1080))
    path1 = pathlib.Path(img_path)
    name = path1.parent.name +"_" + key + ".png"
    with open(f"./output/image_comp/{name}", "wb") as f:
        f.write(data)
        f.close()

    # image = np.array(Image.open(io.BytesIO(data))) 

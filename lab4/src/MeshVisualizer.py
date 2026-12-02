import trimesh
import os

def visualize_mesh(img_path, random_colors = True):
    # breakpoint()
    img_path = os.path.abspath(img_path)
    mesh = trimesh.load(img_path, force='mesh')
    if random_colors:
        # mesh.visual = mesh.visual.to_color()
        for facet in mesh.facets:
            mesh.visual.face_colors[facet] = trimesh.visual.random_color()
    mesh.show()
    pass

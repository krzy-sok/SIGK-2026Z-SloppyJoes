import trimesh
import numpy as np
import math
import os
import pathlib
import argparse
import sys
import io
import matplotlib.pyplot as plt

def screenshot_mesh(mesh: trimesh.Trimesh, key, out_dir, out_name):
    pathlib.Path(out_dir).mkdir(parents=True, exist_ok=True)
    m_scene = trimesh.Scene()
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
    name = out_name + ".png"
    with open(f"{out_dir}/{name}", "wb") as f:
        f.write(data)
        f.close()


def draw_comparison(meshes: list[trimesh.Trimesh], names: list[str], out_path):
    if len(meshes) != len(names):
        raise ValueError("meshes and names must contain the same number of items")
    if not meshes:
        raise ValueError("at least one mesh is required")

    output_path = pathlib.Path(out_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, len(meshes), figsize=(5 * len(meshes), 5), squeeze=False)
    rotation = trimesh.transformations.euler_matrix(
        math.radians(45),
        math.radians(45),
        math.radians(45),
        "ryxz",
    )

    try:
        for ax, mesh, name in zip(axes[0], meshes, names):
            scene = trimesh.Scene()
            scene.add_geometry(mesh, geom_name=name)
            corners = scene.bounds_corners[name]
            scene.camera_transform = scene.camera.look_at(corners, rotation=rotation)
            image_data = scene.save_image(resolution=(720, 720))
            if image_data is None:
                raise RuntimeError(f"Failed to render mesh: {name}")

            image = plt.imread(io.BytesIO(image_data), format="png")
            ax.imshow(image)
            ax.set_title(name)
            ax.axis("off")

        fig.tight_layout()
        fig.savefig(output_path, bbox_inches="tight")
    finally:
        plt.close(fig)

def display_mesh_3d(mesh, random_colors = True):
    if random_colors:
        for facet in mesh.facets:
            mesh.visual.face_colors[facet] = trimesh.visual.random_color()
    mesh.show()


def main(arguments):
    parser = argparse.ArgumentParser(description="SIGK Projekt 3 - Neural Phong Renderer (cGAN)")
    parser.add_argument("-s", "--screenshot", action="store_true", help="take a screenshot of a given mash")
    parser.add_argument("-v", "--visualize", action="store_true", help="display 3d view of given mash")
    parser.add_argument("--path", help="Path to mesh file")
    parser.add_argument("--screenshot_name", help="Output name for screenshot file", default="mesh_screen.png")
    parser.add_argument("--screenshot_path", help="Dir to place mesh screenshot in", default="./output/images")


    args = parser.parse_args(arguments[1:])
    if not args.path:
        print("Path is mandatory when running as standalone.")
        return

    if not any([args.screenshot, args.visualize]):
        print("At least on of [--screenshot, --visualize] options needed")
        return
    
    img_path = os.path.abspath(args.path)
    mesh = trimesh.load(img_path, force='mesh')

    if(args.visualize):
        display_mesh_3d(mesh)

    if(args.screenshot):
        screenshot_mesh(mesh, pathlib.Path(img_path).stem, args.screenshot_path, args.screenshot_name)

if __name__ == "__main__":
    main(sys.argv)
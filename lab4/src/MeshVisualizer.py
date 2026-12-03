import trimesh
import numpy as np
import math
import os
import pathlib
import argparse
import sys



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
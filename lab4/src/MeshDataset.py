import torch
from torch.utils.data import Dataset
import numpy as np
import trimesh
import os
from .MeshAugmenter import augment_mesh, decimate

class MeshDataset(Dataset):
    def __init__(self, image_path: str = "./output/original", subdivide_steps = 2, decimate_ratios = [0.9, 0.75, 0.5, 0.25, 0.1]):
        self.files = sorted(
            [
                os.path.join(image_path, f)
                for f in os.listdir(image_path)
            ]
        )
        self.meshes = []
        for file in self.files:
            mesh = loadMesh(file)
            subdivided, decimated = augment_mesh(mesh, subdivide_steps, decimate_ratios)
            self.meshes = self.meshes + subdivided + decimated

    def __len__(self):
        return len(self.meshes)

    def __getitem__(self, idx):
        return self.meshes[idx]

class MeshValidationDataset(Dataset):
    def __init__(self, image_path: str = "./output/original", decimate_ratio = 0.1):
        self.files = sorted(
            [
                os.path.join(image_path, f)
                for f in os.listdir(image_path)
            ]
        )
        self.decimate_ratio = decimate_ratio
        self.meshes = []
        for file in self.files:
            self.meshes.append(loadMesh(file))

    def __len__(self):
        return len(self.meshes)

    def __getitem__(self, idx):
        mesh = self.meshes[idx]
        decimated = decimate(mesh, self.decimate_ratio)
        return mesh, decimated


def loadMesh(input_path):
    input_path = os.path.abspath(input_path)
    mesh = trimesh.load(input_path, force='mesh')
    # 1. Clean mesh
    mesh.merge_vertices()
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    return mesh
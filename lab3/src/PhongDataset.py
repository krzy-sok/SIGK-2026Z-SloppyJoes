import torch
from torch.utils.data import Dataset
from torchvision import transforms
import numpy as np
import os
from PIL import Image


class PhongSceneData:
    def __init__(self, ball_coords: tuple, light_coords: tuple, color: tuple, shininess: float):
        self.ball_coords = [float(bc) for bc in ball_coords]
        self.light_coords = [float(lc) for lc in light_coords]
        self.color = [float(c) for c in color]
        self.shininess = float(shininess)

    def toNpArray(self):
        return np.array(
            [*self.ball_coords, *self.light_coords, *self.color, self.shininess],
            dtype=np.float32,
        )


class PhongDataset(Dataset):
    def __init__(self, image_path: str = "./output", offset=0, count=3000, preload: bool = True):
        self.images = sorted(
            [
                os.path.join(image_path, f)
                for f in os.listdir(image_path)
                if f.endswith(".png") and os.path.isfile(os.path.join(image_path, f))
            ]
        )
        limit = offset + count
        if limit > len(self.images):
            limit = len(self.images)
        self.images = self.images[offset:limit]
        self.coords = [
            torch.from_numpy(self.get_coords_from_filename(filename).toNpArray())
            for filename in self.images
        ]
        self.preloaded_images = None
        if preload:
            self.preloaded_images = [
                torch.from_numpy(np.array(Image.open(path).convert("RGB"))).permute(2, 0, 1)
                for path in self.images
            ]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        if self.preloaded_images is not None:
            image = self.preloaded_images[idx]
        else:
            image = torch.from_numpy(np.array(Image.open(self.images[idx]).convert("RGB"))).permute(2, 0, 1)
        return image.float() / 255.0, self.coords[idx]

    def get_coords_from_filename(self, filename: str):
        stem = os.path.splitext(os.path.basename(filename))[0]
        split = stem.split("_")
        # format: image_{frame}_{bx}_{by}_{bz}_{lx}_{ly}_{lz}_{r}_{g}_{b}_{shininess}
        return PhongSceneData(
            (split[2], split[3], split[4]),
            (split[5], split[6], split[7]),
            (split[8], split[9], split[10]),
            split[11],
        )
        
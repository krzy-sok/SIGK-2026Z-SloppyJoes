import torch
from torch.utils.data import Dataset
from torchvision import transforms
import numpy as np
import os
from PIL import Image


class PhongSceneData:
    def __init__(self, ball_coords: tuple, light_coords: tuple, color: tuple):
        self.ball_coords = [float(bc) for bc in ball_coords]
        self.light_coords = [float(lc) for lc in light_coords]
        self.color = [float(c) for c in color]

    def toNpArray(self):
        return np.array([self.ball_coords, self.light_coords, self.color])


class PhongDataset(Dataset):
    def __init__(self, image_path: str = "./output", offset = 0, count = 3000):
        self.images = sorted(
            [os.path.join(image_path, f) for f
             in os.listdir(image_path)
             if os.path.isfile(os.path.join(image_path, f))]
             )
        limit = offset+count
        if limit > len(self.images):
            limit = len(self.images)
        self.images = self.images[offset: limit]
        self.coords = []
        for filename in self.images:
            self.coords.append(self.get_coords_from_filename(filename))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = np.array(Image.open(self.images[idx]).convert("RGB"))
        image = torch.from_numpy(image).permute(2, 0, 1)
        return image.float() /255, self.coords[idx].toNpArray()

    def get_coords_from_filename(self, filename: str):
        split = filename.split("_")
        return PhongSceneData((split[1], split[2], split[3]), (split[4], split[5], split[6]), (split[7], split[8], split[9]))
        
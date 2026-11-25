from torchmetrics.functional.image import peak_signal_noise_ratio, structural_similarity_index_measure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
import torch
import numpy as np  
import matplotlib.pyplot as plt
import torch.nn as nn

class Validator:
    def __init__(self, model: nn.Module, lpips_net):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        # TODO validation metrics definition

    def getMetrics(self, validationLoader, images_out = False):


        for i, (gt_image, coords) in enumerate(validationLoader):
            # TODO validation per batch
            pass

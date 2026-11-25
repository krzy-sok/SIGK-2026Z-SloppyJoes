import gc
import torch
import torch.nn as nn
import torch.optim as optim
from random import random


class Trainer:
    def __init__(self, model: nn.Module , learning_rate, epochs):
        self.model = model
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        # print(f"Device used: {self.device}")
        # self.model.to(self.device)

        self.epochs = epochs

        # # TODO loss function
        # self.citerion = nn.L1Loss()
        # self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        # self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, 'min', patience=7, factor=0.5, threshold=1e-7, threshold_mode='abs')

    def train_model(self, trainloader):
        print("Training with Adam optimizer...")

        losses = []

        torch.cuda.empty_cache()
        gc.collect()

        for epoch in range(self.epochs):
            epoch_loss = self.epoch(trainloader, epoch)
            losses.append(epoch_loss)
            print(f"Epoch {epoch+1} finished")
            # print(f'Epoch {epoch + 1}, Loss: {epoch_loss}, Learning Rate: {self.optimizer.param_groups[0]["lr"]}')

        print('Finished Training')
        return losses

    def epoch(self, trainloader, epoch_num):
        running_loss = 0.0
        for i, (gt_image, coords) in enumerate(trainloader):
            gt_image = gt_image.to(self.device)
            # self.optimizer.zero_grad()
            
            # generated = self.model(coords?)

            # loss = self.citerion(outputs, clean_image)
            # TODO loss
            # loss = None
            # loss.backward()
            # torch.nn.utils.clip_grad_norm_(
            #     self.model.parameters(),
            #     max_norm=1.0
            # )
            # self.optimizer.step()
            # running_loss += loss.item()
            running_loss += random()
        epoch_loss = running_loss / len(trainloader)

        # print(coords)
        # print( f"{gt_image.min().item():.4f}")
        # print( f"{gt_image.max().item():.4f}")

        # self.scheduler.step(epoch_loss)
        return epoch_loss
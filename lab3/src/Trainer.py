import gc
import os
import time
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 2e-4,
        epochs: int = 80,
        lambda_adv: float = 0.5,
        lambda_l1: float = 50.0,
        lambda_fg: float = 50.0,
        checkpoint_dir: str = "./checkpoints",
    ):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.epochs = epochs
        self.lambda_adv = lambda_adv
        self.lambda_l1 = lambda_l1
        self.lambda_fg = lambda_fg
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        self.opt_g = optim.Adam(self.model.generator.parameters(), lr=learning_rate, betas=(0.5, 0.999))
        self.opt_d = optim.Adam(self.model.discriminator.parameters(), lr=learning_rate, betas=(0.5, 0.999))
        self.sched_g = optim.lr_scheduler.CosineAnnealingLR(self.opt_g, T_max=max(1, epochs), eta_min=1e-5)
        self.sched_d = optim.lr_scheduler.CosineAnnealingLR(self.opt_d, T_max=max(1, epochs), eta_min=1e-5)
        self.use_amp = self.device.type == "cuda"
        self.scaler_g = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.scaler_d = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    @staticmethod
    def _foreground_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Dilate sphere mask by 1px to supervise both sphere interior and silhouette edge
        mask = (target.sum(dim=1, keepdim=True) > 0.01).float()
        mask = F.max_pool2d(mask, kernel_size=3, stride=1, padding=1)
        abs_diff = (pred - target).abs() * mask
        denom = (mask.sum() * pred.shape[1]).clamp(min=1.0)
        return abs_diff.sum() / denom

    @torch.no_grad()
    def _eval_l1(self, val_loader) -> tuple[float, float]:
        self.model.eval()
        total_l1 = 0.0
        total_fg = 0.0
        for gt_image, coords in val_loader:
            gt_image = gt_image.to(self.device, non_blocking=True)
            coords = coords.to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                pred = self.model.generator(coords)
            total_l1 += F.l1_loss(pred, gt_image).item()
            total_fg += self._foreground_l1(pred, gt_image).item()
        n = max(1, len(val_loader))
        return total_l1 / n, total_fg / n

    def train_model(self, trainloader, valloader=None, plot_path: str = "./out_images/loss_curves.png"):
        print(f"Training PhongGAN on {self.device} for {self.epochs} epochs...")
        history = {
            "g_total": [],
            "g_adv": [],
            "g_l1": [],
            "g_fg": [],
            "d_loss": [],
            "val_l1": [],
            "val_fg": [],
        }

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        best_score = float("inf")
        best_path = os.path.join(self.checkpoint_dir, "best_gan.pt")
        last_path = os.path.join(self.checkpoint_dir, "last_gan.pt")
        t_start = time.time()

        for epoch in range(self.epochs):
            t_ep = time.time()
            stats = self.epoch(trainloader, epoch)
            self.sched_g.step()
            self.sched_d.step()

            for k in ("g_total", "g_adv", "g_l1", "g_fg", "d_loss"):
                history[k].append(stats[k])

            val_msg = ""
            if valloader is not None:
                val_l1, val_fg = self._eval_l1(valloader)
                history["val_l1"].append(val_l1)
                history["val_fg"].append(val_fg)
                score = val_l1 + val_fg
                val_msg = f" | val_l1={val_l1:.5f} val_fg={val_fg:.5f}"
                if score < best_score:
                    best_score = score
                    torch.save(self.model.state_dict(), best_path)
            else:
                if stats["g_l1"] + stats["g_fg"] < best_score:
                    best_score = stats["g_l1"] + stats["g_fg"]
                    torch.save(self.model.state_dict(), best_path)

            if (epoch + 1) % 5 == 0 or epoch == 0 or (epoch + 1) == self.epochs:
                lr = self.opt_g.param_groups[0]["lr"]
                print(
                    f"Epoch {epoch + 1:3d}/{self.epochs} ({time.time() - t_ep:.1f}s) | "
                    f"D={stats['d_loss']:.4f} G_adv={stats['g_adv']:.4f} "
                    f"G_l1={stats['g_l1']:.5f} G_fg={stats['g_fg']:.5f}{val_msg} | lr={lr:.2e}",
                    flush=True,
                )

        torch.save(self.model.state_dict(), last_path)
        print(f"Finished training in {time.time() - t_start:.1f}s. Best checkpoint: {best_path}")

        if plot_path:
            os.makedirs(os.path.dirname(plot_path) or ".", exist_ok=True)
            self._save_loss_plot(history, plot_path)

        return history

    def epoch(self, trainloader, epoch_num: int) -> dict:
        self.model.train()
        totals = {"g_total": 0.0, "g_adv": 0.0, "g_l1": 0.0, "g_fg": 0.0, "d_loss": 0.0}

        for gt_image, coords in trainloader:
            gt_image = gt_image.to(self.device, non_blocking=True)
            coords = coords.to(self.device, non_blocking=True)

            # 1. Discriminator update (Hinge loss)
            self.opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                with torch.no_grad():
                    fake_detached = self.model.generator(coords)
                d_real = self.model.discriminator(gt_image, coords)
                d_fake = self.model.discriminator(fake_detached, coords)
                loss_d = 0.5 * (F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean())

            self.scaler_d.scale(loss_d).backward()
            self.scaler_d.unscale_(self.opt_d)
            torch.nn.utils.clip_grad_norm_(self.model.discriminator.parameters(), max_norm=5.0)
            self.scaler_d.step(self.opt_d)
            self.scaler_d.update()

            # 2. Generator update (Adversarial + Global L1 + Foreground L1)
            self.opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                fake = self.model.generator(coords)
                d_fake_for_g = self.model.discriminator(fake, coords)
                loss_g_adv = -d_fake_for_g.mean()
                loss_g_l1 = F.l1_loss(fake, gt_image)
                loss_g_fg = self._foreground_l1(fake, gt_image)
                loss_g = (
                    self.lambda_adv * loss_g_adv
                    + self.lambda_l1 * loss_g_l1
                    + self.lambda_fg * loss_g_fg
                )

            self.scaler_g.scale(loss_g).backward()
            self.scaler_g.unscale_(self.opt_g)
            torch.nn.utils.clip_grad_norm_(self.model.generator.parameters(), max_norm=5.0)
            self.scaler_g.step(self.opt_g)
            self.scaler_g.update()

            totals["d_loss"] += loss_d.item()
            totals["g_adv"] += loss_g_adv.item()
            totals["g_l1"] += loss_g_l1.item()
            totals["g_fg"] += loss_g_fg.item()
            totals["g_total"] += loss_g.item()

        n = max(1, len(trainloader))
        return {k: v / n for k, v in totals.items()}

    @staticmethod
    def _save_loss_plot(history: dict, plot_path: str):
        epochs = list(range(1, len(history["g_l1"]) + 1))
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))

        axes[0].plot(epochs, history["d_loss"], label="D hinge loss")
        axes[0].plot(epochs, history["g_adv"], label="G adv loss")
        axes[0].set_title("Adversarial Losses")
        axes[0].set_xlabel("Epoch")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(epochs, history["g_l1"], label="Train global L1")
        if history["val_l1"]:
            axes[1].plot(epochs, history["val_l1"], label="Val global L1")
        axes[1].set_title("Global L1 Loss")
        axes[1].set_xlabel("Epoch")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        axes[2].plot(epochs, history["g_fg"], label="Train foreground L1")
        if history["val_fg"]:
            axes[2].plot(epochs, history["val_fg"], label="Val foreground L1")
        axes[2].set_title("Sphere Foreground L1 Loss")
        axes[2].set_xlabel("Epoch")
        axes[2].legend()
        axes[2].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(plot_path, dpi=150)
        plt.close(fig)

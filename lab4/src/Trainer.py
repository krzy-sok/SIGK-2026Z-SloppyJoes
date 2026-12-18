import gc
import os
import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from .MeshVisualizer import screenshot_mesh, draw_comparison


class Trainer:
    """Trainer for MeshAutoencoder (Stage 1 unquantized + Stage 2 QAT)."""

    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 5e-4,
        weight_decay: float = 1e-4,
        epochs: int = 200,
        patience: int = 25,
        lambda_sdf: float = 1.0,
        lambda_surf: float = 1.0,
        lambda_normal: float = 0.1,
        lambda_eik: float = 0.05,
        lambda_rate: float = 1e-4,
        surf_grad_samples: int = 512,
        checkpoint_dir: str = "./checkpoints",
        run_tag: str = "fp32",
        device: torch.device | None = None,
    ):
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.epochs = epochs
        self.patience = patience

        self.lambda_sdf = lambda_sdf
        self.lambda_surf = lambda_surf
        self.lambda_normal = lambda_normal
        self.lambda_eik = lambda_eik
        self.lambda_rate = lambda_rate
        self.surf_grad_samples = surf_grad_samples

        self.checkpoint_dir = checkpoint_dir
        self.run_tag = run_tag
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=10,
            min_lr=1e-5,
        )

    def _compute_losses(self, batch, compute_grad_terms: bool = True) -> dict[str, torch.Tensor]:
        out = self.model(batch.x, batch.edge_index, batch.batch, batch.query_pts)
        z = out["z"]
        z_q = out["z_q"]
        sdf_pred = out["sdf_pred"]

        # 1. Global + near-surface SDF L1 loss
        loss_sdf = F.l1_loss(sdf_pred, batch.query_sdf)

        # 2. Surface zero-level, normal alignment, and Eikonal regularization
        surf_pts = batch.surface_pts
        surf_normals = batch.surface_normals
        n_surf = surf_pts.shape[1]

        if compute_grad_terms and (self.lambda_normal > 0 or self.lambda_eik > 0):
            if n_surf > self.surf_grad_samples:
                idx = torch.randperm(n_surf, device=self.device)[: self.surf_grad_samples]
                pts_sub = surf_pts[:, idx, :]
                normals_sub = surf_normals[:, idx, :]
            else:
                pts_sub = surf_pts
                normals_sub = surf_normals

            sdf_surf, grad_surf = self.model.decoder.predict_sdf_and_grad(z_q, pts_sub)
            loss_surf = sdf_surf.abs().mean()

            # Unoriented normal alignment: robust to flipped triangle orientation in non-watertight ModelNet10
            valid = normals_sub.norm(dim=-1) > 1e-6
            if valid.any():
                cos_sim = F.cosine_similarity(grad_surf[valid], normals_sub[valid], dim=-1, eps=1e-6)
                loss_normal = (1.0 - cos_sim.abs()).mean()
            else:
                loss_normal = torch.zeros((), device=self.device)

            grad_norm = torch.sqrt((grad_surf ** 2).sum(dim=-1) + 1e-8)
            loss_eik = ((grad_norm - 1.0) ** 2).mean()
            
            # geometry_model = self.model.decompress_to_mesh(
            #                 self.model.compress(batch.x, batch.edge_index, batch.batch),
            #                 grid_res=64
            # )
            # screenshot_mesh(geometry_model)
        else:
            sdf_surf = self.model.decoder(z_q, surf_pts)
            loss_surf = sdf_surf.abs().mean()
            loss_normal = torch.zeros((), device=self.device)
            loss_eik = torch.zeros((), device=self.device)

        # 3. Mild latent rate/magnitude regularization
        loss_rate = (z ** 2).mean()

        total = (
            self.lambda_sdf * loss_sdf
            + self.lambda_surf * loss_surf
            + self.lambda_normal * loss_normal
            + self.lambda_eik * loss_eik
            + self.lambda_rate * loss_rate
        )
        return {
            "total": total,
            "sdf": loss_sdf,
            "surf": loss_surf,
            "normal": loss_normal,
            "eik": loss_eik,
            "rate": loss_rate,
        }

    def _run_epoch(self, loader) -> dict[str, float]:
        self.model.train()
        totals = {"total": 0.0, "sdf": 0.0, "surf": 0.0, "normal": 0.0, "eik": 0.0}

        for batch in loader:
            batch = batch.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            losses = self._compute_losses(batch, compute_grad_terms=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
            self.optimizer.step()

            for k in totals:
                totals[k] += float(losses[k].item())

        n = max(1, len(loader))

        return {k: v / n for k, v in totals.items()}

    @torch.no_grad()
    def _validate(self, val_loader) -> dict[str, float]:
        self.model.eval()
        totals = {"val_sdf": 0.0, "val_surf": 0.0, "val_recon": 0.0}

        for batch in val_loader:
            batch = batch.to(self.device)
            out = self.model(batch.x, batch.edge_index, batch.batch, batch.query_pts)
            sdf_loss = F.l1_loss(out["sdf_pred"], batch.query_sdf).item()
            surf_pred = self.model.decoder(out["z_q"], batch.surface_pts)
            surf_loss = surf_pred.abs().mean().item()

            totals["val_sdf"] += sdf_loss
            totals["val_surf"] += surf_loss
            totals["val_recon"] += sdf_loss + surf_loss

        n = max(1, len(val_loader))
        return {k: v / n for k, v in totals.items()}

    def train_model(
        self,
        train_loader,
        val_loader=None,
        plot_path: str | None = None,
    ) -> dict[str, list[float]]:
        dev_name = torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "CPU"
        bits = self.model.quantizer.bits
        print(
            f"Training MeshAutoencoder [{self.run_tag}] on {self.device} ({dev_name}) | "
            f"epochs={self.epochs}, quant_bits={bits}",
            flush=True,
        )

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        history: dict[str, list[float]] = {
            "total": [],
            "sdf": [],
            "surf": [],
            "normal": [],
            "eik": [],
            "val_sdf": [],
            "val_surf": [],
            "val_recon": [],
        }

        best_metric = float("inf")
        epochs_no_improve = 0
        best_path = os.path.join(self.checkpoint_dir, f"best_{self.run_tag}.pt")
        last_path = os.path.join(self.checkpoint_dir, f"last_{self.run_tag}.pt")
        t_start = time.time()

        for epoch in range(self.epochs):
            t_ep = time.time()
            tr = self._run_epoch(train_loader)
            for k in ("total", "sdf", "surf", "normal", "eik"):
                history[k].append(tr[k])

            if val_loader is not None:
                va = self._validate(val_loader)
                for k in ("val_sdf", "val_surf", "val_recon"):
                    history[k].append(va[k])
                monitor = va["val_recon"]
                val_msg = f" | val_sdf={va['val_sdf']:.4f} val_surf={va['val_surf']:.4f}"
            else:
                monitor = tr["sdf"] + tr["surf"]
                val_msg = ""

            self.scheduler.step(monitor)

            if monitor < best_metric - 1e-6:
                best_metric = monitor
                epochs_no_improve = 0
                torch.save(
                    {
                        "state_dict": self.model.state_dict(),
                        "epoch": epoch + 1,
                        "best_metric": best_metric,
                        "quant_bits": self.model.quantizer.bits,
                        "latent_dim": self.model.encoder.latent_dim,
                        "encoder_channels": self.model.encoder.hidden_channels,
                        "decoder_hidden_dim": self.model.decoder.hidden_dim,
                        "decoder_layers": self.model.decoder.num_layers,
                        "pos_enc_freqs": self.model.decoder.pos_enc_freqs,
                    },
                    best_path,
                )
            else:
                epochs_no_improve += 1

            if (epoch + 1) % 5 == 0 or epoch == 0 or (epoch + 1) == self.epochs or epochs_no_improve >= self.patience:
                lr = self.optimizer.param_groups[0]["lr"]
                print(
                    f"Epoch {epoch + 1:3d}/{self.epochs} ({time.time() - t_ep:.1f}s) | "
                    f"sdf={tr['sdf']:.4f} surf={tr['surf']:.4f} norm={tr['normal']:.4f} eik={tr['eik']:.4f}"
                    f"{val_msg} | lr={lr:.2e} | no_imp={epochs_no_improve}/{self.patience}",
                    flush=True,
                )

            if epochs_no_improve >= self.patience:
                print(f"Early stopping triggered at epoch {epoch + 1}.", flush=True)
                break

        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "epoch": len(history["total"]),
                "best_metric": best_metric,
                "quant_bits": self.model.quantizer.bits,
                "latent_dim": self.model.encoder.latent_dim,
                "encoder_channels": self.model.encoder.hidden_channels,
                "decoder_hidden_dim": self.model.decoder.hidden_dim,
                "decoder_layers": self.model.decoder.num_layers,
                "pos_enc_freqs": self.model.decoder.pos_enc_freqs,
            },
            last_path,
        )
        print(
            f"Finished [{self.run_tag}] in {time.time() - t_start:.1f}s. "
            f"Best val_recon={best_metric:.4f} -> {best_path}",
            flush=True,
        )

        if plot_path is None:
            plot_path = f"./out_images/loss_curves_{self.run_tag}.png"
        if plot_path:
            os.makedirs(os.path.dirname(os.path.abspath(plot_path)), exist_ok=True)
            self._save_loss_plot(history, plot_path)

        return history

    @staticmethod
    def _save_loss_plot(history: dict[str, list[float]], plot_path: str):
        epochs = list(range(1, len(history["sdf"]) + 1))
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))

        axes[0].plot(epochs, history["sdf"], label="Train SDF L1")
        if history["val_sdf"]:
            axes[0].plot(epochs, history["val_sdf"], label="Val SDF L1")
        axes[0].set_title("SDF Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(epochs, history["surf"], label="Train Surface |SDF|")
        if history["val_surf"]:
            axes[1].plot(epochs, history["val_surf"], label="Val Surface |SDF|")
        axes[1].set_title("Surface Zero-Level Loss")
        axes[1].set_xlabel("Epoch")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        axes[2].plot(epochs, history["normal"], label="Normal loss")
        axes[2].plot(epochs, history["eik"], label="Eikonal loss")
        axes[2].set_title("Geometric Regularizers")
        axes[2].set_xlabel("Epoch")
        axes[2].legend()
        axes[2].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(plot_path, dpi=150)
        plt.close(fig)

import json
import math
import os

import cv2
import flip_evaluator
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy.spatial.distance import directed_hausdorff
from tabulate import tabulate
from torchmetrics.functional.image import structural_similarity_index_measure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity


def compute_canny_hausdorff(
    gt_rgb: np.ndarray,
    pred_rgb: np.ndarray,
    low_threshold: int = 50,
    high_threshold: int = 150,
) -> tuple[float, np.ndarray, np.ndarray, bool]:
    """Compute symmetric Hausdorff distance on Canny edge maps (OpenCV).

    gt_rgb, pred_rgb: float arrays HxWx3 in [0, 1].
    Returns: (hausdorff_distance, edges_gt, edges_pred, had_empty_edge_fallback)
    """
    gt_u8 = np.clip(np.round(gt_rgb * 255.0), 0, 255).astype(np.uint8)
    pred_u8 = np.clip(np.round(pred_rgb * 255.0), 0, 255).astype(np.uint8)

    gt_gray = cv2.cvtColor(gt_u8, cv2.COLOR_RGB2GRAY)
    pred_gray = cv2.cvtColor(pred_u8, cv2.COLOR_RGB2GRAY)

    edges_gt = cv2.Canny(gt_gray, low_threshold, high_threshold)
    edges_pred = cv2.Canny(pred_gray, low_threshold, high_threshold)

    pts_gt = np.argwhere(edges_gt > 0)
    pts_pred = np.argwhere(edges_pred > 0)

    if len(pts_gt) == 0 and len(pts_pred) == 0:
        return 0.0, edges_gt, edges_pred, True
    if len(pts_gt) == 0 or len(pts_pred) == 0:
        diag = math.hypot(gt_rgb.shape[0], gt_rgb.shape[1])
        return diag, edges_gt, edges_pred, True

    d_ab = directed_hausdorff(pts_gt, pts_pred)[0]
    d_ba = directed_hausdorff(pts_pred, pts_gt)[0]
    return float(max(d_ab, d_ba)), edges_gt, edges_pred, False


class Validator:
    def __init__(self, model: nn.Module, lpips_net: str = "alex"):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.model.eval()
        self.lpips = LearnedPerceptualImagePatchSimilarity(
            net_type=lpips_net,
            normalize=True,
        ).to(self.device)

    @torch.no_grad()
    def getMetrics(
        self,
        validationLoader,
        images_out: bool = True,
        out_dir: str = "./out_images",
        method_name: str = "neural_renderer",
    ) -> dict:
        self.model.eval()
        os.makedirs(out_dir, exist_ok=True)

        flip_scores = []
        lpips_scores = []
        ssim_scores = []
        hausdorff_scores = []
        empty_edge_cases = 0

        samples_cache = []  # store tuples for visual comparisons

        for gt_batch, coords_batch in validationLoader:
            gt_batch = gt_batch.to(self.device)
            coords_batch = coords_batch.to(self.device)
            pred_batch = self.model(coords_batch).clamp(0.0, 1.0)

            for i in range(gt_batch.shape[0]):
                gt_t = gt_batch[i : i + 1]
                pred_t = pred_batch[i : i + 1]

                ssim_val = structural_similarity_index_measure(pred_t, gt_t, data_range=1.0).item()
                lpips_val = self.lpips(pred_t, gt_t).item()

                gt_np = gt_t[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)
                pred_np = pred_t[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)

                flip_map, flip_mean, _ = flip_evaluator.evaluate(
                    gt_np,
                    pred_np,
                    "LDR",
                    inputsRGB=True,
                    applyMagma=True,
                    computeMeanError=True,
                )
                hd_val, edges_gt, edges_pred, is_empty = compute_canny_hausdorff(gt_np, pred_np)
                if is_empty:
                    empty_edge_cases += 1

                flip_scores.append(float(flip_mean))
                lpips_scores.append(float(lpips_val))
                ssim_scores.append(float(ssim_val))
                hausdorff_scores.append(float(hd_val))

                samples_cache.append(
                    {
                        "gt": gt_np,
                        "pred": pred_np,
                        "flip_map": np.clip(flip_map, 0.0, 1.0),
                        "edges_gt": edges_gt,
                        "edges_pred": edges_pred,
                        "flip": float(flip_mean),
                        "lpips": float(lpips_val),
                        "ssim": float(ssim_val),
                        "hausdorff": float(hd_val),
                    }
                )

        summary = {
            "method": method_name,
            "num_samples": len(flip_scores),
            "flip_mean": float(np.mean(flip_scores)),
            "flip_std": float(np.std(flip_scores)),
            "lpips_mean": float(np.mean(lpips_scores)),
            "lpips_std": float(np.std(lpips_scores)),
            "ssim_mean": float(np.mean(ssim_scores)),
            "ssim_std": float(np.std(ssim_scores)),
            "hausdorff_mean": float(np.mean(hausdorff_scores)),
            "hausdorff_std": float(np.std(hausdorff_scores)),
            "hausdorff_median": float(np.median(hausdorff_scores)),
            "empty_edge_cases": int(empty_edge_cases),
        }

        table = [
            [
                method_name,
                f"{summary['flip_mean']:.4f}",
                f"{summary['lpips_mean']:.4f}",
                f"{summary['ssim_mean']:.4f}",
                f"{summary['hausdorff_mean']:.4f}",
            ]
        ]
        print("\nWyniki na zbiorze testowym:")
        print(tabulate(table, headers=["Metoda", "FLIP", "LPIPS", "SSIM", "Hausdorff"], tablefmt="github"))
        print(
            f"(N={summary['num_samples']}, Hausdorff median={summary['hausdorff_median']:.2f}, "
            f"empty Canny edge cases={empty_edge_cases})"
        )

        with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        if images_out and samples_cache:
            self._save_comparison_grid(
                samples_cache[:8],
                os.path.join(out_dir, "comparison_grid.png"),
                title="Test samples: OpenGL Reference vs Neural Renderer (cGAN)",
            )
            sorted_by_flip = sorted(samples_cache, key=lambda s: s["flip"])
            n = len(sorted_by_flip)
            picks = [
                sorted_by_flip[0],
                sorted_by_flip[1],
                sorted_by_flip[n // 2],
                sorted_by_flip[max(0, n - 2)],
                sorted_by_flip[-1],
            ]
            self._save_comparison_grid(
                picks,
                os.path.join(out_dir, "best_median_worst.png"),
                title="Best (top), Median (middle), Worst (bottom) by FLIP",
            )

        return summary

    @staticmethod
    def _edge_overlay(edges_gt: np.ndarray, edges_pred: np.ndarray) -> np.ndarray:
        overlay = np.zeros((*edges_gt.shape, 3), dtype=np.float32)
        gt_m = edges_gt > 0
        pr_m = edges_pred > 0
        overlay[gt_m, 1] = 1.0  # green = GT
        overlay[pr_m, 0] = 1.0  # magenta = Pred (R+B), overlap = white
        overlay[pr_m, 2] = 1.0
        return overlay

    def _save_comparison_grid(self, samples: list[dict], path: str, title: str):
        rows = len(samples)
        fig, axes = plt.subplots(rows, 4, figsize=(11, 2.6 * rows))
        if rows == 1:
            axes = np.expand_dims(axes, axis=0)

        col_titles = ["Reference (OpenGL)", "Generated (cGAN)", "FLIP Error Map", "Canny Edges (GT=G, Pred=M)"]
        for c, ct in enumerate(col_titles):
            axes[0, c].set_title(ct, fontsize=10)

        for r, s in enumerate(samples):
            axes[r, 0].imshow(s["gt"])
            axes[r, 1].imshow(s["pred"])
            axes[r, 2].imshow(s["flip_map"])
            axes[r, 2].set_xlabel(f"FLIP={s['flip']:.4f} | SSIM={s['ssim']:.4f}", fontsize=8)
            axes[r, 3].imshow(self._edge_overlay(s["edges_gt"], s["edges_pred"]))
            axes[r, 3].set_xlabel(f"HD={s['hausdorff']:.2f} | LPIPS={s['lpips']:.4f}", fontsize=8)
            for c in range(4):
                axes[r, c].set_xticks([])
                axes[r, c].set_yticks([])

        top_margin = max(0.90, 1.0 - 0.55 / max(2.6 * rows, 1.0))
        fig.suptitle(title, fontsize=12, y=0.992)
        plt.tight_layout(rect=[0.0, 0.0, 1.0, top_margin])
        plt.savefig(path, dpi=150)
        plt.close(fig)

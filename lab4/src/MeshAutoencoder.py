import math
import struct
import numpy as np
import torch
import torch.nn as nn
import trimesh
from torch_geometric.nn import SAGEConv, global_max_pool, global_mean_pool

from .MeshFeatureExtractor import sdf_grid_to_mesh


class MeshEncoder(nn.Module):
    """Face-based graph encoder (NPM-inspired) mapping variable-size meshes to a fixed latent vector.

    Architecture (default Variant B):
        11 -> 32 -> 64 (SAGEConv + BatchNorm1d + ReLU)
        -> concat(global_mean_pool, global_max_pool) [128]
        -> MLP (128 -> 128 -> latent_dim) + tanh bounding to (-1, 1)
    """

    def __init__(
        self,
        in_channels: int = 11,
        hidden_channels: tuple[int, ...] = (32, 64),
        latent_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        if len(hidden_channels) < 1:
            raise ValueError("hidden_channels must have at least one layer.")

        self.in_channels = in_channels
        self.hidden_channels = tuple(hidden_channels)
        self.latent_dim = latent_dim

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        prev_ch = in_channels
        for ch in self.hidden_channels:
            self.convs.append(SAGEConv(prev_ch, ch))
            self.bns.append(nn.BatchNorm1d(ch))
            prev_ch = ch

        pooled_dim = prev_ch * 2  # mean + max pooling
        self.head = nn.Sequential(
            nn.Linear(pooled_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, latent_dim),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        h = x
        for conv, bn in zip(self.convs, self.bns):
            h = conv(h, edge_index)
            h = bn(h)
            h = torch.relu(h)

        h_mean = global_mean_pool(h, batch)
        h_max = global_max_pool(h, batch)
        h_global = torch.cat([h_mean, h_max], dim=-1)

        z = self.head(h_global)
        return torch.tanh(z)


class LatentQuantizer(nn.Module):
    """Fixed-rate uniform scalar quantizer over [-1, 1].

    - bits=None: pass-through (Stage 1 training without quantization).
    - Training: simulates quantization via additive uniform noise U(-delta/2, delta/2).
    - Eval: exact rounding and clipping with shared fixed step size delta = 2 / (2^bits - 1).
    """

    def __init__(self, bits: int | None = 8):
        super().__init__()
        self.set_bits(bits)

    def set_bits(self, bits: int | None):
        if bits is not None and (bits < 1 or bits > 8):
            raise ValueError(f"bits must be None or in [1, 8], got {bits}.")
        self.bits = bits

    @property
    def step_size(self) -> float:
        if self.bits is None:
            return 0.0
        return 2.0 / ((1 << self.bits) - 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if self.bits is None:
            return z

        delta = self.step_size
        if self.training:
            noise = (torch.rand_like(z) - 0.5) * delta
            return torch.clamp(z + noise, -1.0, 1.0)

        levels = (1 << self.bits) - 1
        q = torch.clamp(torch.round((z + 1.0) / delta), 0, levels)
        return q * delta - 1.0

    def quantize_indices(self, z: torch.Tensor) -> np.ndarray:
        """Convert latent tensor [latent_dim] or [1, latent_dim] into integer indices [0 .. 2^bits - 1]."""
        if self.bits is None:
            raise ValueError("Cannot pack integer indices when bits=None.")
        z_flat = z.detach().float().cpu().reshape(-1).clamp(-1.0, 1.0)
        levels = (1 << self.bits) - 1
        delta = 2.0 / levels
        q = torch.clamp(torch.round((z_flat + 1.0) / delta), 0, levels)
        return q.to(torch.uint8).numpy()

    def dequantize_indices(self, indices: np.ndarray, device: torch.device | str = "cpu") -> torch.Tensor:
        if self.bits is None:
            raise ValueError("Cannot unpack integer indices when bits=None.")
        levels = (1 << self.bits) - 1
        delta = 2.0 / levels
        q = torch.from_numpy(indices.astype(np.float32)).to(device)
        return q * delta - 1.0

    def pack(self, z: torch.Tensor) -> bytes:
        """Pack a single latent vector into a compact fixed-rate bitstream.

        Format: 2-byte header (bits: uint8, latent_dim: uint8) + bit-packed payload.
        For unquantized mode (bits=None): 2-byte header (bits=0, latent_dim) + float32 payload.
        """
        z_flat = z.detach().float().cpu().reshape(-1)
        latent_dim = int(z_flat.numel())
        if self.bits is None:
            header = struct.pack("<BB", 0, latent_dim)
            return header + z_flat.numpy().astype("<f4").tobytes()

        indices = self.quantize_indices(z_flat)
        bit_chunks = []
        for val in indices:
            for b in range(self.bits - 1, -1, -1):
                bit_chunks.append((int(val) >> b) & 1)
        packed = np.packbits(np.array(bit_chunks, dtype=np.uint8)).tobytes()
        header = struct.pack("<BB", self.bits, latent_dim)
        return header + packed

    @staticmethod
    def unpack(raw: bytes, device: torch.device | str = "cpu") -> tuple[torch.Tensor, int | None]:
        """Unpack bitstream produced by pack() back to dequantized latent tensor [1, latent_dim]."""
        bits_raw, latent_dim = struct.unpack("<BB", raw[:2])
        payload = raw[2:]
        if bits_raw == 0:
            arr = np.frombuffer(payload, dtype="<f4", count=latent_dim).copy()
            return torch.from_numpy(arr).to(device).unsqueeze(0), None

        bits = int(bits_raw)
        total_bits = latent_dim * bits
        all_bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))[:total_bits]
        all_bits = all_bits.reshape(latent_dim, bits)
        weights = (1 << np.arange(bits - 1, -1, -1, dtype=np.int32))
        indices = (all_bits * weights).sum(axis=1)

        levels = (1 << bits) - 1
        delta = 2.0 / levels
        z_hat = torch.from_numpy((indices.astype(np.float32) * delta) - 1.0).to(device)
        return z_hat.unsqueeze(0), bits


class SDFDecoder(nn.Module):
    """Conditional implicit SDF MLP: f_theta(z, x) -> signed distance s.

    Uses smooth SiLU activations (suitable for Eikonal and normal gradient supervision)
    and a DeepSDF-style skip connection injecting [z, pos_enc(x)] at the middle layer.
    """

    def __init__(
        self,
        latent_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 4,
        pos_enc_freqs: int = 4,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.pos_enc_freqs = pos_enc_freqs

        self.coord_dim = 3 + (2 * 3 * pos_enc_freqs if pos_enc_freqs > 0 else 0)
        in_dim = latent_dim + self.coord_dim
        self.skip_layer = num_layers // 2

        layers = []
        for i in range(num_layers):
            layer_in = in_dim if i == 0 else (hidden_dim + in_dim if i == self.skip_layer else hidden_dim)
            layers.append(nn.Linear(layer_in, hidden_dim))
        self.layers = nn.ModuleList(layers)
        self.out_layer = nn.Linear(hidden_dim, 1)
        self.act = nn.SiLU()

        if pos_enc_freqs > 0:
            freqs = (2.0 ** torch.arange(pos_enc_freqs, dtype=torch.float32)) * math.pi
            self.register_buffer("freqs", freqs, persistent=False)

    def _encode_points(self, points: torch.Tensor) -> torch.Tensor:
        if self.pos_enc_freqs <= 0:
            return points
        # points: [B, N, 3] -> [B, N, 3, F]
        angles = points.unsqueeze(-1) * self.freqs.view(1, 1, 1, -1)
        sin_feat = torch.sin(angles).reshape(*points.shape[:-1], -1)
        cos_feat = torch.cos(angles).reshape(*points.shape[:-1], -1)
        return torch.cat([points, sin_feat, cos_feat], dim=-1)

    def forward(self, z: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """Predict SDF values.

        Args:
            z: [B, latent_dim]
            points: [B, N, 3]
        Returns:
            sdf: [B, N, 1]
        """
        coord_feat = self._encode_points(points)
        z_exp = z.unsqueeze(1).expand(-1, points.size(1), -1)
        inp = torch.cat([z_exp, coord_feat], dim=-1)

        h = inp
        for i, layer in enumerate(self.layers):
            if i == self.skip_layer:
                h = torch.cat([h, inp], dim=-1)
            h = self.act(layer(h))

        return self.out_layer(h)

    def predict_sdf_and_grad(self, z: torch.Tensor, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute SDF and spatial gradient d(sdf)/d(points) for normal and Eikonal losses."""
        pts = points.detach().requires_grad_(True)
        sdf = self.forward(z, pts)
        grad = torch.autograd.grad(
            outputs=sdf,
            inputs=pts,
            grad_outputs=torch.ones_like(sdf),
            create_graph=self.training,
            retain_graph=self.training,
            only_inputs=True,
        )[0]
        return sdf, grad


    @torch.no_grad()
    def reconstruct_mesh(
        self,
        z: torch.Tensor,
        grid_res: int = 64,
        bound: float = 1.15,
        level: float = 0.0,
    ) -> trimesh.Trimesh:
        """Reconstruct a triangle mesh from a latent vector via Marching Cubes."""
        if grid_res < 2:
            raise ValueError(f"grid_res must be at least 2, got {grid_res}.")
        if not math.isfinite(bound) or bound <= 0:
            raise ValueError(f"bound must be finite and positive, got {bound}.")
        if not math.isfinite(level):
            raise ValueError(f"level must be finite, got {level}.")

        if z.ndim == 1:
            z = z.unsqueeze(0)
        if z.ndim != 2 or z.shape[0] != 1:
            raise ValueError(f"Expected one latent vector with shape [1, latent_dim], got {tuple(z.shape)}.")

        parameter = next(self.parameters())
        device = parameter.device
        z = z.to(device=device, dtype=parameter.dtype)
        sdf_values = np.empty((grid_res ** 3,), dtype=np.float32)
        chunk_size = 32768
        plane_size = grid_res * grid_res

        for start in range(0, grid_res ** 3, chunk_size):
            end = min(start + chunk_size, grid_res ** 3)
            flat_indices = np.arange(start, end, dtype=np.int64)
            x_idx = flat_indices // plane_size
            y_idx = (flat_indices // grid_res) % grid_res
            z_idx = flat_indices % grid_res
            points = np.column_stack((x_idx, y_idx, z_idx)).astype(np.float32)
            points = (points / (grid_res - 1) * (2.0 * bound) - bound).astype(np.float32)
            points_tensor = torch.from_numpy(points).to(device=device, dtype=parameter.dtype).unsqueeze(0)
            sdf_chunk = self(z, points_tensor).reshape(-1).float().cpu().numpy()
            sdf_values[start:end] = sdf_chunk

        sdf_grid = sdf_values.reshape(grid_res, grid_res, grid_res)
        if not np.isfinite(sdf_grid).all():
            raise ValueError("Decoder produced non-finite SDF values; cannot extract a mesh.")
        sdf_min = float(sdf_grid.min())
        sdf_max = float(sdf_grid.max())
        if not sdf_min <= level <= sdf_max:
            raise ValueError(
                f"Marching-cubes level {level} is outside sampled SDF range [{sdf_min}, {sdf_max}]."
            )

        return sdf_grid_to_mesh(sdf_grid, bound=bound, level=level)


class MeshAutoencoder(nn.Module):
    """NPM-inspired compact fixed-rate 3D mesh autoencoder (Face-Graph Encoder + Quantizer + SDF Decoder)."""

    def __init__(
        self,
        in_channels: int = 11,
        encoder_channels: tuple[int, ...] = (32, 64),
        latent_dim: int = 64,
        quant_bits: int | None = None,
        decoder_hidden_dim: int = 128,
        decoder_layers: int = 4,
        pos_enc_freqs: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = MeshEncoder(
            in_channels=in_channels,
            hidden_channels=encoder_channels,
            latent_dim=latent_dim,
            dropout=dropout,
        )
        self.quantizer = LatentQuantizer(bits=quant_bits)
        self.decoder = SDFDecoder(
            latent_dim=latent_dim,
            hidden_dim=decoder_hidden_dim,
            num_layers=decoder_layers,
            pos_enc_freqs=pos_enc_freqs,
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        query_pts: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        z = self.encoder(x, edge_index, batch)
        z_q = self.quantizer(z)
        sdf_pred = self.decoder(z_q, query_pts)
        return {"sdf_pred": sdf_pred, "z": z, "z_q": z_q}

    @torch.no_grad()
    def compress(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> bytes:
        """Encode a single mesh into a fixed-rate compressed byte stream."""
        # was_training = self.training
        self.eval()
        device = next(self.encoder.parameters()).device
        x = x.to(device)
        edge_index = edge_index.to(device)
        batch = batch.to(device)
        z = self.encoder(x, edge_index, batch)
        raw = self.quantizer.pack(z[0])
        # if was_training:
        #     self.train()
        return raw

    @torch.no_grad()
    def decompress_to_mesh(
        self,
        raw: bytes,
        grid_res: int = 64,
        bound: float = 1.15,
        level: float = 0.0,
    ) -> trimesh.Trimesh:
        """Decode a compressed byte stream back into a 3D triangle mesh."""
        # was_training = self.training
        self.eval()
        device = next(self.decoder.parameters()).device
        z_hat, _ = LatentQuantizer.unpack(raw, device=device)
        mesh = self.decoder.reconstruct_mesh(z_hat, grid_res=grid_res, bound=bound, level=level)
        # if was_training:
        #     self.train()
        return mesh
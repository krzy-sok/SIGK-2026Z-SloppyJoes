import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

FOV_DEG = 45.0
FOCAL_LENGTH = 1.0 / math.tan(math.radians(FOV_DEG) / 2.0)


def encode_scene_features(raw_params: torch.Tensor):
    """Transform raw 10-D scene params into physics-informed conditioning features.

    raw_params: (B, 10) = [bx, by, bz, lx, ly, lz, r, g, b, shininess]
    Camera is fixed at (0, 0, 0) looking along (0, 0, -1), FOV=45 deg, aspect=1.
    """
    ball_pos = raw_params[:, 0:3]
    light_pos = raw_params[:, 3:6]
    diffuse_rgb = raw_params[:, 6:9] / 255.0
    shininess = raw_params[:, 9:10]

    bx = ball_pos[:, 0:1]
    by = ball_pos[:, 1:2]
    neg_z = (-ball_pos[:, 2:3]).clamp(min=1e-3)

    # Perspective screen-space center & apparent unit-sphere radius in NDC
    u_ndc = (bx / neg_z) * FOCAL_LENGTH
    v_img = -(by / neg_z) * FOCAL_LENGTH  # image y increases top -> bottom
    r_ndc = FOCAL_LENGTH / neg_z

    ball_dist = torch.linalg.norm(ball_pos, dim=1, keepdim=True).clamp(min=1e-6)
    ball_dist_norm = ball_dist / 50.0
    view_dir = -ball_pos / ball_dist

    light_vec = light_pos - ball_pos
    light_dist = torch.linalg.norm(light_vec, dim=1, keepdim=True).clamp(min=1e-6)
    light_dir = light_vec / light_dist
    light_inv_dist = 1.0 / light_dist

    shininess_norm = (shininess - 3.0) / 17.0
    log_shininess = torch.log(shininess.clamp(min=1.0)) / math.log(20.0)

    cond_vec = torch.cat(
        [
            u_ndc,
            v_img,
            r_ndc,
            ball_dist_norm,
            light_dir,
            light_inv_dist,
            view_dir,
            diffuse_rgb,
            shininess_norm,
            log_shininess,
        ],
        dim=1,
    )  # (B, 16)

    proj_info = (
        u_ndc.view(-1, 1, 1, 1),
        v_img.view(-1, 1, 1, 1),
        r_ndc.view(-1, 1, 1, 1),
    )
    return cond_vec, proj_info


class SpatialCoordEncoder(nn.Module):
    """Builds 7-channel 2D spatial coordinate maps aligned to OpenGL pixel centers."""

    def __init__(self, img_size: int = 128):
        super().__init__()
        self.img_size = img_size
        coords = torch.linspace(-1.0 + 1.0 / img_size, 1.0 - 1.0 / img_size, img_size)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("xx", xx.view(1, 1, img_size, img_size), persistent=False)
        self.register_buffer("yy", yy.view(1, 1, img_size, img_size), persistent=False)

    def forward(self, proj_info):
        u_ndc, v_img, r_ndc = proj_info
        b = u_ndc.shape[0]
        xx = self.xx.expand(b, -1, -1, -1)
        yy = self.yy.expand(b, -1, -1, -1)

        dx = xx - u_ndc
        dy = yy - v_img
        dx_rel = (dx / r_ndc).clamp(-4.0, 4.0)
        dy_rel = (dy / r_ndc).clamp(-4.0, 4.0)
        rad_rel = torch.sqrt(dx_rel * dx_rel + dy_rel * dy_rel + 1e-6).clamp(0.0, 4.0)
        return torch.cat([xx, yy, dx, dy, dx_rel, dy_rel, rad_rel], dim=1)  # (B, 7, H, W)


class FiLMResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch)
        self.film1 = nn.Linear(cond_dim, out_ch * 2)

        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch)
        self.film2 = nn.Linear(cond_dim, out_ch * 2)

        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def _apply_film(self, h: torch.Tensor, film_layer: nn.Linear, cond: torch.Tensor) -> torch.Tensor:
        gamma_beta = film_layer(cond).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gamma_beta.chunk(2, dim=1)
        return h * (1.0 + gamma) + beta

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm1(self.conv1(x))
        h = F.silu(self._apply_film(h, self.film1, cond))
        h = self.norm2(self.conv2(h))
        h = F.silu(self._apply_film(h, self.film2, cond))
        return h + self.skip(x)


class PhongGenerator(nn.Module):
    """Coordinate- and FiLM-conditioned U-Net Generator for 128x128 Phong rendering."""

    def __init__(self, img_size: int = 128, cond_dim: int = 128, noise_dim: int = 16, base_ch: int = 32):
        super().__init__()
        self.img_size = img_size
        self.noise_dim = noise_dim
        self.spatial_encoder = SpatialCoordEncoder(img_size)

        self.cond_mlp = nn.Sequential(
            nn.Linear(16 + noise_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )

        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 6

        self.stem = nn.Conv2d(7, c1, kernel_size=3, padding=1)
        self.enc1 = FiLMResBlock(c1, c1, cond_dim)  # 128x128

        self.down1 = nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1)
        self.enc2 = FiLMResBlock(c2, c2, cond_dim)  # 64x64

        self.down2 = nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1)
        self.enc3 = FiLMResBlock(c3, c3, cond_dim)  # 32x32

        self.down3 = nn.Conv2d(c3, c4, kernel_size=4, stride=2, padding=1)
        self.bottleneck = FiLMResBlock(c4, c4, cond_dim)  # 16x16

        self.dec3 = FiLMResBlock(c4 + c3, c3, cond_dim)  # 32x32
        self.dec2 = FiLMResBlock(c3 + c2, c2, cond_dim)  # 64x64
        self.dec1 = FiLMResBlock(c2 + c1, c1, cond_dim)  # 128x128

        self.head = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(c1, 3, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, raw_params: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        cond_vec, proj_info = encode_scene_features(raw_params)
        if z is None:
            if self.training:
                z = torch.randn(raw_params.shape[0], self.noise_dim, device=raw_params.device, dtype=raw_params.dtype) * 0.1
            else:
                z = torch.zeros(raw_params.shape[0], self.noise_dim, device=raw_params.device, dtype=raw_params.dtype)

        cond = self.cond_mlp(torch.cat([cond_vec, z], dim=1))
        spatial = self.spatial_encoder(proj_info)

        s1 = self.enc1(self.stem(spatial), cond)
        s2 = self.enc2(self.down1(s1), cond)
        s3 = self.enc3(self.down2(s2), cond)
        b = self.bottleneck(self.down3(s3), cond)

        u3 = F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False)
        u3 = self.dec3(torch.cat([u3, s3], dim=1), cond)

        u2 = F.interpolate(u3, scale_factor=2, mode="bilinear", align_corners=False)
        u2 = self.dec2(torch.cat([u2, s2], dim=1), cond)

        u1 = F.interpolate(u2, scale_factor=2, mode="bilinear", align_corners=False)
        u1 = self.dec1(torch.cat([u1, s1], dim=1), cond)

        return self.head(u1)


class PatchGANDiscriminator(nn.Module):
    """Spectral-normalized conditional PatchGAN discriminator (outputs 8x8 patch logits)."""

    def __init__(self, img_size: int = 128, cond_map_ch: int = 6):
        super().__init__()
        self.spatial_encoder = SpatialCoordEncoder(img_size)
        self.cond_proj = nn.Sequential(
            spectral_norm(nn.Linear(16, 32)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Linear(32, cond_map_ch)),
        )

        in_ch = 3 + 7 + cond_map_ch
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(in_ch, 64, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(256, 256, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(256, 1, kernel_size=3, stride=1, padding=1)),
        )

    def forward(self, img: torch.Tensor, raw_params: torch.Tensor) -> torch.Tensor:
        cond_vec, proj_info = encode_scene_features(raw_params)
        spatial = self.spatial_encoder(proj_info)
        cond_map = self.cond_proj(cond_vec).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, img.shape[2], img.shape[3])
        x = torch.cat([img * 2.0 - 1.0, spatial, cond_map], dim=1)
        return self.net(x)


class PhongGAN(nn.Module):
    """Wrapper combining Conditional Generator and PatchGAN Discriminator."""

    def __init__(self, img_size: int = 128, cond_dim: int = 128, noise_dim: int = 16, base_ch: int = 32):
        super().__init__()
        self.generator = PhongGenerator(img_size=img_size, cond_dim=cond_dim, noise_dim=noise_dim, base_ch=base_ch)
        self.discriminator = PatchGANDiscriminator(img_size=img_size)

    def forward(self, raw_params: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        return self.generator(raw_params, z=z)

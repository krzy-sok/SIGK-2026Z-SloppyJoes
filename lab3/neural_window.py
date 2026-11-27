import math
import os
from random import randint, random

import moderngl
import moderngl_window
import numpy as np
import torch
from PIL import Image
from pyrr import Matrix44

from base_window import BaseWindow
from phong_window import SPHERE_RADIUS, areObjectsOnSameLineTo00, is_overlapping
from src.PhongGAN import PhongGAN
from utils.shader_utils import get_shaders


class NeuralPhongWindow(BaseWindow):
    """Side-by-side OpenGL Phong reference (left) and Neural GAN renderer (right)."""

    window_size = (512, 256)
    aspect_ratio = 2.0
    title = "SIGK 3 - OpenGL Phong (Left) vs Neural cGAN (Right)"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = PhongGAN().to(self.device)
        ckpt_path = self.argv.checkpoint
        if ckpt_path and os.path.isfile(ckpt_path):
            state = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state)
            print(f"Loaded neural renderer checkpoint: {ckpt_path} on {self.device}")
        else:
            print(f"WARNING: Checkpoint not found ({ckpt_path}); running with untrained weights.")
        self.model.eval()

        # Offscreen 128x128 FBO for OpenGL reference render
        self.render_res = 128
        self.ref_tex = self.ctx.texture((self.render_res, self.render_res), 4)
        self.ref_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.ref_depth = self.ctx.depth_renderbuffer((self.render_res, self.render_res))
        self.ref_fbo = self.ctx.framebuffer(color_attachments=[self.ref_tex], depth_attachment=self.ref_depth)

        # 128x128 texture for PyTorch neural renderer output
        self.neural_tex = self.ctx.texture((self.render_res, self.render_res), 3)
        self.neural_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)

        # Display shader for side-by-side quad
        display_shaders = get_shaders("./resources/shaders/display")
        self.display_prog = self.ctx.program(
            vertex_shader=display_shaders["display"].vertex_shader,
            fragment_shader=display_shaders["display"].fragment_shader,
        )
        self.display_prog["tex_ref"].value = 0
        self.display_prog["tex_neural"].value = 1
        self.quad_vao = moderngl_window.geometry.quad_fs()

        self.camera_position = [0.0, 0.0, 0.0]
        self.animate_light = False
        self.save_preview = self.argv.save_preview
        self.preview_saved = False
        self._randomize_scene()

    @classmethod
    def add_arguments(cls, parser):
        super().add_arguments(parser)
        parser.add_argument(
            "--checkpoint",
            type=str,
            default="./checkpoints/best_gan.pt",
            help="Path to trained PhongGAN checkpoint",
        )
        parser.add_argument(
            "--save_preview",
            type=str,
            default="",
            help="Optional path to save one side-by-side frame and exit",
        )

    def init_shaders_variables(self):
        self.model_view_projection = self.program["model_view_projection"]
        self.model_matrix = self.program["model_matrix"]
        self.material_diffuse = self.program["material_diffuse"]
        self.material_shininess = self.program["material_shininess"]
        self.light_position = self.program["light_position"]
        self.camera_position_u = self.program["camera_position"]

    def _randomize_scene(self):
        while True:
            model_z = random() * (-25.0) - 6.0  # keep sphere comfortably visible in interactive demo
            model_xy_bound = (abs(model_z - self.camera_position[2]) - 2) // 2 * 0.9
            model_x = random() * (2 * model_xy_bound) - model_xy_bound
            model_y = random() * (2 * model_xy_bound) - model_xy_bound
            pos = [model_x, model_y, model_z]
            if not is_overlapping(pos, self.camera_position, min_distance=SPHERE_RADIUS + 0.5):
                self.model_translation = pos
                break

        self.diffuse_rgb = [randint(20, 255), randint(20, 255), randint(20, 255)]
        self.shininess = random() * 17.0 + 3.0

        light = [random() * 40 - 20, random() * 40 - 20, random() * 40 - 20]
        while is_overlapping(light, self.model_translation, min_distance=SPHERE_RADIUS + 0.2) or (
            light[2] < self.model_translation[2] and areObjectsOnSameLineTo00(light, self.model_translation)
        ):
            light = [random() * 40 - 20, random() * 40 - 20, random() * 40 - 20]
        self.light_loc = light

    def on_key_event(self, key, action, modifiers):
        if action != self.wnd.keys.ACTION_PRESS:
            return
        keys = self.wnd.keys
        if key == keys.SPACE:
            self._randomize_scene()
        elif key == keys.R:
            self.animate_light = not self.animate_light
        elif key == keys.C:
            self.diffuse_rgb = [randint(0, 255), randint(0, 255), randint(0, 255)]
            self.shininess = random() * 17.0 + 3.0
        elif key == keys.A:
            self.light_loc[0] = max(-20.0, self.light_loc[0] - 2.0)
        elif key == keys.D:
            self.light_loc[0] = min(20.0, self.light_loc[0] + 2.0)
        elif key == keys.W:
            self.light_loc[1] = min(20.0, self.light_loc[1] + 2.0)
        elif key == keys.S:
            self.light_loc[1] = max(-20.0, self.light_loc[1] - 2.0)
        elif key == keys.LEFT:
            self.model_translation[0] -= 0.5
        elif key == keys.RIGHT:
            self.model_translation[0] += 0.5
        elif key == keys.UP:
            self.model_translation[1] += 0.5
        elif key == keys.DOWN:
            self.model_translation[1] -= 0.5
        elif key == keys.P:
            self._save_current_frame("./out_images/renderer_preview.png")

    def _save_current_frame(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        img = Image.frombuffer("RGBA", self.wnd.size, self.wnd.fbo.read(components=4)).transpose(
            Image.Transpose.FLIP_TOP_BOTTOM
        )
        img.convert("RGB").save(path)
        print(f"Saved side-by-side preview to {path}")

    def on_render(self, time: float, frame_time: float):
        if self.animate_light:
            self.light_loc[0] = 15.0 * math.cos(time)
            self.light_loc[1] = 10.0 * math.sin(time * 0.7)
            self.light_loc[2] = 5.0 * math.sin(time)

        # 1. Render OpenGL Phong reference to 128x128 offscreen FBO
        self.ref_fbo.use()
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)

        model_matrix = Matrix44.from_translation(self.model_translation)
        proj = Matrix44.perspective_projection(45.0, 1.0, 0.1, 1000.0)
        lookat = Matrix44.look_at(self.camera_position, (0.0, 0.0, -1.0), (0.0, 1.0, 0.0))
        mvp = proj * lookat * model_matrix

        self.model_view_projection.write(mvp.astype("f4").tobytes())
        self.model_matrix.write(model_matrix.astype("f4").tobytes())
        self.material_diffuse.write((np.array(self.diffuse_rgb, dtype="f4") / 255.0).tobytes())
        self.material_shininess.write(np.array([self.shininess], dtype="f4").tobytes())
        self.light_position.write(np.array(self.light_loc, dtype="f4").tobytes())
        self.camera_position_u.write(np.array(self.camera_position, dtype="f4").tobytes())
        self.vao.render()

        # 2. Run PyTorch Neural Renderer on exact same scene parameters
        params = torch.tensor(
            [[*self.model_translation, *self.light_loc, *self.diffuse_rgb, self.shininess]],
            dtype=torch.float32,
            device=self.device,
        )
        with torch.no_grad():
            pred = self.model(params).clamp(0.0, 1.0)[0]
        pred_rgb = (pred.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        pred_rgb_gl = np.ascontiguousarray(np.flipud(pred_rgb))
        self.neural_tex.write(pred_rgb_gl.tobytes())

        # 3. Draw side-by-side comparison to window FBO
        self.wnd.fbo.use()
        self.ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)
        self.ref_tex.use(location=0)
        self.neural_tex.use(location=1)
        self.quad_vao.render(self.display_prog)

        if self.save_preview and not self.preview_saved:
            self._save_current_frame(self.save_preview)
            self.preview_saved = True
            self.wnd.close()


def run_neural_renderer(
    checkpoint: str = "./checkpoints/best_gan.pt",
    headless: bool = False,
    save_preview: str = "",
):
    args = [
        "--shaders_dir_path=./resources/shaders/phong",
        "--shader_name=phong",
        "--model_name=sphere.obj",
        f"--checkpoint={checkpoint}",
    ]
    if headless:
        args.append("--window=headless")
    if save_preview:
        args.append(f"--save_preview={save_preview}")
    moderngl_window.run_window_config(NeuralPhongWindow, args=args)


if __name__ == "__main__":
    run_neural_renderer()

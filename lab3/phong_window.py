import os.path

import moderngl
import numpy as np
from PIL import Image
from pyrr import Matrix44
from random import random, randint

from base_window import BaseWindow


class PhongWindow(BaseWindow):

    def __init__(self, roll_colors = False, limit=100, **kwargs):
        # breakpoint()
        super(PhongWindow, self).__init__(**kwargs)
        self.frame = 0
        self.roll_colors = roll_colors
        self.limit = limit
        self.count = 0

    def init_shaders_variables(self):
        self.model_view_projection = self.program["model_view_projection"]
        self.model_matrix = self.program["model_matrix"]
        self.material_diffuse = self.program["material_diffuse"]
        self.material_shininess = self.program["material_shininess"]
        self.light_position = self.program["light_position"]
        self.camera_position = self.program["camera_position"]

    def on_render(self, time: float, frame_time: float):
        self.ctx.clear(0.0, 0.0, 0.0, 0.0)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        
        # make it easier 
        camera_position = [0.0, 0.0, 0.0]

        # zakres z zadnia wychodzi poza obszar widzenia kamery
        model_z = random() * (-40) -5
        model_xy_bound = (abs(model_z - camera_position[2]) -2)//2 * 0.9
        model_x = random() * (2* model_xy_bound) - model_xy_bound 
        model_y = random() * (2* model_xy_bound) - model_xy_bound  
        model_translation = [
            model_x,
            model_y,
            model_z
            ]

        # problem - w większości wychodzi biały - dodatkowe losowanie jakie składowe uwzględnić
        paint_red = 1
        paint_blue = 1
        paint_green = 1
        if(self.roll_colors):
            paint_red = randint(0,1)
            paint_green = randint(0,1)
            paint_blue = randint(0,1)
        material_diffuse = [randint(0, 255)*paint_red, randint(0, 255)*paint_green, randint(0, 255)*paint_blue]


        material_shininess = random()*17+3

        light_position = [random()*40-20, random()*40-20, random()*40-20]

        # rare case: light directly behind model
        while(light_position[2] < model_z and areObjectsOnSameLineTo00(light_position, model_translation)):
            light_position = [random()*40-20, random()*40-20, random()*40-20]
        

        
        model_matrix = Matrix44.from_translation(model_translation)
        proj = Matrix44.perspective_projection(45.0, self.aspect_ratio, 0.1, 1000.0)
        lookat = Matrix44.look_at(
            camera_position,
            (0.0, 0.0, -1.0),
            (0.0, 1.0, 0.0),
        )

        model_view_projection = proj * lookat * model_matrix

        self.model_view_projection.write(model_view_projection.astype('f4').tobytes())
        self.model_matrix.write(model_matrix.astype('f4').tobytes())
        self.material_diffuse.write(np.array(material_diffuse, dtype='f4').tobytes())
        self.material_shininess.write(np.array([material_shininess], dtype='f4').tobytes())
        self.light_position.write(np.array(light_position, dtype='f4').tobytes())
        self.camera_position.write(np.array(camera_position, dtype='f4').tobytes())

        self.vao.render()
        if self.output_path:
            img = (
                Image.frombuffer('RGBA', self.wnd.size, self.wnd.fbo.read(components=4))
                     .transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            )

            ball_coords = f"{model_translation[0]:.3f}_{model_translation[1]:.3}_{model_translation[2]:.3}"
            light_coords = f"{light_position[0]:.3f}_{light_position[1]:.3f}_{light_position[2]:.3f}"
            colors = f"{material_diffuse[0]}_{material_diffuse[1]}_{material_diffuse[2]}"
            img.save(os.path.join(
                self.output_path,
                f'image_{self.frame:04}_{ball_coords}_{light_coords}_{colors}.png'))
            self.frame += 1

        self.count += 1
        if(self.count >= self.limit):
            self.wnd.close()


def areObjectsOnSameLineTo00(further, closer):
    x_ratio = further[0]/closer[0]
    y_ratio = further[1]/closer[1]
    z_ratio = further[2]/closer[2]

    return np.isclose(x_ratio, y_ratio) and np.isclose(y_ratio, z_ratio) and np.isclose(x_ratio, z_ratio)


    

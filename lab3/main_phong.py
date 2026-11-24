from collections import namedtuple
from enum import Enum

import moderngl_window
from moderngl_window.conf import settings

from phong_window import PhongWindow

Task = namedtuple('Task', ['window_args', 'window_cls'])


class TaskType(Enum):
    @property
    def window_args(self):
        return self.value.window_args

    @property
    def window_cls(self):
        return self.value.window_cls

    PHONG = Task(
        [
           "--shaders_dir_path=./resources/shaders/phong",
            "--shader_name=phong",
            "--model_name=sphere.obj",
            "--output_path=./output/",
        ],
        PhongWindow
    )

# default_settings = {
#     "size": (128, 128)
# }

def generatePhongImages():    
    task = TaskType.PHONG
    # if(running_settings is None):
    #     running_settings = default_settings
    # settings.apply_from_dict(running_settings)
    moderngl_window.run_window_config(task.window_cls, args=task.window_args)


if __name__ == '__main__':
    generatePhongImages()





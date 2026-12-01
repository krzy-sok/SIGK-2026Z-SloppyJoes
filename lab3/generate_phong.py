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
            "--window=headless",
            "--shaders_dir_path=./resources/shaders/phong",
            "--shader_name=phong",
            "--model_name=sphere.obj",
            "--output_path=./output/",
        ],
        PhongWindow
    )


def generatePhongImages(limit: int = 3000):
    task = TaskType.PHONG
    args = [*task.window_args, f"--limit={limit}"]
    moderngl_window.run_window_config(task.window_cls, args=args)


if __name__ == '__main__':
    generatePhongImages()





"""Videos of the simulated robots, with a caption."""

from config import CONTROL_DT  # before mujoco: it tells it how to draw without a screen

import imageio.v2 as imageio  # noqa: I001
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = round(1 / CONTROL_DT)  # one frame for each control step is real time
INK, PAPER = (28, 32, 40), (255, 255, 255)


def camera(lookat, distance, azimuth=0, elevation=-55):
    """Azimuth 0 looks to the north, so that a map appears as it is written."""
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [*lookat, 0]
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    return cam


class View:
    """Draws one scene. The renderer is made at the first picture, when the model is known."""

    def __init__(self, width, height, cam, follow=False, spot=0.0):
        """`follow` keeps the robot in the middle, `spot` is the radius of a disc below it."""
        self.size, self.cam, self.renderer = (width, height), cam, None
        self.follow, self.spot = follow, spot

    def draw(self, world):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(world.model, self.size[1], self.size[0])
        if self.follow:
            self.cam.lookat[:2] += 0.1 * (world.xy() - self.cam.lookat[:2])
        self.renderer.update_scene(world.data, self.cam)
        if self.spot:
            scene = self.renderer.scene
            mujoco.mjv_initGeom(
                scene.geoms[scene.ngeom],
                mujoco.mjtGeom.mjGEOM_CYLINDER,
                np.array([self.spot, 0.002, 0]),
                np.array([*world.xy(), 0.004]),
                np.eye(3).ravel(),
                np.array([1, 1, 1, 1], dtype=np.float32),
            )
            scene.ngeom += 1
        return self.renderer.render()


def caption(picture, left, right=""):
    """Adds a white strip with some words under a picture."""
    h, w = picture.shape[:2]
    strip = max(26, round(w / 26))
    page = Image.new("RGB", (w, h + strip), PAPER)
    page.paste(Image.fromarray(picture), (0, 0))
    pen, font = ImageDraw.Draw(page), ImageFont.load_default(size=round(strip * 0.58))
    y = h + strip * 0.18
    pen.text((strip * 0.4, y), left, INK, font)
    if right:
        pen.text((w - strip * 0.4 - pen.textlength(right, font), y), right, INK, font)
    return np.asarray(page)


def open_video(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return imageio.get_writer(
        path, fps=FPS, codec="libx264", macro_block_size=2, ffmpeg_params=["-crf", "27"]
    )


def add_frame(video, picture):
    """The codec wants an even number of rows and columns."""
    video.append_data(picture[: picture.shape[0] // 2 * 2, : picture.shape[1] // 2 * 2])


def save_video(path, frames):
    with open_video(path) as video:
        for frame in frames:
            add_frame(video, frame)


class Film:
    """Records the execution of a plan, faster than real time. Pictures go straight to the file."""

    def __init__(self, path, problem, speed=2):
        rows, cols = problem.shape
        middle = problem.centre(((rows - 1) / 2, (cols - 1) / 2))
        self.video, self.speed, self.count = open_video(path), speed, 0
        self.words, self.last = "", None
        if problem.goal is None:
            self.views = [View(880, 640, camera(middle, 1.35 * max(rows + 0.6, 0.8 * cols)))]
        else:  # the Ant is small: a view of the maze and one that follows the robot
            whole = camera(middle, 1.32 * max(rows, 0.88 * cols), elevation=-75)
            near = camera(problem.centre(problem.start), 1.5, elevation=-50)
            self.views = [View(640, 560, whole, spot=0.3), View(560, 560, near, follow=True)]

    def say(self, words):
        self.words = words

    def shoot(self, world):
        self.count += 1
        if self.count % self.speed:
            return
        picture = np.concatenate([v.draw(world) for v in self.views], axis=1)
        self.last = caption(picture, self.words, f"simulated time {world.time:.0f} s")
        add_frame(self.video, self.last)

    def close(self):
        """The last picture stays for a second."""
        for _ in range(FPS):
            add_frame(self.video, self.last)
        self.video.close()

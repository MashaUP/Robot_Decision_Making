"""The videos linked in the report -> videos/

python src/make_videos.py                 # all of them
python src/make_videos.py pushes walks    # only some
"""

import argparse

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from config import MODELS_DIR, PLANS_DIR, ROOT, VIDEO_DIR
from controllers import Push, Walk, World, run
from disturb import MovedAnt, MovedBox
from executive import MazeMind, SokobanMind, supervise
from film import FPS, Film, View, camera, caption, save_video
from gen_maze import as_problem, gen_maze
from gen_sokoban import generate
from models import MLP
from plans import WAYS, read_problem
from scenes import box, box_target, build, tile
from solve import Maze, Sokoban, execute, load_policy


class Clip:
    """Keeps the pictures of one world."""

    def __init__(self, view, words):
        self.view, self.words, self.frames = view, words, []

    def shoot(self, world):
        self.frames.append(caption(self.view.draw(world), self.words, f"{world.time:.1f} s"))


def grid(clips, columns):
    """Clips side by side; the ones that end first wait on their last picture."""
    longest = max(len(c.frames) for c in clips) + FPS
    for t in range(longest):
        tiles = [c.frames[min(t, len(c.frames) - 1)] for c in clips]
        rows = [np.concatenate(tiles[i : i + columns], 1) for i in range(0, len(tiles), columns)]
        yield np.concatenate(rows, 0)


def pushes():
    """Six boxes, from the lightest on the most slippery floor to the heaviest on the roughest."""
    policy, clips = MLP.load(MODELS_DIR / "push.pt").act, []
    for i, (mass, friction) in enumerate(
        [(0.5, 0.1), (0.5, 0.3), (1.25, 0.2), (1.25, 0.1), (2.0, 0.1), (2.0, 0.3)]
    ):
        rng = np.random.default_rng([5, i])
        y, turn = rng.uniform(-0.05, 0.05), rng.uniform(-0.1, 0.1)
        bodies = [box("box1", 1, y, mass, friction, turn), box_target("target1", 2, 0)]
        view = View(480, 300, camera((1.05, 0), 2.6, azimuth=60, elevation=-32))
        clip = Clip(view, f"{mass} kg, friction {friction}")
        world = World(
            build("diffdrive", bodies, ["box1"]), "diffdrive", rng.uniform(-0.1, 0.1), clip
        )
        ok = run(world, Push(policy, "box1", (2, 0)), 10)
        run(world, Rest(), 0.4)
        print(
            f"push {mass} kg, friction {friction}: {'good' if ok else 'failed'} in {world.time:.1f} s"
        )
        clips.append(clip)
    save_video(VIDEO_DIR / "push_examples.mp4", grid(clips, 3))


class Rest:
    """Motors off."""

    def step(self, world):
        return np.zeros(world.model.nu)

    def done(self, world):
        return False


def walks():
    """One cell to the north, south, east and west, from a random heading."""
    policy, clips = MLP.load(MODELS_DIR / "walk.pt").act, []
    for i, (name, way) in enumerate(zip(("north", "south", "east", "west"), "nsew")):
        dr, dc = WAYS[way]
        goal = np.array([-dr, -dc], dtype=float)
        view = View(480, 400, camera(goal / 2, 2.0, elevation=-50))
        clip = Clip(view, f"one cell to the {name}")
        world = World(build("ant", [tile("target", *goal, 0.1)]), "ant", 2.0 * i, clip)
        ok = run(world, Walk(policy, goal), 10)
        print(f"walk {name}: {'good' if ok else 'failed'} in {world.time:.1f} s")
        clips.append(clip)
    save_video(VIDEO_DIR / "walk_examples.mp4", grid(clips, 2))


def stuck():
    """The same five cells with the mean of the policy and with draws from it."""
    clips, goals = [], np.cumsum([[1, 0], [0, 1], [0, 1], [-1, 0], [-1, 0]], axis=0)
    for sigma, words in ((0.0, "always the mean action"), (None, "actions drawn from the policy")):
        changes = {} if sigma is None else {"sigma": sigma}
        policy = MLP.load(MODELS_DIR / "walk.pt", **changes).act
        view = View(560, 480, camera((0.0, 1.0), 4.0, elevation=-60))
        clip = Clip(view, words)
        marks = [tile(f"cell{i}", *g, 0.12) for i, g in enumerate(goals)]
        world = World(build("ant", marks), "ant", 0.5, clip)
        reached = 0
        for g in goals:
            if not run(world, Walk(policy, g), 10):
                break
            reached += 1
        print(f"{words}: {reached} cells of {len(goals)}")
        clip.frames = clip.frames[::2]  # twice as fast
        clips.append(clip)
    save_video(VIDEO_DIR / "walk_mean_or_sample.mp4", grid(clips, 2))


def plan(name):
    problem = read_problem(PLANS_DIR / f"{name}.txt")
    film = Film(VIDEO_DIR / f"{name}.mp4", problem)
    r = execute(problem, load_policy(problem), np.random.default_rng([0, 0]), film)
    film.close()
    print(f"{name}: {'solved' if r['solved'] else 'failed'} in {r['seconds']:.0f} s")


class Explorer(MazeMind):
    """In the video the walls that the robot has not seen yet are pale."""

    def __init__(self, problem, world):
        super().__init__(problem, unknown=True)
        self.model = world.model

    def look(self, state, plan):
        blocked = super().look(state, plan)
        for r, c in self.problem.walls:
            seen, pale = [0.7, 0.35, 0, 1], [0.6, 0.6, 0.7, 1]
            self.model.geom(f"wall_{r}_{c}").rgba = seen if self.grid[r][c] else pale
        return blocked


def mission(name, problem, disturb=None, unknown=False, seed=0):
    """A random problem, with the plans of executive.py."""
    film = Film(VIDEO_DIR / f"{name}.mp4", problem, speed=4)
    rng, policy = np.random.default_rng(seed), load_policy(problem, seed=seed)
    if problem.goal is None:
        robot, mind = Sokoban(problem, policy, rng, film), SokobanMind(problem)
    else:
        robot = Maze(problem, policy, rng, film)
        mind = Explorer(problem, robot.world) if unknown else MazeMind(problem)
    r = supervise(robot, problem, mind, film=film, disturb=disturb(rng) if disturb else None)
    film.close()
    print(f"{name}: {r.outcome}, {r.executed} actions, {r.replans} new plans, {r.seconds:.0f} s")


MISSIONS = {
    "ai_sokoban_10x10": lambda: {"problem": generate(10, 3, 3, 1)},
    "ai_sokoban_holes": lambda: {"problem": generate(5, 2, 2, 0)},
    "ai_sokoban_moved_boxes": lambda: {"problem": generate(5, 3, 2, 0), "disturb": MovedBox},
    "ai_maze_moved_ant": lambda: {"problem": as_problem(*gen_maze(9, 12, 3)), "disturb": MovedAnt},
    "ai_maze_unknown": lambda: {"problem": as_problem(*gen_maze(9, 12, 14)), "unknown": True},
}


def cover(names=("sokoban_reference", "ai_maze_unknown"), height=330, pictures=110):
    """The animated picture of the README, from two of the videos."""
    parts = []
    for name in names:
        with imageio.get_reader(VIDEO_DIR / f"{name}.mp4") as video:
            times = set(np.linspace(0, video.count_frames() - 1, pictures).round().astype(int))
            chosen = [frame for i, frame in enumerate(video) if i in times]
        size = (round(chosen[0].shape[1] * height / chosen[0].shape[0]), height)
        parts.append([Image.fromarray(f).resize(size, Image.LANCZOS) for f in chosen])
    pages = []
    for left, right in zip(*parts):
        page = Image.new("RGB", (left.width + 8 + right.width, height), "white")
        page.paste(left, (0, 0))
        page.paste(right, (left.width + 8, 0))
        pages.append(page)
    path = ROOT / "docs" / "both-tasks.webp"
    path.parent.mkdir(exist_ok=True)
    pages[0].save(
        path, save_all=True, append_images=pages[1:], duration=130, loop=0, quality=55, method=6
    )
    print(f"saved {path}, {path.stat().st_size / 1e6:.1f} MB")


def main():
    plans = [f.stem for f in sorted(PLANS_DIR.glob("*.txt"))]
    todo = {"pushes": pushes, "walks": walks, "stuck": stuck}
    todo |= {name: (lambda n=name: plan(n)) for name in plans}
    todo |= {name: (lambda n=name: mission(n, **MISSIONS[n]())) for name in MISSIONS}
    todo["cover"] = cover
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("which", nargs="*", help=f"some of: {', '.join(todo)}")
    for name in p.parse_args().which or todo:
        todo[name]()


if __name__ == "__main__":
    main()

"""Things that go wrong while a plan is executed, to test the executive."""

import numpy as np

from config import CONTROL_DT
from plans import WAYS


def wait(world, seconds, words):
    """Motors off for a while, with some words for the video."""
    if world.film:
        world.film.say(words)
    for _ in range(round(seconds / CONTROL_DT)):
        world.step(np.zeros(world.model.nu))


def alive(problem):
    """Cells from which a box alone can still be pushed to a target."""
    found, queue = set(problem.targets), list(problem.targets)
    while queue:
        r, c = queue.pop()
        for dr, dc in WAYS.values():
            box, robot = (r - dr, c - dc), (r - 2 * dr, c - 2 * dc)
            if problem.free(box) and problem.free(robot) and box not in found:
                found.add(box)
                queue.append(box)
    return found


class MovedBox:
    """Now and then somebody moves a box to the next cell, where it is not lost for ever."""

    def __init__(self, rng, share=0.05):
        self.rng, self.share, self.times = rng, share, 0

    def __call__(self, robot):
        if self.rng.random() > self.share:
            return
        me, _, boxes = robot.state()
        good = alive(robot.problem) - {me, *boxes, *robot.problem.targets}
        near = [(b, (b[0] + dr, b[1] + dc)) for b in boxes for dr, dc in WAYS.values()]
        ways = [(old, new) for old, new in near if new in good]
        if not ways:
            return
        old, new = ways[self.rng.integers(len(ways))]
        world, name = robot.world, robot.box_in(old)
        at = world.model.joint(f"{name}_freejoint").qposadr[0]
        world.data.qpos[at : at + 2] = robot.problem.centre(new)
        world.refresh()
        wait(world, 0.4, "somebody moves a box")
        self.times += 1


class MovedAnt:
    """Now and then somebody lifts the Ant and puts it down in the next cell."""

    def __init__(self, rng, share=0.05):
        self.rng, self.share, self.times = rng, share, 0

    def __call__(self, robot):
        if self.rng.random() > self.share:
            return
        (r, c), world = robot.state()[0], robot.world
        near = [
            (r + dr, c + dc) for dr, dc in WAYS.values() if robot.problem.free((r + dr, c + dc))
        ]
        up = [*robot.problem.centre(near[self.rng.integers(len(near))]), 0.15]
        ant = world.model.body("ant").id
        weight = 9.81 * world.model.body_subtreemass[ant]
        if world.film:
            world.film.say("somebody moves the Ant")
        for _ in range(round(1.6 / CONTROL_DT)):  # a hand: a spring with a damper, no teleport
            pull = 60 * (up - world.data.xpos[ant]) - 20 * world.data.qvel[:3]
            world.data.xfrc_applied[ant, :3] = pull + [0, 0, weight]
            world.step(np.zeros(world.model.nu))
        world.data.xfrc_applied[ant] = 0
        wait(world, 0.4, "somebody moves the Ant")
        self.times += 1

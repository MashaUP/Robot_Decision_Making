"""One robot in one simulated scene, moved one action at a time.

The controllers have the interface of the course notebooks: step(state) gives the commands of
the motors. `done` tells when the action is over.
"""

import mujoco
import numpy as np

from config import CONTROL_DT, REACHED, STILL, WHEEL_BASE, WHEEL_RADIUS
from push_env import push_features
from sim import wrap, yaw_of, yaw_quat
from walk_env import walk_features


class World:
    """A scene that advances by one control period at a time, and may be filmed."""

    def __init__(self, model, body, yaw, film=None):
        """`body` is the robot, in the origin at the start; `yaw` is where it faces."""
        self.model, self.data, self.film = model, mujoco.MjData(model), film
        self.body, self.time = body, 0.0
        self.substeps = round(CONTROL_DT / model.opt.timestep)
        self.data.qpos[3:7] = yaw_quat(yaw)
        self.refresh()

    def refresh(self):
        """To call after changing the state of the scene by hand."""
        mujoco.mj_forward(self.model, self.data)

    def step(self, ctrl):
        self.data.ctrl[:] = np.clip(ctrl, *self.model.actuator_ctrlrange.T)
        mujoco.mj_step(self.model, self.data, self.substeps)
        self.time += CONTROL_DT
        if self.film:
            self.film.shoot(self)

    def xy(self, name=None):
        return self.data.body(name or self.body).xpos[:2].copy()

    def rot(self, name=None):
        return self.data.body(name or self.body).xmat.reshape(3, 3).copy()

    def yaw(self, name=None):
        return float(yaw_of(self.rot(name)))

    def velocity(self, name=None):
        """Angular and linear velocity of a body, in its own frame."""
        v = np.zeros(6)
        body = self.data.body(name or self.body).id
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY, body, v, 1)
        return v[:3], v[3:]

    def speed(self, name=None):
        return float(np.linalg.norm(self.velocity(name)[1]))


def diffdrive(v, w):
    """Forward speed [m/s] and turning rate [rad/s] -> speeds of the two wheels [rad/s]."""
    side = w * WHEEL_BASE / 2
    return np.array([v - side, v + side]) / WHEEL_RADIUS


class Drive:
    """Straight to a point, forwards or backwards, along a given heading."""

    def __init__(self, target_xy, yaw):
        self.target, self.yaw = np.asarray(target_xy), yaw
        self.axis = np.array([np.cos(yaw), np.sin(yaw)])

    def _errors(self, world):
        gap = self.target - world.xy()
        side = self.axis[0] * gap[1] - self.axis[1] * gap[0]
        return self.axis @ gap, side, wrap(self.yaw - world.yaw())

    def step(self, world):
        ahead, side, turn = self._errors(world)
        v = np.clip(2.5 * ahead, -0.4, 0.4)
        return diffdrive(v, 4 * turn + 8 * v * side)

    def done(self, world):
        return abs(self._errors(world)[0]) < 0.01 and world.speed() < 0.02


class Turn:
    """In place, to a given heading."""

    def __init__(self, yaw):
        self.yaw = yaw

    def step(self, world):
        return diffdrive(0.0, np.clip(5 * wrap(self.yaw - world.yaw()), -2, 2))

    def done(self, world):
        spin = abs(world.velocity()[0][2])
        return abs(wrap(self.yaw - world.yaw())) < 0.01 and spin < 0.05


class Push:
    """The learned policy of Task 1."""

    def __init__(self, policy, box, target_xy):
        self.policy, self.box, self.target = policy, box, np.asarray(target_xy)

    def step(self, world):
        mass = world.model.body(self.box).mass[0]
        friction = world.model.geom(self.box).friction[0]
        state = push_features(
            world.xy(), world.yaw(), world.xy(self.box), self.target, mass, friction
        )
        return self.policy(state[None])[0]

    def done(self, world):
        near = np.linalg.norm(world.xy(self.box) - self.target) < REACHED["push"]
        return near and max(world.speed(), world.speed(self.box)) < STILL


class Walk:
    """The learned policy of Task 2."""

    def __init__(self, policy, target_xy):
        self.policy, self.target = policy, np.asarray(target_xy)

    def step(self, world):
        spin, vel = world.velocity()
        joints = world.data.qpos[7:15], world.data.qvel[6:14]
        state = walk_features(
            world.xy()[None],
            world.rot()[None],
            vel[None],
            spin[None],
            joints[0][None],
            joints[1][None],
            self.target[None],
        )
        return self.policy(state)[0]

    def done(self, world):
        near = np.linalg.norm(world.xy() - self.target) < REACHED["walk"]
        return near and world.speed() < STILL


def run(world, controller, seconds):
    """Let a controller act until it is done. False if time runs out."""
    for _ in range(round(seconds / CONTROL_DT)):
        if controller.done(world):
            return True
        world.step(controller.step(world))
    return controller.done(world)

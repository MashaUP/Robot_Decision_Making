"""Many copies of a scene, stepped together by MuJoCo's own threads."""

import os

import mujoco
import numpy as np
from mujoco import rollout

from config import CONTROL_DT

STATE = mujoco.mjtState.mjSTATE_FULLPHYSICS


def wrap(angle):
    """Angle in [-pi, pi]."""
    return np.arctan2(np.sin(angle), np.cos(angle))


def yaw_quat(yaw):
    yaw = np.asarray(yaw, dtype=float)
    zero = np.zeros_like(yaw)
    return np.stack([np.cos(yaw / 2), zero, zero, np.sin(yaw / 2)], axis=-1)


def rotation(quat):
    """Rotation matrices [..., 3, 3] of quaternions [..., 4]."""
    w, x, y, z = np.moveaxis(quat / np.linalg.norm(quat, axis=-1, keepdims=True), -1, 0)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        axis=-2,
    )


def yaw_of(rot):
    """Heading of a body from its rotation matrix."""
    return np.arctan2(rot[..., 1, 0], rot[..., 0, 0])


class VecSim:
    """n independent simulations. `models` is one model, or a list of n variants of it.

    After mj_step the poses in mjData (xpos, xmat) are one physics step older than qpos and
    qvel. The data sets of the course were recorded reading those poses, so the state of one
    step before is kept too, as `old_qpos` and `old_qvel`.
    """

    def __init__(self, models, n):
        self.models = models
        self.model = models[0] if isinstance(models, list) else models
        self.n = n
        self.substeps = round(CONTROL_DT / self.model.opt.timestep)
        self._data = [mujoco.MjData(self.model) for _ in range(min(n, os.cpu_count() or 1))]
        size = mujoco.mj_stateSize(self.model, STATE)
        self._state, self._old = np.zeros((n, size)), np.zeros((n, size))
        # layout of the full state: time, qpos, qvel, ...
        q = slice(1, 1 + self.model.nq)
        v = slice(q.stop, q.stop + self.model.nv)
        self.qpos, self.qvel = self._state[:, q], self._state[:, v]
        self.old_qpos, self.old_qvel = self._old[:, q], self._old[:, v]
        self.qpos[:] = self.model.qpos0
        self.settle(slice(None))

    def settle(self, which):
        """To call after writing qpos or qvel by hand."""
        self._old[which] = self._state[which]

    def step(self, ctrl):
        """Hold the controls [n, nu] for one control period."""
        states, _ = rollout.rollout(
            self.models,
            self._data,
            self._state,
            np.asarray(ctrl, dtype=float)[:, None],
            nstep=self.substeps,
            persistent_pool=True,
        )
        self._old[:], self._state[:] = states[:, -2], states[:, -1]

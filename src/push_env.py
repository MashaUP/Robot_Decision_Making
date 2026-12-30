"""Task 1: a differential drive robot pushes a box to the next cell."""

import copy

import mujoco
import numpy as np

import scenes
from config import ACTION_LIMIT, CELL, FRICTION_RANGE, MASS_RANGE, REACHED, STILL
from sim import VecSim, rotation, wrap, yaw_of, yaw_quat


def push_features(robot_xy, robot_yaw, box_xy, target_xy, mass, friction):
    """The six inputs of the policy. Angles are seen from the robot, 0 is straight ahead."""
    to_box, to_target = box_xy - robot_xy, target_xy - box_xy
    return np.stack(
        [
            np.linalg.norm(to_box, axis=-1),
            wrap(np.arctan2(to_box[..., 1], to_box[..., 0]) - robot_yaw),
            np.linalg.norm(to_target, axis=-1),
            wrap(np.arctan2(to_target[..., 1], to_target[..., 0]) - robot_yaw),
            np.broadcast_to(mass, np.shape(robot_yaw)),
            np.broadcast_to(friction, np.shape(robot_yaw)),
        ],
        axis=-1,
    )


class PushSim:
    """n robots, each one cell behind a box of its own mass and friction."""

    def __init__(self, n, wheel_contacts=False):
        """The notebook leaves out the contacts between wheels and box, the recording had them."""
        alone = [] if wheel_contacts else ["box1"]
        base = scenes.build("diffdrive", [scenes.box("box1", CELL, 0, 1.0, 0.2)], alone)
        self.sim = VecSim([copy.copy(base) for _ in range(n)], n)
        self.n = n
        self._body, self._geom = base.body("box1").id, base.geom("box1").id
        self._unit_inertia = base.body_inertia[self._body].copy()  # of a box of 1 kg
        self._scratch = mujoco.MjData(base)
        self._bq = int(base.joint("box1_freejoint").qposadr[0])
        self._bv = int(base.joint("box1_freejoint").dofadr[0])

    def load(self, mass, friction):
        """Weight and friction of the boxes: one value for all, or one for each."""
        self.mass = np.broadcast_to(mass, (self.n,)).astype(float)
        self.friction = np.broadcast_to(friction, (self.n,)).astype(float)
        for m, kg, mu in zip(self.sim.models, self.mass, self.friction):
            m.body_mass[self._body] = kg
            m.body_inertia[self._body] = self._unit_inertia * kg
            m.geom_friction[self._geom, 0] = mu
            mujoco.mj_setConst(m, self._scratch)  # what MuJoCo derives from the masses

    def place(self, robot, box):
        """Everything still, robots and boxes in the poses [n, 3]: x, y, yaw."""
        q, b = self.sim.qpos, self._bq
        q[:] = self.sim.model.qpos0
        self.sim.qvel[:] = 0
        q[:, 0:2], q[:, 3:7] = robot[:, :2], yaw_quat(robot[:, 2])
        q[:, b : b + 2], q[:, b + 3 : b + 7] = box[:, :2], yaw_quat(box[:, 2])
        self.sim.settle(slice(None))
        self.target = np.tile([2 * CELL, 0.0], (self.n, 1))

    def reset(self, rng, mass=None, friction=None):
        """Robot near the origin, box near (1, 0), target in (2, 0), as in the data set."""
        n = self.n
        self.load(
            rng.uniform(*MASS_RANGE, n) if mass is None else mass,
            rng.uniform(*FRICTION_RANGE, n) if friction is None else friction,
        )
        robot = rng.uniform(-1, 1, (n, 3)) * [0.05, 0.05, 0.10]
        box = [CELL, 0, 0] + rng.uniform(-1, 1, (n, 3)) * [0.03, 0.03, 0.05]
        self.place(robot, box)
        return self.features()

    @property
    def robot_xy(self):
        return self.sim.old_qpos[:, 0:2]

    @property
    def robot_yaw(self):
        return yaw_of(rotation(self.sim.old_qpos[:, 3:7]))

    @property
    def box_xy(self):
        return self.sim.old_qpos[:, self._bq : self._bq + 2]

    @property
    def box_yaw(self):
        return yaw_of(rotation(self.sim.old_qpos[:, self._bq + 3 : self._bq + 7]))

    @property
    def error(self):
        return np.linalg.norm(self.box_xy - self.target, axis=1)

    @property
    def done(self):
        """The box is on the target, box and robot have stopped."""
        v = self.sim.old_qvel
        speed = np.maximum(
            np.linalg.norm(v[:, 0:2], axis=1),
            np.linalg.norm(v[:, self._bv : self._bv + 2], axis=1),
        )
        return (self.error < REACHED["push"]) & (speed < STILL)

    def features(self):
        return push_features(
            self.robot_xy, self.robot_yaw, self.box_xy, self.target, self.mass, self.friction
        )

    def step(self, action):
        self.sim.step(np.clip(action, -ACTION_LIMIT["push"], ACTION_LIMIT["push"]))
        return self.features()

"""Task 2: the Ant, eight torques, walks to a target up to one cell away."""

import numpy as np

import scenes
from config import ACTION_LIMIT, REACHED, STILL
from sim import VecSim, rotation, yaw_of, yaw_quat


def walk_features(xy, rot, vel, ang_vel, joint_pos, joint_vel, target_xy):
    """The 28 inputs of the policy.

    rot: [n, 3, 3] torso to world. vel, ang_vel: of the torso, in its own frame: forward, left,
    up. The notebook of the course reads them with mjOBJ_BODY, which is the frame of the
    principal axes of inertia: for this torso it is turned by half a circle, because of the
    tiny mass of the eyes. The data set was recorded in the frame of the torso (mjOBJ_XBODY).
    """
    to_target = target_xy - xy
    angle = np.arctan2(to_target[:, 1], to_target[:, 0]) - yaw_of(rot)
    where = [np.linalg.norm(to_target, axis=1), np.cos(angle), np.sin(angle)]
    up = rot[:, 2, :]  # the vertical of the world, seen from the torso
    return np.concatenate([np.stack(where, axis=1), up, vel, ang_vel, joint_pos, joint_vel], axis=1)


class WalkSim:
    """n ants, each with a target of its own."""

    def __init__(self, n, bodies=()):
        self.sim = VecSim(scenes.build("ant", bodies), n)
        self.n = n
        self.target = np.zeros((n, 2))

    def reset(self, rng, which=None):
        """In the origin, facing any direction, joints a little off their rest pose."""
        which = np.arange(self.n) if which is None else which
        k = len(which)
        q = self.sim.qpos
        q[which] = self.sim.model.qpos0
        q[which, 3:7] = yaw_quat(rng.uniform(-np.pi, np.pi, k))
        q[which, 7:15] = rng.uniform(-0.1, 0.1, (k, 8))
        self.sim.qvel[which] = 0
        self.sim.settle(which)

    @property
    def xy(self):
        return self.sim.old_qpos[:, 0:2]

    @property
    def rot(self):
        return rotation(self.sim.old_qpos[:, 3:7])

    @property
    def distance(self):
        return np.linalg.norm(self.target - self.xy, axis=1)

    @property
    def fallen(self):
        """On its back or on a side: the torso leans by more than 60 degrees."""
        return self.rot[:, 2, 2] < 0.5

    @property
    def done(self):
        speed = np.linalg.norm(self.sim.old_qvel[:, 0:3], axis=1)
        return (self.distance < REACHED["walk"]) & (speed < STILL)

    def features(self):
        rot, v = self.rot, self.sim.old_qvel
        return walk_features(
            self.xy,
            rot,
            np.einsum("nji,nj->ni", rot, v[:, 0:3]),
            v[:, 3:6],  # MuJoCo keeps it in the frame of the torso already
            self.sim.qpos[:, 7:15],
            self.sim.qvel[:, 6:14],
            self.target,
        )

    def step(self, torque):
        self.sim.step(np.clip(torque, -ACTION_LIMIT["walk"], ACTION_LIMIT["walk"]))
        return self.features()

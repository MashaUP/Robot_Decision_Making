"""The simulator gives the same states as the notebooks, and the robots are symmetric."""

import mujoco
import numpy as np
import pytest
from notebook_reference import encode_ant, encode_diffdrive

from config import WHEEL_BASE, WHEEL_RADIUS
from push_env import PushSim
from scenes import box, build
from sim import rotation, yaw_of, yaw_quat
from symmetry import MIRRORED, TURNED, _legs, mirror_push, mirror_walk, turn_walk
from walk_env import WalkSim


def test_push_states_are_those_of_the_notebook():
    rng, n = np.random.default_rng(0), 4
    env = PushSim(n)
    states = env.reset(rng)
    alone = []
    for i in range(n):
        x, y = env.sim.qpos[i, 13:15]
        model = build("diffdrive", [box("box1", x, y, env.mass[i], env.friction[i])], ["box1"])
        data = mujoco.MjData(model)
        data.qpos[:] = env.sim.qpos[i]
        mujoco.mj_forward(model, data)
        alone.append((model, data))
    for _ in range(80):  # long enough to reach the box and push it
        expected = [encode_diffdrive(m, d, np.array([2.0, 0.0])) for m, d in alone]
        assert np.allclose(states, expected, atol=1e-3)
        states = env.step(np.full((n, 2), 5.0))
        for m, d in alone:
            d.ctrl[:] = 5.0
            mujoco.mj_step(m, d, 4)
    assert (env.box_xy[:, 0] > 1.2).all()


def test_walk_states_are_those_of_the_notebook():
    rng, n = np.random.default_rng(1), 4
    env = WalkSim(n)
    env.reset(rng)
    env.target[:] = rng.uniform(-1, 1, (n, 2))
    model, alone = build("ant"), []
    for i in range(n):
        data = mujoco.MjData(model)
        data.qpos[:] = env.sim.qpos[i]
        mujoco.mj_forward(model, data)
        alone.append(data)
    states = env.features()
    for _ in range(15):
        expected = [encode_ant(model, d, t) for d, t in zip(alone, env.target)]
        assert np.allclose(states, expected, atol=1e-2)
        torque = rng.uniform(-0.3, 0.3, (n, 8))
        states = env.step(torque)
        for d, a in zip(alone, torque):
            d.ctrl[:] = a
            mujoco.mj_step(model, d, 4)


def test_the_notebook_reads_velocities_in_a_turned_frame():
    """Why walk_env.py does not copy the encoder of the notebook."""
    model = build("ant")
    data = mujoco.MjData(model)
    data.qvel[0] = 1.0  # one metre per second forward
    mujoco.mj_forward(model, data)
    right = encode_ant(model, data, np.zeros(2))[6:9]
    notebook = encode_ant(model, data, np.zeros(2), mujoco.mjtObj.mjOBJ_BODY)[6:9]
    assert np.allclose(right, [1, 0, 0], atol=1e-6)
    assert not np.allclose(notebook, right, atol=0.5)


def test_mirrored_push():
    rng, n = np.random.default_rng(2), 6
    left, right = PushSim(n), PushSim(n)
    f = left.reset(rng)
    right.load(left.mass, left.friction)
    flip = [1, -1, -1]
    robot = np.column_stack([left.robot_xy, left.robot_yaw])
    crate = np.column_stack([left.box_xy, left.box_yaw])
    right.place(robot * flip, crate * flip)
    g = right.features()
    for _ in range(60):
        action = np.clip(rng.normal(4, 0.5, (n, 2)), -5, 5)
        mirrored, other = mirror_push(f, action)
        assert np.allclose(mirrored, g, atol=1e-3)
        f, g = left.step(action), right.step(other)


@pytest.mark.parametrize("quarters", [0, 1, 2, 3])
@pytest.mark.parametrize("mirror", [False, True])
def test_turned_and_mirrored_ant(quarters, mirror):
    rng, n = np.random.default_rng(3), 6
    one, two = WalkSim(n), WalkSim(n)
    one.reset(rng)
    one.target[:] = rng.uniform(-1, 1, (n, 2))
    q, target = one.sim.qpos.copy(), one.target.copy()
    yaw, joints = yaw_of(rotation(q[:, 3:7])) + quarters * np.pi / 2, q[:, 7:15]
    for _ in range(quarters):
        joints = _legs(joints, TURNED)
    if mirror:
        yaw, joints = -yaw, _legs(joints, MIRRORED, -1)
        q[:, 1] *= -1
        target[:, 1] *= -1
    two.sim.qpos[:] = np.concatenate([q[:, :3], yaw_quat(yaw), joints], axis=1)
    two.sim.settle(slice(None))
    two.target[:] = target
    f, g = one.features(), two.features()
    for _ in range(10):
        torque = rng.uniform(-0.5, 0.5, (n, 8))
        turned, other = turn_walk(f, torque, quarters)
        if mirror:
            turned, other = mirror_walk(turned, other)
        assert np.median(np.abs(turned - g)) < 1e-2
        f, g = one.step(torque), two.step(other)


def test_size_of_the_wheels():
    model = build("diffdrive")
    left, right = model.body("left_wheel"), model.body("right_wheel")
    assert left.pos[1] - right.pos[1] == pytest.approx(WHEEL_BASE)
    assert model.geom_size[left.geomadr[0], 0] == pytest.approx(WHEEL_RADIUS)

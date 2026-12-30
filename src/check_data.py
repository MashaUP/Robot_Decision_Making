"""What is in the two data sets, and do they come from this simulator?

The recorded actions of some episodes are given again to the simulator, from the recorded start.
If everything is the same the robot has to go through the recorded states.

python src/check_data.py
"""

import mujoco
import numpy as np

from common import save_json
from config import ACTION_LIMIT, CONTROL_DT, OUT_DIR, WALK_FEATURES
from datasets import load_dataset
from push_env import PushSim
from sim import rotation
from walk_env import WalkSim

STEPS = 80


def describe(task, data):
    ok, shaken = data["episode_success"], data["episode_perturbed"]
    return {
        "steps": len(data["episode"]),
        "episodes": len(ok),
        "perturbed": int(shaken.sum()),
        "success_clean": float(ok[~shaken].mean()),
        "success_perturbed": float(ok[shaken].mean()),
        "median_seconds": float(np.median(data["episode_length"][ok]) * CONTROL_DT),
        "actions_at_the_limit": float((np.abs(data["actions"]) > 0.99 * ACTION_LIMIT[task]).mean()),
    }


def target_on_the_right(data):
    """How often the expert of the Ant has the target on its right, before the last 10 cm."""
    distance, _, sine = data["observations"][:, :3].T
    return float((sine[distance > 0.1] < 0).mean())


def clean_episodes(data, n=60):
    """First rows of n episodes without noise that last at least STEPS steps."""
    ids = np.flatnonzero(~data["episode_perturbed"] & (data["episode_length"] >= STEPS))[:n]
    return ids, np.searchsorted(data["episode"], ids)


def replay_push(data, wheel_contacts):
    ids, first = clean_episodes(data)
    env = PushSim(len(ids), wheel_contacts)
    env.load(data["episode_mass"][ids], data["episode_friction"][ids])
    env.place(data["robot_pose"][first], data["box_pose"][first])
    gap = []
    for t in range(STEPS):
        gap.append(np.linalg.norm(env.box_xy - data["box_pose"][first + t, :2], axis=1))
        env.step(data["actions"][first + t])
    return np.median(gap, axis=1)


def replay_walk(data):
    """Also compares two ways of reading the velocities of the torso."""
    ids, first = clean_episodes(data)
    env = WalkSim(len(ids))
    env.sim.qpos[:] = data["qpos"][first]
    env.sim.settle(slice(None))
    env.target[:] = data["episode_target"][ids]
    m = env.sim.model
    axes = rotation(m.body_iquat[m.body("ant").id])
    speeds = [i for i, n in enumerate(WALK_FEATURES) if n.startswith(("vel_x", "vel_y", "vel_z"))]
    gap, torso, inertia = [], [], []
    for t in range(STEPS):
        f, recorded = env.features(), data["observations"][first + t]
        gap.append(np.linalg.norm(env.xy - data["body_pose"][first + t, :2], axis=1))
        torso.append(np.abs(f[:, speeds] - recorded[:, speeds]).max(axis=1))
        inertia.append(np.abs(f[:, speeds] @ axes - recorded[:, speeds]).max(axis=1))
        env.step(data["actions"][first + t])
    return np.median(gap, axis=1), float(np.median(torso)), float(np.median(inertia))


def main():
    push, walk = load_dataset("push"), load_dataset("walk")
    gap_walk, torso, inertia = replay_walk(walk)
    result = {
        "mujoco": mujoco.__version__,
        "push": {
            **describe("push", push),
            "replay_gap_m": replay_push(push, False).round(6).tolist(),
            "replay_gap_with_wheel_contacts_m": replay_push(push, True).round(6).tolist(),
        },
        "walk": {
            **describe("walk", walk),
            "target_on_the_right": target_on_the_right(walk),
            "replay_gap_m": gap_walk.round(6).tolist(),
            "velocity_error_torso_frame": torso,
            "velocity_error_notebook_frame": inertia,
        },
    }
    save_json(result, OUT_DIR / "data_check.json")
    for task in ("push", "walk"):
        r = result[task]
        print(f"{task}: {r['steps']} steps, {r['episodes']} episodes, {r['perturbed']} perturbed")
        print(f"  success: {r['success_clean']:.1%} clean, {r['success_perturbed']:.1%} perturbed")
        for key, words in (
            ("replay_gap_m", "replayed episodes"),
            ("replay_gap_with_wheel_contacts_m", "same, if the wheels touch the box"),
        ):
            if key in r:
                gaps = ", ".join(
                    f"{100 * r[key][t]:.2f} cm at {t * CONTROL_DT:.1f} s" for t in (30, 50, 60, 79)
                )
                print(f"  {words}, median distance from the recording: {gaps}")
    print(f"velocities of the torso, median error: {torso:.4f} m/s in its own frame, "
          f"{inertia:.4f} m/s as the notebook reads them")  # fmt: skip


if __name__ == "__main__":
    main()

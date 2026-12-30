"""Paths and constants shared by all scripts."""

import os
import sys
from pathlib import Path

# On a Linux machine without a screen MuJoCo can still draw, with EGL. It reads this variable
# when it is imported: scripts that draw import this module before the others.
if sys.platform == "linux" and "DISPLAY" not in os.environ:
    os.environ.setdefault("MUJOCO_GL", "egl")

# ----------------------------------------------------------------------------
# Paths (inside the project folder, unless ROBOT_DATA / ROBOT_OUT say otherwise)
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
PLANS_DIR = ROOT / "plans"
PDDL_DIR = ROOT / "pddl"  # the two domains
MODELS_DIR = ROOT / "models"  # the trained policies
DATA_DIR = Path(os.environ.get("ROBOT_DATA", ROOT / "data"))
OUT_DIR = Path(os.environ.get("ROBOT_OUT", ROOT / "results"))
FIG_DIR = OUT_DIR / "figures"
VIDEO_DIR = ROOT / "videos"

SEED = 42

# ----------------------------------------------------------------------------
# Data sets of the course: file names, inputs and outputs of the two policies
# ----------------------------------------------------------------------------
DATASETS = {
    "push": DATA_DIR / "ML2026_diffdrive_push_dataset.npz",
    "walk": DATA_DIR / "ML2026_ant_walk_dataset.npz",
}

PUSH_FEATURES = [
    "robot_box_dist",
    "robot_box_heading",
    "box_target_dist",
    "box_target_heading",
    "box_mass",
    "box_friction",
]
PUSH_ACTIONS = ["vel_left_wheel", "vel_right_wheel"]

JOINTS = ["hip_fl", "ankle_fl", "hip_fr", "ankle_fr", "hip_bl", "ankle_bl", "hip_br", "ankle_br"]
WALK_FEATURES = (
    ["target_dist", "target_cos", "target_sin", "up_x", "up_y", "up_z"]
    + ["vel_x", "vel_y", "vel_z", "ang_vel_x", "ang_vel_y", "ang_vel_z"]
    + [f"pos_{j}" for j in JOINTS]
    + [f"vel_{j}" for j in JOINTS]
)
WALK_ACTIONS = [f"torque_{j}" for j in JOINTS]

FEATURES = {"push": PUSH_FEATURES, "walk": WALK_FEATURES}
ACTIONS = {"push": PUSH_ACTIONS, "walk": WALK_ACTIONS}
ACTION_LIMIT = {"push": 5.0, "walk": 1.0}  # rad/s of the wheels, Nm of the joints

# ----------------------------------------------------------------------------
# The simulated world: metres, seconds
# ----------------------------------------------------------------------------
CONTROL_DT = 0.04  # one decision of the policy, four steps of the simulator
CELL = 1.0
TIME_LIMIT = 10.0  # for one push or one walk, as in the data sets

BOX_SIDE = 0.30
MASS_RANGE = (0.5, 2.0)  # ranges of the push data set
FRICTION_RANGE = (0.1, 0.3)
WHEEL_RADIUS = 0.10
WHEEL_BASE = 0.34

# An action is over when the target is this close and everything has stopped
REACHED = {"push": 0.03, "walk": 0.05}
STILL = 0.05  # m/s

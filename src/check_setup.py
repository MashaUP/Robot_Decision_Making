"""Check the environment: libraries, drawing without a screen, data sets within reach.

python src/check_setup.py
"""

import platform

from config import DATASETS, MODELS_DIR

import imageio  # noqa: I001  (after config, which prepares MuJoCo)
import mujoco
import numpy
import sklearn
import torch

from scenes import box, build

print("python     ", platform.python_version(), "on", platform.system())
for module in (mujoco, torch, numpy, sklearn, imageio):
    print(f"{module.__name__:11s}", module.__version__)
print("training on", "the GPU" if torch.cuda.is_available() else "the CPU, which is enough")

model = build("diffdrive", [box("box1", 1, 0, 1.0, 0.2)], ["box1"])
data = mujoco.MjData(model)
mujoco.mj_step(model, data, 10)
renderer = mujoco.Renderer(model, 120, 160)
renderer.update_scene(data)
print("simulator   ok, picture", renderer.render().shape)

for task, path in DATASETS.items():
    print(f"data, {task}  ", "found" if path.exists() else f"missing: {path} (see data/README.md)")
for task in DATASETS:
    path = MODELS_DIR / f"{task}.pt"
    print(f"policy, {task}", "found" if path.exists() else "missing: run python src/train.py")

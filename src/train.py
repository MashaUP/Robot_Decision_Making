"""Trains the final policies and measures them once on the test data.

python src/train.py                  # both tasks, three seeds each -> models/, results/
python src/train.py --task walk
"""

import argparse

import mujoco
import numpy as np

from common import save_json, write_csv
from config import MODELS_DIR, OUT_DIR
from evaluate import route_trials, summary, trials
from experiments import SEEDS, TASKS, Data
from models import errors

TEST_SEED = 2000  # starts of the simulator that nothing else uses

# Chosen with experiments.py on the validation data
FINAL = {
    "push": {"batch": 128, "lr": 3e-3, "epochs": 60},
    "walk": {"activation": "tanh", "hidden": (512, 512), "epochs": 100, "sigma": 0.15},
}


def train(task):
    data, rows, best = Data(task), [], None
    for seed in SEEDS:
        model, seconds = data.fit(**FINAL[task], seed=seed)
        val = min(h["val"] for h in model.history)
        row = {"seed": seed, "fit_s": seconds, "val_nrmse": float(np.sqrt(val))}
        row |= {
            f"test_{k}": v for k, v in errors(model, data.x[data.test], data.y[data.test]).items()
        }
        row |= summary(trials(task, model.act, 1000, TEST_SEED))
        if task == "walk":
            many = route_trials(model.act, 300, TEST_SEED)
            row["ten_cells"] = float((many["count"] == many["cells"]).mean())
        rows.append(row)
        print(" | ".join(f"{k} {v:.3f}" for k, v in row.items()), flush=True)
        if best is None or val < best[0]:
            best = (val, model)
    write_csv(OUT_DIR / f"final_{task}.csv", rows)
    model = best[1]
    model.save(MODELS_DIR / f"{task}.pt")
    write_csv(OUT_DIR / f"curve_{task}.csv", model.history)
    save_json(model.config, OUT_DIR / f"final_{task}.json")
    print("saved", MODELS_DIR / f"{task}.pt")


def main():
    mujoco.set_mju_user_warning(None)
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--task", choices=TASKS, default=None, help="default: both")
    a = p.parse_args()
    for task in [a.task] if a.task else TASKS:
        print(f"== {task}")
        train(task)


if __name__ == "__main__":
    main()

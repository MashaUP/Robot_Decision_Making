"""The comparisons of the report. Each one writes a table in results/.

python src/experiments.py families    # linear, polynomial, nearest neighbours, neural network
python src/experiments.py search      # hyper-parameters of the network
python src/experiments.py amount      # how many episodes are needed
python src/experiments.py kind        # clean episodes, shaken ones, or both
python src/experiments.py params      # Task 1: does the policy need to know mass and friction?
python src/experiments.py noise       # Task 2: the policy as a distribution, many cells in a row
python src/experiments.py frame       # Task 2: the velocities as the notebook reads them

Everything here is chosen and measured on validation episodes and on validation starts of the
simulator. The test episodes and the test starts are only used by train.py.
"""

import argparse

import mujoco
import numpy as np

from common import Timer, write_csv
from config import MODELS_DIR, OUT_DIR
from datasets import load_dataset, some_episodes, split_episodes
from evaluate import push_trials, route_trials, summary, trials, walk_trials
from models import MLP, errors, make_model
from sim import rotation

VAL_SEED = 1000  # starts of the simulator used to choose
SEEDS = (0, 1, 2)
TASKS = ("push", "walk")

# The network everything else is compared with
BASE = {"push": {"epochs": 20}, "walk": {"epochs": 40}}

SEARCH = {
    "push": [
        {},
        {"hidden": (64, 64)},
        {"hidden": (128, 128)},
        {"hidden": (512, 512)},
        {"hidden": (256, 256, 256)},
        {"lr": 3e-4},
        {"lr": 3e-3},
        {"batch": 128},
        {"batch": 2048},
        {"activation": "tanh"},
        {"activation": "elu"},
        {"loss": "l1"},
        {"epochs": 60},
        {"inputs": "xy"},
        {"use_params": False},
        {"augment": True},
        # the best single changes together
        {"batch": 128, "lr": 3e-3, "epochs": 60},
    ],
    "walk": [
        {},
        {"hidden": (128, 128)},
        {"hidden": (512, 512)},
        {"hidden": (256, 256, 256)},
        {"lr": 3e-4},
        {"lr": 3e-3},
        {"batch": 128},
        {"batch": 2048},
        {"activation": "tanh"},
        {"activation": "elu"},
        {"loss": "l1"},
        {"epochs": 100},
        {"hidden": (512, 512), "epochs": 100},
        {"hidden": (512, 512, 512), "epochs": 100},
        {"augment": True},
        # the best single changes together
        {"activation": "tanh", "hidden": (512, 512), "epochs": 100},
    ],
}


class Data:
    """One data set, split by episodes."""

    def __init__(self, task):
        self.task, self.raw = task, load_dataset(task)
        self.x, self.y = self.raw["observations"], self.raw["actions"]
        self.train, self.val, self.test = split_episodes(self.raw)

    def fit(self, kind="mlp", rows=None, **options):
        rows = self.train if rows is None else rows
        model = make_model(self.task, kind, **options)
        with Timer() as t:
            model.fit(self.x[rows], self.y[rows], self.x[self.val], self.y[self.val])
        return model, t.elapsed

    def score(self, model, n=500):
        """Error on the validation episodes, success on the validation starts."""
        s = summary(trials(self.task, model.predict, n, VAL_SEED))
        return {**errors(model, self.x[self.val], self.y[self.val]), **s}


def show(row):
    keys = [k for k in row if k not in ("ci_low", "ci_high")]
    print(
        " | ".join(
            f"{k} {row[k]:.3f}" if isinstance(row[k], float) else f"{k} {row[k]}" for k in keys
        ),
        flush=True,
    )


def families(task):
    data, rows = Data(task), []
    for kind, options in [
        ("linear", {}),
        ("poly", {"degree": 2}),
        ("poly", {"degree": 3}),
        ("knn", {"k": 1}),
        ("knn", {"k": 8}),
        ("knn", {"k": 32}),
        ("mlp", BASE[task]),
    ]:
        if task == "walk" and options.get("degree") == 3:
            continue  # 4494 terms, more than the memory of a laptop
        model, seconds = data.fit(kind, **options)
        note = " ".join(f"{k}={v}" for k, v in options.items() if k != "epochs")
        rows.append({"model": f"{kind} {note}".strip(), "fit_s": seconds, **data.score(model)})
        show(rows[-1])
    write_csv(OUT_DIR / f"families_{task}.csv", rows)


def search(task):
    data, rows = Data(task), []
    for change in SEARCH[task]:
        model, seconds = data.fit(**{**BASE[task], **change})
        name = " ".join(
            f"{k}={'x'.join(map(str, v)) if k == 'hidden' else v}" for k, v in change.items()
        )
        rows.append({"change": name or "base", "fit_s": seconds, **data.score(model)})
        show(rows[-1])
    write_csv(OUT_DIR / f"search_{task}.csv", rows)
    best = min(rows, key=lambda r: r["nrmse"])
    print(f"lowest validation error: {best['change']}")


def amount(task):
    """The same number of training steps, whatever the number of episodes."""
    data, rows = Data(task), []
    for n in (12, 25, 50, 100, 200, 400, 800):
        part = some_episodes(data.raw, data.train, n)
        epochs = round(BASE[task]["epochs"] * len(data.train) / len(part))
        for seed in SEEDS:
            model, seconds = data.fit(rows=part, epochs=epochs, seed=seed)
            rows.append(
                {
                    "episodes": n,
                    "steps": len(part),
                    "seed": seed,
                    "fit_s": seconds,
                    **data.score(model),
                }
            )
            show(rows[-1])
    write_csv(OUT_DIR / f"amount_{task}.csv", rows)


def kind(task):
    """Three training sets of the same size, with and without noise on the executed actions."""
    data, rows = Data(task), []
    shaken = data.raw["episode_perturbed"][data.raw["episode"]]
    good = data.raw["episode_success"][data.raw["episode"]]
    train = np.isin(np.arange(len(shaken)), data.train)
    n = min(len(np.unique(data.raw["episode"][train & s])) for s in (shaken, ~shaken))
    for name, mask in (
        ("clean", ~shaken),
        ("shaken", shaken),
        ("both", shaken | ~shaken),
        ("both, only successes", good),
    ):
        part = some_episodes(data.raw, np.flatnonzero(train & mask), n)
        epochs = round(BASE[task]["epochs"] * len(data.train) / len(part))
        for seed in SEEDS:
            model, _ = data.fit(rows=part, epochs=epochs, seed=seed)
            row = {"episodes": name, "n": n, "seed": seed, **data.score(model)}
            if task == "walk":  # and how well it stands the noise of its own actions
                model.config["sigma"] = 0.15
                many = route_trials(model.act, 300, VAL_SEED)
                row["ten_cells"] = float((many["count"] == many["cells"]).mean())
            rows.append(row)
            show(row)
    write_csv(OUT_DIR / f"kind_{task}.csv", rows)


def params():
    """Policies that know mass and friction and policies that do not, on boxes in and out of the
    ranges of the data set (0.5 to 2 kg, 0.1 to 0.3)."""
    data, rows, wrong = Data("push"), [], []
    for seed in SEEDS:
        for use in (True, False):
            model, _ = data.fit(**BASE["push"], use_params=use, seed=seed)
            for mass in (0.25, 0.5, 1.25, 2.0, 4.0, 8.0):
                for friction in (0.05, 0.1, 0.2, 0.3, 0.5, 0.8):
                    s = summary(push_trials(model.predict, 100, VAL_SEED, mass, friction))
                    rows.append(
                        {"use_params": use, "seed": seed, "mass": mass, "friction": friction, **s}
                    )
            inside = summary(push_trials(model.predict, 500, VAL_SEED))
            show({"use_params": use, "seed": seed, **inside})
            if use:
                for told in ((0.5, 0.1), (0.5, 0.3), (2.0, 0.1), (2.0, 0.3)):
                    s = summary(push_trials(model.predict, 500, VAL_SEED, told=told))
                    wrong.append(
                        {"told_mass": told[0], "told_friction": told[1], "seed": seed, **s}
                    )
                    show(wrong[-1])
    write_csv(OUT_DIR / "params_push.csv", rows)
    write_csv(OUT_DIR / "params_push_wrong.csv", wrong)


def noise():
    """One cell and ten cells in a row, with more and more noise on the torques."""
    rows = []
    for name in ("walk", "walk_rl"):
        path = MODELS_DIR / f"{name}.pt"
        if not path.exists():
            continue
        for sigma in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3):
            model = MLP.load(path, sigma=sigma)
            one = summary(walk_trials(model.act, 500, VAL_SEED))
            many = route_trials(model.act, 300, VAL_SEED)
            full = many["count"] == many["cells"]
            rows.append(
                {
                    "model": name,
                    "sigma": sigma,
                    **one,
                    "ten_cells": float(full.mean()),
                    "cells": float(many["count"].mean()),
                }
            )
            show(rows[-1])
    write_csv(OUT_DIR / "noise_walk.csv", rows)


def frame():
    """What happens with the velocities in the frame of the principal axes of inertia."""

    def as_in_notebook(env):
        f = env.features()
        m = env.sim.model
        axes = rotation(m.body_iquat[m.body("ant").id])
        f[:, 6:9], f[:, 9:12] = f[:, 6:9] @ axes, f[:, 9:12] @ axes
        return f

    rows = []
    for name, encode in (
        ("torso, as in the data", None),
        ("inertia, as in the notebook", as_in_notebook),
    ):
        for sigma in (0.0, 0.15):
            model = MLP.load(MODELS_DIR / "walk.pt", sigma=sigma)
            one = summary(walk_trials(model.act, 500, VAL_SEED, encode=encode))
            many = route_trials(model.act, 300, VAL_SEED, encode=encode)
            ten = float((many["count"] == many["cells"]).mean())
            rows.append({"frame": name, "sigma": sigma, **one, "ten_cells": ten})
            show(rows[-1])
    write_csv(OUT_DIR / "frame_walk.csv", rows)


def main():
    mujoco.set_mju_user_warning(None)
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "what", choices=["families", "search", "amount", "kind", "params", "noise", "frame"]
    )
    p.add_argument("--task", choices=TASKS, default=None, help="default: both")
    a = p.parse_args()
    if a.what in ("params", "noise", "frame"):
        globals()[a.what]()
        return
    for task in [a.task] if a.task else TASKS:
        print(f"== {a.what}: {task}")
        globals()[a.what](task)


if __name__ == "__main__":
    main()

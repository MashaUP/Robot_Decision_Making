"""Figures of the report from the tables in results/ -> results/figures/

python src/make_plots.py
"""

import numpy as np

from config import (
    CONTROL_DT,
    FEATURES,
    FIG_DIR,
    FRICTION_RANGE,
    MASS_RANGE,
    MODELS_DIR,
    OUT_DIR,
    PLANS_DIR,
)

import matplotlib  # noqa: I001  (after config)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from common import load_json
from controllers import Push, Walk, World, run
from datasets import load_dataset
from film import View, camera
from models import MLP
from plans import read_problem
from scenes import box, box_target, build, tile
from solve import execute, load_policy

INK, SOFT, LINE = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE, GREEN, GRAY = "#257de0", "#f47230", "#00b894", "#b4b4b4"
NAMES = {"push": "Task 1, push", "walk": "Task 2, walk"}
COLOUR = {"push": BLUE, "walk": ORANGE}
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])

plt.rcParams.update(
    {
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 9,
        "axes.edgecolor": LINE,
        "axes.labelcolor": SOFT,
        "axes.titlesize": 10,
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": LINE,
        "grid.linewidth": 0.8,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
        "text.color": INK,
    }
)
DOT = {"marker": "o", "markersize": 7, "markeredgecolor": "white", "markeredgewidth": 1.5}
PERCENT = plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%")


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png")
    plt.close(fig)
    print("saved", FIG_DIR / f"{name}.png")


def table(name):
    path = OUT_DIR / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else None


def expert():
    """Where the target is, seen from the Ant, while the expert walks."""
    data = load_dataset("walk")
    x = dict(zip(FEATURES["walk"], data["observations"].T))
    moving = x["target_dist"] > 0.1
    angle = np.degrees(np.arctan2(x["target_sin"], x["target_cos"]))[moving]
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    ax.hist(
        angle,
        bins=np.arange(-180, 181, 15),
        color=BLUE,
        rwidth=0.92,
        weights=np.full(len(angle), 1 / len(angle)),
    )
    ax.set_xticks([-180, -90, 0, 90, 180], ["behind", "right", "ahead", "left", "behind"])
    ax.yaxis.set_major_formatter(PERCENT)
    ax.grid(axis="x", visible=False)
    ax.set_title("Direction of the target seen from the Ant, share of the recorded steps")
    save(fig, "expert_direction")


def replay():
    r = load_json(OUT_DIR / "data_check.json")
    lines = [
        ("Task 1, scene of the notebook", BLUE, r["push"]["replay_gap_m"]),
        ("Task 1, wheels touch the box", GRAY, r["push"]["replay_gap_with_wheel_contacts_m"]),
        ("Task 2", ORANGE, r["walk"]["replay_gap_m"]),
    ]
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    for name, colour, gap in lines:
        ax.plot(CONTROL_DT * np.arange(len(gap)), 100 * np.array(gap), color=colour, label=name)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("distance [cm]")
    ax.set_title("Recorded actions replayed: distance from the recording (median)")
    ax.legend(loc="upper left")
    save(fig, "replay")


def families():
    """Error on the data against success in the simulator."""
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1), sharey=True)
    labels = {"linear": "linear", "poly": "polynomial", "knn": "neighbours", "mlp": "network"}
    on_the_left = {"push": ("linear", "knn k=32"), "walk": ("linear", "poly degree=2")}  # names
    for ax, task in zip(axes, ("push", "walk")):
        df = table(f"families_{task}")
        for _, r in df.iterrows():
            kind, _, option = r["model"].partition(" ")
            name = labels[kind] + (
                f" ({option.replace('degree=', '').replace('k=', '')})" if option else ""
            )
            strong = kind == "mlp"
            ax.plot(
                r["nrmse"],
                r["success"],
                ls="",
                **{**DOT, "markersize": 9},
                color=COLOUR[task] if strong else GRAY,
            )
            left = r["model"] in on_the_left[task]
            ax.annotate(
                name,
                (r["nrmse"], r["success"]),
                (-7 if left else 7, 0),
                textcoords="offset points",
                ha="right" if left else "left",
                va="center",
                fontsize=8,
            )
        ax.set_xlim(0, 0.72)
        ax.set_ylim(-0.05, 1.08)
        ax.set_title(NAMES[task])
        ax.set_xlabel("error on the validation episodes (nrmse)")
        ax.yaxis.set_major_formatter(PERCENT)
    axes[0].set_ylabel("success in the simulator")
    save(fig, "families")


def curves():
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8))
    for ax, task in zip(axes, ("push", "walk")):
        h = table(f"curve_{task}")
        ax.semilogy(h["epoch"], h["train"], color=GRAY, label="training")
        ax.semilogy(h["epoch"], h["val"], color=COLOUR[task], label="validation")
        ax.set_title(NAMES[task])
        ax.set_xlabel("epoch")
        ax.legend()
    axes[0].set_ylabel("mean squared error, standardised")
    save(fig, "learning_curves")


def amount():
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    for task in ("push", "walk"):
        g = table(f"amount_{task}").groupby("episodes")["success"]
        n, mean = np.array(list(g.groups)), g.mean()
        ax.fill_between(n, g.min(), g.max(), color=COLOUR[task], alpha=0.12, lw=0)
        ax.plot(n, mean, color=COLOUR[task], label=NAMES[task], **DOT)
    ax.set_xscale("log")
    ax.set_xticks(n, n)
    ax.minorticks_off()
    ax.set_ylim(0, 1.04)
    ax.yaxis.set_major_formatter(PERCENT)
    ax.set_xlabel("recorded episodes used for training")
    ax.set_title("Success in the simulator (mean and range of three seeds)")
    ax.legend(loc="lower right")
    save(fig, "amount")


def params():
    df = table("params_push")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), sharey=True, layout="constrained")
    for ax, use in zip(axes, (True, False)):
        grid = df[df.use_params == use].pivot_table(
            index="mass", columns="friction", values="success"
        )
        picture = ax.imshow(grid, cmap=BLUES, vmin=0, vmax=1, origin="lower", aspect="auto")
        for i, row in enumerate(grid.to_numpy()):
            for j, v in enumerate(row):
                ax.text(
                    j,
                    i,
                    f"{100 * v:.0f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if v > 0.5 else INK,
                )
        masses, frictions = list(grid.index), list(grid.columns)
        inside = lambda values, low, high: [i for i, v in enumerate(values) if low <= v <= high]  # noqa: E731
        c, r = inside(frictions, *FRICTION_RANGE), inside(masses, *MASS_RANGE)
        ax.add_patch(
            plt.Rectangle((c[0] - 0.5, r[0] - 0.5), len(c), len(r), fill=False, ec=INK, lw=1.8)
        )
        ax.set_xticks(range(len(frictions)), frictions)
        ax.set_yticks(range(len(masses)), masses)
        ax.grid(False)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("friction")
        ax.set_title(
            "Policy that knows mass and friction" if use else "Policy that does not know them"
        )
    axes[0].set_ylabel("mass of the box [kg]")
    bar = fig.colorbar(picture, ax=axes, format=PERCENT, shrink=0.9)
    bar.outline.set_visible(False)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "params.png")
    plt.close(fig)
    print("saved", FIG_DIR / "params.png")


def noise():
    df = table("noise_walk")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9))
    names = {"walk": ("cloned", ORANGE), "walk_rl": ("after RL", BLUE)}
    for key, (name, colour) in names.items():
        d = df[df.model == key]
        if d.empty:
            continue
        axes[0].plot(d["sigma"], d["ten_cells"], color=colour, label=name, **DOT)
        axes[1].plot(d["sigma"], d["seconds"], color=colour, label=name, **DOT)
    axes[0].set_title("Ten cells in a row without a failure")
    axes[0].yaxis.set_major_formatter(PERCENT)
    axes[0].set_ylim(-0.04, 1.04)
    axes[1].set_title("Seconds for one walk of 0.5 to 1 m")
    axes[1].set_ylim(0)
    for ax in axes:
        ax.set_xlabel("noise of the policy, sigma [Nm]")
    axes[0].legend(loc="center left")
    save(fig, "noise")


def reinforcement():
    runs = {
        "walk_rl": ("from the cloned policy", BLUE),
        "walk_scratch": ("from random weights", GRAY),
    }
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    for key, (name, colour) in runs.items():
        h = table(f"rl_history_{key}")
        if h is not None:
            ax.plot(h["steps"] / 1e6, h["reached"], color=colour, label=name)
    ax.set_ylim(0, 1.04)
    ax.yaxis.set_major_formatter(PERCENT)
    ax.set_xlabel("steps in the simulator [millions]")
    ax.set_title("Targets reached during reinforcement learning")
    ax.legend(loc="lower right")
    save(fig, "reinforcement")


class Track:
    """Notes where robot and boxes are at every step, in place of a camera."""

    def __init__(self, boxes=()):
        self.robot, self.boxes = [], {b: [] for b in boxes}

    def say(self, words):
        pass

    def shoot(self, world):
        self.robot.append(world.xy())
        for name, way in self.boxes.items():
            way.append(world.xy(name))


def paths():
    """The four problems with the ways of robot and boxes, seen from above."""
    names = ["sokoban_reference", "sokoban_corridor", "maze_reference", "maze_large"]
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.2))
    for ax, name in zip(axes.flat, names):
        problem = read_problem(PLANS_DIR / f"{name}.txt")
        track = Track([f"box{i + 1}" for i in range(len(problem.boxes))])
        result = execute(problem, load_policy(problem), np.random.default_rng([0, 0]), track)
        rows, cols = problem.shape
        # map coordinates: column to the right, row downwards
        on_map = lambda way: (
            problem.start[1] - np.array(way)[:, 1],
            problem.start[0] - np.array(way)[:, 0],
        )  # noqa: E731, E501
        for r, c in problem.walls:
            ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#8d959e", lw=0))
        for r, c in problem.targets + ([problem.goal] if problem.goal else []):
            ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#cdeccd", lw=0))
        ax.plot(*on_map(track.robot), color=BLUE, lw=1.6, label="robot")
        for i, way in enumerate(track.boxes.values()):
            ax.plot(*on_map(way), color=ORANGE, lw=3, label="boxes" if i == 0 else None)
        ax.plot(problem.start[1], problem.start[0], color=BLUE, **DOT)
        ax.set_xticks(np.arange(cols + 1) - 0.5, [])
        ax.set_yticks(np.arange(rows + 1) - 0.5, [])
        ax.set_xlim(-0.5, cols - 0.5)
        ax.set_ylim(rows - 0.5, -0.5)
        ax.set_aspect("equal")
        ax.spines[:].set_visible(False)
        title = name.replace("_", ", ").capitalize()
        ax.set_title(f"{title}: {len(problem.plan)} actions, {result['seconds']:.0f} s")
    axes[0, 0].legend(loc="lower left", bbox_to_anchor=(0.0, -0.17), ncols=2)
    save(fig, "paths")


def strips():
    """Pictures of a push and of a walk at regular times, side by side."""

    class Pictures:
        def __init__(self, view):
            self.view, self.frames = view, []

        def shoot(self, world):
            self.frames.append((world.time, self.view.draw(world)))

    def draw(name, pictures, n=5):
        chosen = [
            pictures.frames[i]
            for i in np.linspace(0, len(pictures.frames) - 1, n).round().astype(int)
        ]
        fig, axes = plt.subplots(1, n, figsize=(7.6, 1.45))
        for ax, (time, frame) in zip(axes, chosen):
            ax.imshow(frame)
            ax.axis("off")
            ax.set_title(f"{time:.1f} s", fontsize=8, loc="center", color=SOFT)
        fig.subplots_adjust(0, 0, 1, 0.9, wspace=0.03)
        fig.savefig(FIG_DIR / f"{name}.png")
        plt.close(fig)
        print("saved", FIG_DIR / f"{name}.png")

    film = Pictures(View(360, 300, camera((0.85, 0), 2.9, azimuth=60, elevation=-32)))
    bodies = [box("box1", 1, 0.03, 2.0, 0.3, 0.05), box_target("target1", 2, 0)]
    world = World(build("diffdrive", bodies, ["box1"]), "diffdrive", -0.1, film)
    run(world, Push(MLP.load(MODELS_DIR / "push.pt").act, "box1", (2, 0)), 10)
    draw("strip_push", film)

    film = Pictures(View(360, 300, camera((0.45, 0), 1.6, elevation=-45)))
    world = World(build("ant", [tile("target", 1, 0, 0.1)]), "ant", 2.0, film)
    run(world, Walk(MLP.load(MODELS_DIR / "walk.pt").act, (1, 0)), 10)
    draw("strip_walk", film)

    # how every recorded walk begins, and how it ends
    close = View(480, 330, camera((0, 0), 0.62, azimuth=70, elevation=-12))
    pose = {}
    for name, seconds in (("start", 0.0), ("arrival", 10.0)):
        world = World(build("ant"), "ant", 0.6)
        if seconds:
            run(world, Walk(MLP.load(MODELS_DIR / "walk.pt").act, (0.7, 0)), seconds)
        close.cam.lookat[:] = [*world.xy(), 0.05]
        close.renderer = None
        pose[name] = close.draw(world)
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.3))
    for ax, (name, words) in zip(
        axes, (("start", "Start of every recorded walk"), ("arrival", "Where a walk ends"))
    ):
        ax.imshow(pose[name])
        ax.axis("off")
        ax.set_title(words, fontsize=9)
    save(fig, "postures")


def main():
    expert()
    if (OUT_DIR / "data_check.json").exists():
        replay()
    for draw, needed in (
        (families, "families_walk"),
        (curves, "curve_walk"),
        (amount, "amount_walk"),
        (params, "params_push"),
        (noise, "noise_walk"),
        (reinforcement, "rl_history_walk_rl"),
    ):
        if table(needed) is not None:
            draw()
    if (MODELS_DIR / "walk.pt").exists():
        paths()
        strips()


if __name__ == "__main__":
    main()

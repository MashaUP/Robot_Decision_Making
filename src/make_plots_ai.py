"""Figures of the AI report from the tables in results/ -> results/figures/

python src/make_plots_ai.py
"""

import numpy as np

from config import FIG_DIR, OUT_DIR
from executive import MazeMind, Token, supervise
from gen_maze import as_problem, gen_maze
from make_plots import BLUE, DOT, GRAY, GREEN, INK, ORANGE, PERCENT, plt, save, table
from search import search

CONFIGURATION = {
    "optimal": (BLUE, "A* with LM-cut"),
    "blind": (GRAY, "A* without heuristic"),
    "satisficing": (ORANGE, "LAMA-first"),
}
KEYS = ["size", "scenario", "boxes", "seed"]
ALGORITHM = {"astar": (BLUE, "A*"), "uniform": (GRAY, "uniform cost"), "greedy": (ORANGE, "greedy")}


def classes(df):
    """The kinds of problems, from the smallest to the largest, and their names."""
    keys = df[["size", "scenario", "boxes"]].drop_duplicates()
    keys = list(keys.sort_values(["size", "boxes", "scenario"]).itertuples(index=False, name=None))
    return keys, [f"{b} box{'es' if b > 1 else ''}, sc. {s}" for _, s, b in keys]


def planners():
    """Expanded states and time against the size of the problem."""
    df = table("planners")
    keys, names = classes(df)
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.4), sharex=True, sharey="row")
    for col, model in enumerate("ab"):
        for row, (value, words) in enumerate(
            (("expanded", "expanded states"), ("seconds", "time [s]"))
        ):
            ax = axes[row, col]
            for shift, (name, (colour, label)) in zip((-0.25, 0, 0.25), CONFIGURATION.items()):
                d = df[(df.model == model) & (df.configuration == name) & (df.outcome == "solved")]
                for i, key in enumerate(keys):
                    v = d[(d["size"] == key[0]) & (d.scenario == key[1]) & (d.boxes == key[2])][
                        value
                    ]
                    if len(v) == 0:
                        continue
                    ax.plot([i + shift] * 2, [v.min(), v.max()], color=colour, lw=1.2, alpha=0.5)
                    ax.plot(
                        i + shift,
                        v.median(),
                        color=colour,
                        ls="",
                        label=label if i == 0 else None,
                        **DOT,
                    )
            ax.set_yscale("log")
            ax.grid(axis="x", visible=False)
            for i in range(1, len(keys)):
                if keys[i][0] != keys[i - 1][0]:
                    ax.axvline(i - 0.5, color="#d0d0d0", lw=1)
            if col == 0:
                ax.set_ylabel(words)
            if row == 0:
                ax.set_title(f"Action model {model.upper()}")
                for size in sorted({k[0] for k in keys}):
                    where = [i for i, k in enumerate(keys) if k[0] == size]
                    ax.text(
                        np.mean(where),
                        0.98,
                        f"{size}x{size}",
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        va="top",
                        fontsize=8,
                    )
            else:
                ax.set_xticks(range(len(keys)), names, rotation=60, ha="right", fontsize=7.5)
    axes[0, 0].legend(loc="upper left", bbox_to_anchor=(0, 0.92), fontsize=8)
    save(fig, "ai_planners")


def optimum(df, model):
    """The optimal cost of every problem that one of the two optimal configurations solved."""
    d = df[
        (df.model == model) & df.configuration.isin(["optimal", "blind"]) & (df.outcome == "solved")
    ]
    return d.drop_duplicates(KEYS).set_index(KEYS)


def turns():
    """How much longer than the optimum of model B are the optimal plans of model A with turns."""
    df = table("planners")
    best = optimum(df, "b")["cost"]
    given = (optimum(df, "a")["cost_with_turns"] - best).dropna()
    first = df[(df.configuration == "moves first") & (df.outcome == "solved")].set_index(KEYS)[
        "cost"
    ]
    chosen = (first - best).dropna()
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    values = np.arange(0, given.max() + 1)
    for shift, extra, colour, label in (
        (-0.2, given, BLUE, f"the plan that the planner gives ({len(given)} problems)"),
        (0.2, chosen, GREEN, f"the best of the optimal plans of A ({len(chosen)} problems)"),
    ):
        ax.bar(
            values + shift,
            [(extra == v).mean() for v in values],
            width=0.38,
            color=colour,
            label=label,
        )
    ax.set_xticks(values, [f"{v:.0f}" for v in values])
    ax.yaxis.set_major_formatter(PERCENT)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("actions more than the optimal plan of model B")
    ax.set_title("Optimal plans of model A, with the turns added")
    ax.legend()
    save(fig, "ai_turns")


def searches():
    df = table("search")
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9))
    mean = df.groupby(["algorithm", "rows", "cols"]).mean(numeric_only=True).reset_index()
    best = mean[mean.algorithm == "astar"].set_index(["rows", "cols"])["cost"]
    for name, (colour, label) in ALGORITHM.items():
        d = mean[mean.algorithm == name].sort_values("free")
        ratio = d.set_index(["rows", "cols"])["cost"] / best
        style = {**DOT, "color": colour, "label": label, "zorder": 1 if name == "uniform" else 2}
        axes[0].plot(d["free"], d["expanded"], **style)
        axes[1].plot(d["free"], d["ms"], **style)
        axes[2].plot(d["free"], [ratio[(r, c)] for r, c in zip(d["rows"], d["cols"])], **style)
    for ax, title in zip(axes, ("Expanded nodes", "Time [ms]", "Length / shortest")):
        ax.set_xscale("log")
        ax.set_title(title)
        ax.set_xlabel("free cells")
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    axes[2].set_ylim(0.95, None)
    axes[0].legend(fontsize=8)
    save(fig, "ai_search")


def unknown():
    df = table("execution_unknown")
    d = df[~df.simulated]
    sizes = list(d[["rows", "cols"]].drop_duplicates().itertuples(index=False, name=None))
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    for i, (r, c) in enumerate(sizes):
        v = d[(d["rows"] == r) & (d["cols"] == c)]["ratio"]
        ax.plot([i] * 2, [v.min(), v.max()], color=BLUE, lw=1.2, alpha=0.5)
        ax.plot(i, v.median(), color=BLUE, **DOT)
    ax.axhline(1, color="#666666", lw=1.5, ls=(0, (6, 4)))
    ax.text(-0.2, 0.9, "shortest path in the known maze", ha="left", va="top", fontsize=8)
    ax.set_xticks(range(len(sizes)), [f"{r}x{c}" for r, c in sizes])
    ax.set_ylim(0, None)
    ax.grid(axis="x", visible=False)
    ax.set_title("Distance walked in an unknown maze / shortest path (median and range)")
    save(fig, "ai_unknown")


def exploration(rows=12, cols=16, seed=1):
    """An unknown maze: what the robot believed at three moments."""
    problem = as_problem(*gen_maze(rows, cols, seed))
    mind, robot, moments = MazeMind(problem, unknown=True), Token(problem), []

    def remember(robot):
        mind.look(robot.state(), None)
        moments.append((robot.now[0], [list(r) for r in mind.grid]))

    remember(robot)
    supervise(robot, problem, mind, 10_000, disturb=remember)
    way = [m[0] for m in moments]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.4))
    for ax, i in zip(axes, (len(way) // 6, len(way) // 2, len(way) - 1)):
        for r in range(rows):
            for c in range(cols):
                if mind.real[r][c]:
                    seen = moments[i][1][r][c]
                    ax.add_patch(
                        plt.Rectangle(
                            (c - 0.5, r - 0.5), 1, 1, color="#5d6670" if seen else "#e6e8ea", lw=0
                        )
                    )
        plan = search(moments[i][1], way[i], problem.goal).cells
        ax.plot([p[1] for p in plan], [p[0] for p in plan], color=ORANGE, lw=1.5, ls=(0, (2, 1.5)))
        ax.plot([p[1] for p in way[: i + 1]], [p[0] for p in way[: i + 1]], color=BLUE, lw=1.8)
        ax.plot(way[i][1], way[i][0], color=BLUE, **DOT)
        ax.plot(problem.goal[1], problem.goal[0], color=GREEN, marker="s", markersize=6)
        ax.set_xlim(-0.5, cols - 0.5)
        ax.set_ylim(rows - 0.5, -0.5)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"after {i} steps", loc="center", fontsize=9, color=INK)
    save(fig, "ai_exploration")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for draw, needed in (
        (planners, "planners"),
        (turns, "planners"),
        (searches, "search"),
        (unknown, "execution_unknown"),
    ):
        if (OUT_DIR / f"{needed}.csv").exists():
            draw()
    exploration()


if __name__ == "__main__":
    main()

"""A*, uniform-cost and greedy search on random mazes.

python src/compare_search.py

It writes results/search.csv, on mazes of growing size, and results/search_loops.csv, on mazes of
the same size with more and more openings.
"""

import argparse
import time

import numpy as np

from common import write_csv
from config import OUT_DIR
from gen_maze import gen_maze
from search import PRIORITY, manhattan, search

SIZES = [(8, 8), (9, 12), (12, 16), (25, 25), (50, 50), (100, 100), (200, 200)]
LOOPS = [0.0, 0.15, 0.5, 1.0]


def compare(size, loops, seeds, repeat):
    """The three algorithms on the same mazes. A time is the best of `repeat` runs."""
    rows = []
    for seed in range(seeds):
        grid, start, goal = gen_maze(*size, seed, loops)
        blocks = grid.tolist()
        maze = {"rows": size[0], "cols": size[1], "loops": loops, "seed": seed}
        maze |= {"free": int((grid == 0).sum()), "manhattan": manhattan(start, goal)}
        for algorithm in PRIORITY:
            times = []
            for _ in range(repeat):
                before = time.perf_counter()
                result = search(blocks, start, goal, algorithm)
                times.append(time.perf_counter() - before)
            row = {**maze, "algorithm": algorithm, "cost": result.cost}
            rows.append(row | {"expanded": result.expanded, "ms": 1000 * min(times)})
    for algorithm in PRIORITY:
        mine = [r for r in rows if r["algorithm"] == algorithm]
        cost, expanded, ms = (np.mean([r[k] for r in mine]) for k in ("cost", "expanded", "ms"))
        print(
            f"{size[0]}x{size[1]}, loops {loops}: {algorithm:8s} cost {cost:7.1f}  "
            f"expanded {expanded:8.1f}  {ms:8.3f} ms",
            flush=True,
        )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--repeat", type=int, default=5)
    a = p.parse_args()
    rows = [r for size in SIZES for r in compare(size, 0.15, a.seeds, a.repeat)]
    write_csv(OUT_DIR / "search.csv", rows)
    rows = [r for loops in LOOPS for r in compare((100, 100), loops, a.seeds, a.repeat)]
    write_csv(OUT_DIR / "search_loops.csv", rows)


if __name__ == "__main__":
    main()

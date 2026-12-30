"""Random mazes made of blocks, as in OGBench: 1 is a wall, 0 is free, with walls all around.

python src/gen_maze.py --rows 9 --cols 12 --seed 3

1. A maze without loops is carved from the start: a wall becomes a cell only if it touches
   exactly one free cell, so every free cell is connected to the start.
2. Then some walls that divide two free cells are opened. Each one closes a loop, so that
   between two cells there may be ways of different length.
The goal is the free cell that is farthest from the start.
"""

import argparse

import numpy as np

from plans import WAYS, Problem
from search import distances

STEPS = list(WAYS.values())


def gen_maze(rows, cols, seed, loops=0.15):
    """Returns the grid of blocks, the start cell and the goal cell.

    `loops` is the share of the walls between two opposite free cells that is opened.
    """
    if min(rows, cols) < 5:
        raise ValueError("a maze needs at least 5x5 blocks")
    rng = np.random.default_rng([rows, cols, seed])
    grid = np.ones((rows, cols), dtype=int)
    start = (1, 1)
    grid[start] = 0

    def inside(cell):
        return 0 < cell[0] < rows - 1 and 0 < cell[1] < cols - 1

    def around(cell):
        return [(cell[0] + dr, cell[1] + dc) for dr, dc in STEPS]

    path = [start]  # depth first: go on from the last cell, go back when there is no way
    while path:
        ways = [
            c for c in around(path[-1])
            if inside(c) and grid[c] and sum(grid[n] == 0 for n in around(c)) == 1
        ]  # fmt: skip
        if not ways:
            path.pop()
            continue
        cell = ways[rng.integers(len(ways))]
        grid[cell] = 0
        path.append(cell)

    doors = [
        (r, c)
        for r in range(1, rows - 1)
        for c in range(1, cols - 1)
        if grid[r, c]
        and (
            (grid[r - 1, c] == grid[r + 1, c] == 0 and grid[r, c - 1] == grid[r, c + 1] == 1)
            or (grid[r, c - 1] == grid[r, c + 1] == 0 and grid[r - 1, c] == grid[r + 1, c] == 1)
        )
    ]
    n = max(1, round(loops * len(doors))) if doors else 0
    for i in rng.permutation(len(doors))[:n]:
        grid[doors[i]] = 0

    far = distances(grid, start)
    goal = max(far, key=lambda cell: (far[cell], cell))
    return grid, start, goal


def as_problem(grid, start, goal, plan=()):
    rows = [["#" if block else "." for block in row] for row in grid]
    rows[start[0]][start[1]] = "S"
    rows[goal[0]][goal[1]] = "G"
    return Problem(["".join(row) for row in rows], list(plan))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rows", type=int, default=9)
    p.add_argument("--cols", type=int, default=9)
    p.add_argument("--loops", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    grid, start, goal = gen_maze(a.rows, a.cols, a.seed, a.loops)
    print("\n".join(as_problem(grid, start, goal).grid))
    print(f"start {start}, goal {goal}, {int((grid == 0).sum())} free cells")


if __name__ == "__main__":
    main()

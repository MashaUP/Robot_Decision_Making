"""Random Sokoban problems that surely have a solution.

python src/gen_sokoban.py --size 10 --scenario 3 --boxes 3 --seed 7 --out my_problem
python src/gen_sokoban.py --layout plans/sokoban_reference.txt --out reference

It writes the layout for the simulator (.txt) and the PDDL problems of the two action models.

A problem is made by playing backwards. The game starts from its end, with the boxes on their
targets, and the robot pulls them away. Pulling is pushing seen in reverse and the robot can
always walk back, so the same moves in the opposite order are a solution.
"""

import argparse
from pathlib import Path

import numpy as np

from pddl import write_problem
from plans import WAYS, Problem, reachable, read_problem

SCENARIOS = {
    1: "one box, one target",
    2: "several boxes, one target that removes them",
    3: "as many boxes as targets",
}


def random_walls(rows, cols, share, rng):
    """A map with some walls, whose free cells are all connected."""
    while True:
        grid = np.where(rng.random((rows, cols)) < share, "#", ".")
        free = list(zip(*np.nonzero(grid == ".")))
        if not free:
            continue
        cells = [(int(r), int(c)) for r, c in free]
        if len(reachable(["".join(row) for row in grid], cells[0], ())) == len(cells):
            return ["".join(row) for row in grid], cells


def pulls(grid, robot_cells, boxes):
    """Every way to pull a box: (box, its new cell, cell where the robot ends)."""
    rows, cols = len(grid), len(grid[0])
    free = lambda p: 0 <= p[0] < rows and 0 <= p[1] < cols and grid[p[0]][p[1]] != "#"  # noqa: E731
    for r, c in sorted(boxes):
        for dr, dc in WAYS.values():
            near, far = (r - dr, c - dc), (r - 2 * dr, c - 2 * dc)
            if near in robot_cells and free(far) and far not in boxes:
                yield (r, c), near, far


def play_backwards(grid, cells, targets, sink, n_boxes, moves, rng):
    """Boxes and robot after `moves` random pulls, or None if the game got stuck."""
    others = [c for c in cells if c not in targets]
    boxes = set() if sink else set(targets)
    robot = others[rng.integers(len(others))]
    waiting = n_boxes if sink else 0  # boxes still to come back out of the hole
    for i in range(moves):
        if waiting and i % max(1, moves // (n_boxes + 1)) == 0 and targets[0] not in boxes:
            boxes.add(targets[0])
            waiting -= 1
        around = reachable(grid, robot, boxes)
        options = list(pulls(grid, around, boxes))
        in_hole = [o for o in options if sink and o[0] == targets[0]]
        options = in_hole or options  # nothing may stay in the hole
        if not options:
            return None
        old, new, robot = options[rng.integers(len(options))]
        boxes.remove(old)
        boxes.add(new)
    if waiting or boxes & set(targets):
        return None
    around = sorted(reachable(grid, robot, boxes) - set(targets))
    return boxes, around[rng.integers(len(around))]


def generate(size, scenario, n_boxes, seed, walls=0.15, moves=None):
    """A solvable problem. The same arguments always give the same one."""
    if scenario == 1 and n_boxes != 1:
        raise ValueError("scenario 1 has one box")
    rows, cols = size if isinstance(size, tuple) else (size, size)
    rng = np.random.default_rng([rows, cols, scenario, n_boxes, seed])
    moves = moves or n_boxes * max(rows, cols)
    for _ in range(10_000):
        grid, cells = random_walls(rows, cols, walls, rng)
        n_targets = n_boxes if scenario == 3 else 1
        if len(cells) < n_boxes + n_targets + 2:
            continue
        pick = rng.choice(len(cells), n_targets, replace=False)
        targets = [cells[i] for i in pick]
        end = play_backwards(grid, cells, targets, scenario == 2, n_boxes, moves, rng)
        if end is None:
            continue
        boxes, robot = end
        text = [list(row) for row in grid]
        for r, c in targets:
            text[r][c] = "O" if scenario == 2 else "T"
        for r, c in boxes:
            text[r][c] = "B"
        text[robot[0]][robot[1]] = "S"
        facing = "nesw"[rng.integers(4)]
        return Problem(["".join(row) for row in text], [], facing)
    raise RuntimeError("no problem found: too many boxes or walls for this size")


def write_layout(problem, comment=""):
    lines = [f"# {comment}"] if comment else []
    lines += ["map", *problem.grid, "", "facing", problem.facing, "", "plan", *problem.plan, ""]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--size", type=int, default=5, help="cells per side")
    p.add_argument("--scenario", type=int, choices=SCENARIOS, default=3)
    p.add_argument("--boxes", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--layout", type=Path, default=None, help="a file of plans/, not a random problem"
    )
    p.add_argument("--out", type=Path, default=None, help="path without extension")
    a = p.parse_args()
    if a.layout:
        problem, title = read_problem(a.layout), a.layout.stem
    else:
        boxes = a.boxes or (1 if a.scenario == 1 else 2)
        problem = generate(a.size, a.scenario, boxes, a.seed)
        many = f"{boxes} box{'es' if boxes > 1 else ''}"
        title = f"{a.size}x{a.size}, scenario {a.scenario} ({SCENARIOS[a.scenario]}), {many}, seed {a.seed}"  # fmt: skip
    print(write_layout(problem, title))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.with_suffix(".txt").write_text(write_layout(problem, title), encoding="utf-8")
        for model in "ab":
            path = a.out.with_name(f"{a.out.name}_{model}.pddl")
            path.write_text(write_problem(problem, model), encoding="utf-8")
        print(f"saved {a.out}.txt, {a.out}_a.pddl, {a.out}_b.pddl")


if __name__ == "__main__":
    main()

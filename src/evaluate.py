"""The policies at work in the simulator: how many pushes and how many walks end well."""

import numpy as np

from config import CELL, CONTROL_DT, TIME_LIMIT
from push_env import PushSim
from walk_env import WalkSim

STEPS = round(TIME_LIMIT / CONTROL_DT)


def push_trials(policy, n=500, seed=0, mass=None, friction=None, told=None):
    """One push per robot, from starts as in the data set.

    A push succeeds if within 10 s the box is within 3 cm of the target and box and robot have
    stopped. `told` = (mass, friction) given to the policy in place of the true ones.
    """
    env = PushSim(n)
    f = env.reset(np.random.default_rng(seed), mass, friction)
    ok, steps, error = np.zeros(n, bool), np.full(n, STEPS), env.error
    for t in range(STEPS):
        if told is not None:
            f = f.copy()
            f[:, 4:6] = told
        f = env.step(policy(f))
        error = np.where(ok, error, env.error)
        steps[env.done & ~ok] = t + 1
        ok |= env.done
        if ok.all():
            break
    return {
        "ok": ok,
        "error": error,
        "seconds": steps * CONTROL_DT,
        "mass": env.mass,
        "friction": env.friction,
    }


def walk_trials(policy, n=500, seed=0, distance=(0.5, 1.0), encode=None):
    """One walk per ant, to a target in any direction, from starts as in the data set.

    A walk succeeds if within 10 s the torso is within 5 cm of the target and has stopped.
    """
    rng = np.random.default_rng(seed)
    env = WalkSim(n)
    env.reset(rng)
    angle, far = rng.uniform(-np.pi, np.pi, n), rng.uniform(*distance, n)
    env.target[:] = np.stack([far * np.cos(angle), far * np.sin(angle)], axis=1)
    encode = encode or (lambda e: e.features())  # another way to read the state
    ok, fell, steps = np.zeros(n, bool), np.zeros(n, bool), np.full(n, STEPS)
    error = env.distance
    for t in range(STEPS):
        env.step(policy(encode(env)))
        error = np.where(ok, error, env.distance)
        steps[env.done & ~ok] = t + 1
        ok |= env.done & ~fell
        fell |= env.fallen & ~ok
        if (ok | fell).all():
            break
    return {"ok": ok, "error": error, "seconds": steps * CONTROL_DT, "fell": fell, "distance": far}


def route_trials(policy, n=200, seed=0, cells=10, encode=None):
    """`cells` walks of one cell in a row, each to the north, south, east or west."""
    encode = encode or (lambda e: e.features())
    rng = np.random.default_rng(seed)
    env = WalkSim(n)
    env.reset(rng)
    ways = np.array([[CELL, 0], [0, CELL], [-CELL, 0], [0, -CELL]])
    centre = np.zeros((n, 2))  # where the ant should be, so that errors do not add up
    centre += ways[rng.integers(4, size=n)]
    env.target[:] = centre
    count, clock, on = np.zeros(n, int), np.zeros(n, int), np.ones(n, bool)
    f = encode(env)
    while on.any():
        a = policy(f)
        a[~on] = 0
        env.step(a)
        clock[on] += 1
        there = on & env.done
        count[there] += 1
        clock[there] = 0
        centre[there] += ways[rng.integers(4, size=there.sum())]
        env.target[:] = centre
        on &= (count < cells) & (clock < STEPS) & ~env.fallen
        f = encode(env)
    return {"count": count, "cells": cells}


def wilson(successes, n, z=1.96):
    """95% confidence interval of a success rate."""
    p, d = successes / n, 1 + z * z / n
    centre, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((centre - half) / d), float((centre + half) / d)


def summary(trials):
    ok = trials["ok"]
    low, high = wilson(ok.sum(), len(ok))
    return {
        "success": float(ok.mean()),
        "ci_low": low,
        "ci_high": high,
        "seconds": float(trials["seconds"][ok].mean()) if ok.any() else float("nan"),
        "error_cm": float(100 * trials["error"].mean()),
    }


def trials(task, policy, n, seed, **options):
    return (push_trials if task == "push" else walk_trials)(policy, n, seed, **options)

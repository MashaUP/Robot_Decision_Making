"""The two data sets of the course: loading, checks and split."""

from pathlib import Path

import numpy as np

from config import ACTIONS, DATASETS, FEATURES, SEED


def load_dataset(task, path=None):
    """All the arrays of the .npz, after checking that rows and columns are the expected ones."""
    path = Path(path or DATASETS[task])
    if not path.exists():
        raise SystemExit(f"{path} not found. See data/README.md for where to get it.")
    with np.load(path) as f:
        data = {k: f[k] for k in f.files}
    missing = [k for k in ("observations", "actions", "episode") if k not in data]
    if missing:
        raise SystemExit(f"{path}: missing {missing}, found {sorted(data)}")
    n = len(data["episode"])
    for key, names in (("observations", FEATURES[task]), ("actions", ACTIONS[task])):
        if data[key].shape != (n, len(names)):
            raise SystemExit(f"{path}: {key} is {data[key].shape}, expected {(n, len(names))}")
        if not np.isfinite(data[key]).all():
            raise SystemExit(f"{path}: {key} has missing or infinite values")
    return data


def split_episodes(data, seed=SEED, parts=(0.8, 0.1, 0.1)):
    """Rows of train, validation and test, split by whole episodes.

    Neighbouring steps are almost copies of each other: a split by rows would put near copies of
    the training data in the test set.
    """
    ids = np.random.default_rng(seed).permutation(np.unique(data["episode"]))
    a = round(parts[0] * len(ids))
    b = a + round(parts[1] * len(ids))
    return [np.flatnonzero(np.isin(data["episode"], part)) for part in (ids[:a], ids[a:b], ids[b:])]


def some_episodes(data, rows, n, seed=SEED):
    """The rows of only n of the episodes, to train on less data."""
    ids = np.random.default_rng(seed).permutation(np.unique(data["episode"][rows]))[:n]
    return rows[np.isin(data["episode"][rows], ids)]

"""Data, split, models."""

import numpy as np
import pytest

from config import ACTION_LIMIT, ACTIONS, FEATURES
from datasets import load_dataset, some_episodes, split_episodes
from evaluate import wilson
from models import MLP, errors, make_model, prepare


def made_up(task, episodes=30, steps=20, seed=0):
    """Random states with actions that are a known function of them."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(episodes * steps, len(FEATURES[task]))).astype(np.float32)
    mix = rng.normal(size=(x.shape[1], len(ACTIONS[task])))
    y = 0.8 * ACTION_LIMIT[task] * np.tanh(x @ mix)
    return {
        "observations": x,
        "actions": y.astype(np.float32),
        "episode": np.repeat(np.arange(episodes), steps),
    }


def test_no_episode_in_two_parts():
    data = made_up("push")
    parts = split_episodes(data)
    assert sum(map(len, parts)) == len(data["episode"])
    ids = [set(data["episode"][p]) for p in parts]
    assert [len(i) for i in ids] == [24, 3, 3]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert len(set(data["episode"][some_episodes(data, parts[0], 5)])) == 5


def test_wrong_files_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        load_dataset("push", tmp_path / "none.npz")
    data = made_up("push")
    np.savez(tmp_path / "ok.npz", **data)
    assert load_dataset("push", tmp_path / "ok.npz")["actions"].shape == (600, 2)
    with pytest.raises(SystemExit, match="expected"):
        load_dataset("walk", tmp_path / "ok.npz")
    data["actions"][3, 1] = np.nan
    np.savez(tmp_path / "bad.npz", **data)
    with pytest.raises(SystemExit, match="missing or infinite"):
        load_dataset("push", tmp_path / "bad.npz")


def test_inputs_of_the_push():
    f = np.array([[2.0, np.pi / 2, 1.0, np.pi, 1.5, 0.2]])
    assert np.allclose(prepare("push", f, "xy"), [[0, 2, -1, 0, 1.5, 0.2]], atol=1e-6)
    assert prepare("push", f, use_params=False).shape == (1, 4)


@pytest.mark.parametrize("task", ["push", "walk"])
def test_every_model_learns(task):
    data = made_up(task, episodes=100)
    train, val, test = split_episodes(data)
    x, y = data["observations"], data["actions"]
    for kind, options in (("linear", {}), ("poly", {}), ("knn", {}), ("mlp", {"epochs": 15})):
        model = make_model(task, kind, **options).fit(x[train], y[train], x[val], y[val])
        assert np.abs(model.predict(x[test])).max() <= ACTION_LIMIT[task] + 1e-6
        assert errors(model, x[test], y[test])["r2"] > 0.1, kind


def test_saved_policy_is_the_same(tmp_path):
    data = made_up("walk")
    x, y = data["observations"], data["actions"]
    model = MLP("walk", hidden=(16,), epochs=2, sigma=0.15).fit(x, y, x, y)
    model.save(tmp_path / "m.pt")
    again = MLP.load(tmp_path / "m.pt")
    assert np.array_equal(model.predict(x), again.predict(x))
    # act() draws around the mean, with the noise it was saved with
    noise = again.act(x) - again.predict(x)
    assert 0.12 < noise.std() < 0.18
    still = MLP.load(tmp_path / "m.pt", sigma=0.0)
    assert np.array_equal(still.act(x), still.predict(x))


def test_confidence_interval():
    low, high = wilson(97, 100)
    assert (round(low, 3), round(high, 3)) == (0.915, 0.990)  # by hand
    assert wilson(0, 10)[0] == pytest.approx(0, abs=1e-12)

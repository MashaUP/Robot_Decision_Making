"""Regression models from features to actions, all with the same interface.

fit(x, y, x_val, y_val) learns from the raw features of the data set, predict(x) returns actions.
"""

import copy
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from torch import nn

from config import ACTION_LIMIT
from symmetry import random_symmetry


def prepare(task, f, inputs="raw", use_params=True):
    """From the fields of the data set to the inputs of a regressor.

    Only the push has a choice: "raw" keeps distances and angles, "xy" turns them into the
    positions of box and target seen from the robot. `use_params` leaves mass and friction in.
    """
    f = np.asarray(f, dtype=np.float32)
    if task != "push":
        return f
    if inputs == "xy":
        place = [f[:, i] * g(f[:, i + 1]) for i in (0, 2) for g in (np.cos, np.sin)]
        f = np.stack([*place, f[:, 4], f[:, 5]], axis=1)
    return f if use_params else f[:, :4]


class SkModel:
    """A scikit-learn regressor behind the common interface."""

    def __init__(self, task, kind, inputs="raw", use_params=True, alpha=1.0, degree=2, k=8):
        self.task, self.options = task, {"inputs": inputs, "use_params": use_params}
        steps = {
            "linear": [Ridge(alpha)],
            "poly": [
                PolynomialFeatures(degree, include_bias=False),
                StandardScaler(),
                Ridge(alpha),
            ],
            "knn": [KNeighborsRegressor(k, weights="distance")],
        }[kind]
        self.model = make_pipeline(StandardScaler(), *steps)

    def fit(self, x, y, x_val=None, y_val=None):
        self.model.fit(prepare(self.task, x, **self.options), y)
        return self

    def predict(self, x):
        y = self.model.predict(prepare(self.task, x, **self.options))
        return np.clip(y, -ACTION_LIMIT[self.task], ACTION_LIMIT[self.task])


class Net(nn.Module):
    """Standardised inputs, hidden layers, actions in their own units."""

    def __init__(self, n_in, n_out, hidden=(256, 256), activation="relu"):
        super().__init__()
        act = {"relu": nn.ReLU, "tanh": nn.Tanh, "elu": nn.ELU}[activation]
        sizes, layers = [n_in, *hidden], []
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [nn.Linear(a, b), act()]
        self.body = nn.Sequential(*layers, nn.Linear(sizes[-1], n_out))
        for name, size in (("x_mean", n_in), ("y_mean", n_out)):
            self.register_buffer(name, torch.zeros(size))
        for name, size in (("x_std", n_in), ("y_std", n_out)):
            self.register_buffer(name, torch.ones(size))

    def set_scale(self, x, y):
        self.x_mean, self.x_std = x.mean(0), x.std(0) + 1e-6
        self.y_mean, self.y_std = y.mean(0), y.std(0) + 1e-6

    def scaled(self, x):
        return self.body((x - self.x_mean) / self.x_std)

    def forward(self, x):
        return self.scaled(x) * self.y_std + self.y_mean


class MLP:
    """A neural network trained with Adam to imitate the expert.

    The squared error is the negative log-likelihood of a Gaussian whose mean is the network, so
    the trained model is a stochastic policy pi(a | s) = N(network(s), sigma^2). predict() gives
    the mean, act() draws from the Gaussian.
    """

    def __init__(
        self,
        task,
        hidden=(256, 256),
        activation="relu",
        lr=1e-3,
        batch=512,
        epochs=40,
        weight_decay=0.0,
        loss="mse",
        augment=False,
        inputs="raw",
        use_params=True,
        sigma=0.0,
        seed=0,
        device=None,
    ):
        self.config = {k: v for k, v in locals().items() if k not in ("self", "device")}
        self.config["hidden"] = list(hidden)
        self.task, self.options = task, {"inputs": inputs, "use_params": use_params}
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net, self.history, self.rng = None, [], np.random.default_rng(seed)

    def _tensor(self, a):
        return torch.as_tensor(np.array(a), dtype=torch.float32, device=self.device)

    def _inputs(self, x):
        return self._tensor(prepare(self.task, x, **self.options))

    def _build(self, n_in, n_out):
        self.net = Net(n_in, n_out, self.config["hidden"], self.config["activation"])
        self.net.to(self.device)

    def fit(self, x, y, x_val, y_val):
        c = self.config
        torch.manual_seed(c["seed"])
        rng = np.random.default_rng(c["seed"])
        raw_x, raw_y = np.asarray(x), np.asarray(y)
        x, y, xv, yv = self._inputs(x), self._tensor(y), self._inputs(x_val), self._tensor(y_val)
        self._build(x.shape[1], y.shape[1])
        self.net.set_scale(x, y)
        optimiser = torch.optim.AdamW(
            self.net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"]
        )
        steps = c["epochs"] * -(-len(x) // c["batch"])
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
        error = {"mse": nn.MSELoss(), "l1": nn.L1Loss()}[c["loss"]]
        best, best_state, self.history = np.inf, None, []
        for epoch in range(1, c["epochs"] + 1):
            total = 0.0
            for idx in torch.randperm(len(x)).split(c["batch"]):
                xb, yb = x[idx], y[idx]
                if c["augment"]:
                    rows = idx.numpy()
                    f, a = random_symmetry(self.task, raw_x[rows], raw_y[rows], rng)
                    xb, yb = self._inputs(f), self._tensor(a)
                loss = error(self.net.scaled(xb), (yb - self.net.y_mean) / self.net.y_std)
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                schedule.step()
                total += loss.item() * len(idx)
            with torch.no_grad():
                val = float((((self.net(xv) - yv) / self.net.y_std) ** 2).mean())
            self.history.append({"epoch": epoch, "train": total / len(x), "val": val})
            if val < best:
                best, best_state = val, copy.deepcopy(self.net.state_dict())
        self.net.load_state_dict(best_state)
        return self

    def _clip(self, y):
        return np.clip(y, -ACTION_LIMIT[self.task], ACTION_LIMIT[self.task])

    @torch.no_grad()
    def predict(self, x):
        return self._clip(self.net(self._inputs(x)).cpu().numpy())

    def act(self, x):
        mean = self.predict(x)
        if not self.config["sigma"]:
            return mean
        return self._clip(mean + self.rng.normal(0, self.config["sigma"], mean.shape))

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": self.config, "state": self.net.state_dict()}, path)

    @classmethod
    def load(cls, path, device="cpu", **changes):
        saved = torch.load(path, map_location=device, weights_only=True)
        model = cls(**{**saved["config"], **changes}, device=device)
        state = saved["state"]
        model._build(len(state["x_mean"]), len(state["y_mean"]))
        model.net.load_state_dict(state)
        return model


def make_model(task, kind="mlp", **options):
    return MLP(task, **options) if kind == "mlp" else SkModel(task, kind, **options)


def errors(model, x, y):
    """nrmse: root mean squared error in units of the standard deviation of each action.
    mae: mean absolute error, rad/s or Nm. r2: 1 is perfect, 0 is always answering the mean."""
    residual = model.predict(x) - y
    share = ((residual / (y.std(0) + 1e-9)) ** 2).mean()
    return {
        "nrmse": float(np.sqrt(share)),
        "mae": float(np.abs(residual).mean()),
        "r2": float(1 - share),
    }

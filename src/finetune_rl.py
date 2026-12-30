"""Optional part of Task 2: the cloned walk goes on learning in the simulator (PPO).

The data set only has walks that start from the rest pose. Here every ant gets a new target as
soon as it reaches the last one, so the policy also learns to set off from wherever it stopped.

python src/finetune_rl.py                    # starts from models/walk.pt -> models/walk_rl.pt
python src/finetune_rl.py --from-scratch     # same budget, random weights -> models/walk_scratch.pt
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from common import save_json, set_seed, write_csv
from config import CONTROL_DT, MODELS_DIR, OUT_DIR, SEED, TIME_LIMIT
from models import MLP, Net
from walk_env import WalkSim


class EndlessWalk:
    """n ants that walk from target to target. A fall or a late arrival brings them back."""

    def __init__(self, n, rng):
        self.env, self.rng, self.n = WalkSim(n), rng, n
        self.limit = round(TIME_LIMIT / CONTROL_DT)
        self.clock = np.zeros(n, dtype=int)
        self._restart(np.arange(n))
        self.clock[:] = rng.integers(0, self.limit, n)  # so that they do not all end together

    def _new_target(self, which):
        k = len(which)
        angle, far = self.rng.uniform(-np.pi, np.pi, k), self.rng.uniform(0.5, 1.05, k)
        step = np.stack([far * np.cos(angle), far * np.sin(angle)], axis=1)
        self.env.target[which] = self.env.xy[which] + step
        self.clock[which] = 0

    def _restart(self, which):
        self.env.reset(self.rng, which)
        self._new_target(which)

    def step(self, action):
        env = self.env
        before = env.distance
        last = env.step(action)
        reached, fallen = env.done, env.fallen
        self.clock += 1
        late = (self.clock >= self.limit) & ~reached & ~fallen
        reward = (
            10 * (before - env.distance)  # ten points for each metre
            - 0.02  # and hurry up
            - 0.002 * (np.clip(action, -1, 1) ** 2).sum(axis=1)
            + 3.0 * reached
            - 5.0 * fallen
        )
        self._restart(np.flatnonzero(fallen | late))
        self._new_target(np.flatnonzero(reached & ~fallen))
        return env.features(), reward, fallen, late, last, reached


def tensor(a):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32)


def ppo(actor, args, log=None):
    """Proximal policy optimisation. `actor` (a Net) is the mean of a Gaussian policy."""
    rng = np.random.default_rng(args.seed)
    walk = EndlessWalk(args.envs, rng)
    critic = Net(actor.body[0].in_features, 1, (256, 256), "elu")
    critic.x_mean, critic.x_std = actor.x_mean.clone(), actor.x_std.clone()
    log_std = nn.Parameter(torch.full((8,), float(np.log(args.noise))))
    groups = [
        {"params": [*actor.parameters(), log_std], "lr": args.lr},
        {"params": critic.parameters(), "lr": args.lr_critic},
    ]
    optimiser = torch.optim.Adam(groups)
    n, horizon = args.envs, args.horizon
    iterations = max(1, int(args.steps) // (n * horizon))
    x, started = tensor(walk.env.features()), time.time()
    done, tried, history = 0, 0, []

    for it in range(1, iterations + 1):
        # 1. walk with the present policy
        obs, act = torch.zeros(horizon, n, x.shape[1]), torch.zeros(horizon, n, 8)
        logp, rew, val, after, cut = (torch.zeros(horizon, n) for _ in range(5))
        with torch.no_grad():
            for t in range(horizon):
                policy = torch.distributions.Normal(actor(x), log_std.exp())
                a = policy.sample()
                f, r, fallen, late, last, reached = walk.step(a.numpy())
                obs[t], act[t], logp[t], val[t] = x, a, policy.log_prob(a).sum(1), critic(x)[:, 0]
                rew[t], cut[t] = tensor(r), tensor(fallen | late | reached)
                # what comes next is worth critic(next state): nothing after a fall, the walk to
                # the new target after an arrival, the interrupted walk if time was over
                x = tensor(f)
                after[t] = torch.where(
                    torch.as_tensor(late), critic(tensor(last))[:, 0], critic(x)[:, 0]
                ) * tensor(~fallen)
                done += int(reached.sum())
                tried += int((reached | fallen | late).sum())

        # 2. how much better than expected was each action (GAE)
        better, tail = torch.zeros(horizon, n), torch.zeros(n)
        delta = rew + args.gamma * after - val
        for t in reversed(range(horizon)):
            tail = delta[t] + args.gamma * args.lam * (1 - cut[t]) * tail
            better[t] = tail
        ret = (better + val).flatten()
        better = ((better - better.mean()) / (better.std() + 1e-8)).flatten()
        obs, act, logp = obs.flatten(0, 1), act.flatten(0, 1), logp.flatten()

        # 3. make the good actions more likely, in small steps
        warm_up = it <= args.warm_up  # at first only the critic learns
        for _ in range(args.epochs):
            for idx in torch.randperm(len(obs)).split(args.batch):
                loss = nn.functional.mse_loss(critic(obs[idx])[:, 0], ret[idx])
                if not warm_up:
                    policy = torch.distributions.Normal(actor(obs[idx]), log_std.exp())
                    ratio = (policy.log_prob(act[idx]).sum(1) - logp[idx]).exp()
                    gain = torch.minimum(ratio * better[idx], ratio.clamp(0.8, 1.2) * better[idx])
                    loss = loss - gain.mean()
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([*actor.parameters(), log_std], 1.0)
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                optimiser.step()

        if it % args.log_every == 0 or it == iterations:
            row = {
                "steps": it * n * horizon,
                "minutes": round((time.time() - started) / 60, 2),
                "reached": round(done / max(tried, 1), 4),
                "noise": round(float(log_std.detach().exp().mean()), 3),
            }
            done, tried = 0, 0
            history.append(row)
            if log:
                write_csv(log, history)
            print(" | ".join(f"{k} {v}" for k, v in row.items()), flush=True)
    return (time.time() - started) / 60


def get_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--init", type=Path, default=MODELS_DIR / "walk.pt")
    p.add_argument("--from-scratch", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--steps", type=float, default=4e6)
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-critic", type=float, default=1e-3)
    p.add_argument(
        "--noise", type=float, default=None, help="at the start; default 0.15, 0.5 from scratch"
    )
    p.add_argument("--warm-up", type=int, default=15, help="iterations that train the critic only")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=SEED)
    return p


def main():
    args = get_parser().parse_args()
    args.out = args.out or MODELS_DIR / ("walk_scratch.pt" if args.from_scratch else "walk_rl.pt")
    args.noise = args.noise or (0.5 if args.from_scratch else 0.15)
    set_seed(args.seed)
    model = MLP.load(args.init)
    if args.from_scratch:
        for layer in model.net.body:
            if isinstance(layer, nn.Linear):
                layer.reset_parameters()
        nn.init.zeros_(model.net.body[-1].weight)
    minutes = ppo(model.net, args, OUT_DIR / f"rl_history_{args.out.stem}.csv")
    model.save(args.out)
    save_json(
        {"steps": int(args.steps), "minutes": round(minutes, 1)}, OUT_DIR / f"{args.out.stem}.json"
    )
    print(f"{minutes:.1f} minutes -> {args.out}")


if __name__ == "__main__":
    main()

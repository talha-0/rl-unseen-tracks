"""Policy gradient (REINFORCE) with many cars sharing one network."""
from dataclasses import dataclass

import numpy as np
import torch

from .env import Cars
from .policy import make_net
from .track import make_track


@dataclass
class Config:
    cars: int = 250
    steps: int = 200        # decisions per car between updates
    updates: int = 150
    gamma: float = 0.95     # how much later points count
    lr: float = 0.03
    entropy: float = 0.01   # bonus for staying random
    hidden: int = 16
    tail: int = 100         # a return needs this many later decisions, or a crash


def reward_to_go(rewards, crashed, gamma, tail):
    """Points earned from each decision on, stopping at a crash.

    Also returns which decisions are usable: the ones whose later points were
    seen, because the car crashed or because enough decisions followed."""
    steps = len(rewards)
    out = np.zeros_like(rewards, dtype=float)
    usable = np.zeros(rewards.shape, bool)
    total = np.zeros(rewards.shape[1])
    ended = np.zeros(rewards.shape[1], bool)
    for t in reversed(range(steps)):
        ended = ended | crashed[t]
        total = rewards[t] + gamma * np.where(crashed[t], 0.0, total)
        out[t] = total
        usable[t] = ended | (t < steps - tail)
    return out, usable


def train(track_ids, seed, cfg, on_update=None):
    """Train one network on the given tracks. Returns (net, log).

    on_update(update, net) runs before each update."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    env = Cars([make_track(i) for i in track_ids], cfg.cars, seed)
    net = make_net(cfg.hidden)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    log = []
    for u in range(cfg.updates):
        if on_update:
            on_update(u, net)
        seen = np.empty((cfg.steps, cfg.cars, 3), np.float32)
        acts = np.empty((cfg.steps, cfg.cars), int)
        rewards = np.empty((cfg.steps, cfg.cars))
        crashed = np.empty((cfg.steps, cfg.cars), bool)
        with torch.no_grad():
            for t in range(cfg.steps):
                seen[t] = env.sense()
                p = net(torch.from_numpy(seen[t]))
                acts[t] = torch.multinomial(p, 1)[:, 0].numpy()
                rewards[t], crashed[t] = env.step(acts[t])

        points, usable = reward_to_go(rewards, crashed, cfg.gamma, cfg.tail)
        points = torch.tensor(points[usable], dtype=torch.float32)
        points = (points - points.mean()) / (points.std() + 1e-6)
        x = torch.from_numpy(seen[usable])
        act = torch.from_numpy(acts[usable])

        p = net(x)
        chosen = p.gather(1, act[:, None])[:, 0]
        loss = -(points * chosen.log()).mean()
        ent = -(p * p.clamp_min(1e-8).log()).sum(dim=1).mean()
        opt.zero_grad()
        (loss - cfg.entropy * ent).backward()
        opt.step()

        log.append({
            "update": u + 1,
            "decisions": (u + 1) * cfg.steps * cfg.cars,
            "crashes": int(crashed.sum()),
            "meters_per_crash": cfg.steps * cfg.cars / max(1, int(crashed.sum())),
            "points_per_100m": float(rewards.sum()) / (cfg.steps * cfg.cars) * 100,
            "entropy": ent.item(),
        })
    return net, log

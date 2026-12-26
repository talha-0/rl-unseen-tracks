"""One lap from the start line on each track, for a network or a rule."""
import numpy as np
import torch

from .env import Cars


def greedy(net):
    def act(d):
        with torch.no_grad():
            return net(torch.from_numpy(d.astype(np.float32))).argmax(dim=1).numpy()
    return act


def sampled(net, seed):
    g = torch.Generator().manual_seed(seed)

    def act(d):
        with torch.no_grad():
            return torch.multinomial(net(torch.from_numpy(d.astype(np.float32))), 1, generator=g)[:, 0].numpy()
    return act


def one_lap(act, tracks):
    """Share of the lap driven on each track. 1.0 means the lap was finished."""
    env = Cars(tracks, len(tracks), seed=0, jitter=False)
    share = np.zeros(env.n)
    done = np.zeros(env.n, bool)
    for _ in range(int(2 * env.length.max())):
        _, crashed = env.step(act(env.sense()))
        now = np.clip(env.last_progress / env.length, 0, 1)
        share = np.where(done, share, np.maximum(share, now))
        # finishing means crossing the line without touching a wall
        share = np.where(~done & crashed, np.minimum(share, 0.999), share)
        done |= crashed | (share >= 1)
        if done.all():
            break
    return share

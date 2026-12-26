"""Train every setup, then test on the held-out tracks.

    python run_experiments.py              # about 5 minutes on 10 cores

Writes results/runs.csv (one row per network and test set), results/curves.csv,
results/laps.npz (share of the lap driven on every track) and results/nets.npz
(the weights of every network, with snapshots during training).
"""
import argparse
import csv
import json
import os
import time
from dataclasses import asdict
from multiprocessing import Pool

import numpy as np
import torch

from rl import env as E
from rl import track as T
from rl.evaluate import greedy, one_lap, sampled
from rl.learn import Config, train
from rl.policy import make_net, open_side_rule

SETUPS = (1, 5, 50)
TEST = range(900000, 900100)
VALIDATION = range(800000, 800050)
SNAP_EVERY = 5
THRESHOLDS = (0.5, 1, 2, 3, 4, 6, 8, 12, 16)

_sets = {}


def test_sets():
    if not _sets:
        _sets["unseen"] = [T.make_track(i) for i in TEST]
        _sets["mirrored"] = [T.make_track(i, mirror=True) for i in TEST]
        _sets["narrow"] = [T.make_track(i, width=6.0) for i in TEST]
        _sets["validation"] = [T.make_track(i) for i in VALIDATION]
    return _sets


def flat(net):
    return np.concatenate([p.detach().numpy().ravel() for p in net.parameters()])


def seen_ids(seed, k):
    return [1000 * seed + i for i in range(k)]


def right_turning(tracks):
    """Share of the centre line that bends right (radius under 100 m)."""
    return float(np.mean([(T.curvature(t.center) < -0.01).mean() for t in tracks]))


def job(a):
    k, seed = a
    cfg = Config()
    sets = test_sets()
    snaps, vals = [], []

    def snap(u, net):
        if u % SNAP_EVERY == 0:
            snaps.append(flat(net))
            vals.append(float((one_lap(greedy(net), sets["validation"]) >= 1).mean()))

    net, log = train(seen_ids(seed, k), seed, cfg, on_update=snap)
    snap(0, net)
    trained_on = [T.make_track(i) for i in seen_ids(seed, k)]
    rows, laps = [], {}
    for name, tracks in [("trained on", trained_on)] + [(n, sets[n]) for n in ("unseen", "mirrored", "narrow")]:
        for mode, act in (("most likely", greedy(net)), ("sampled", sampled(net, seed))):
            share = one_lap(act, tracks)
            rows.append([k, seed, name, mode, len(tracks), int((share >= 1).sum()), round(float(share.mean()), 4)])
            laps["%d_%d_%s_%s" % (k, seed, name, mode)] = share.astype(np.float32)
    curve = [[k, seed, r["update"], r["decisions"], r["crashes"], round(r["meters_per_crash"], 2),
              round(r["points_per_100m"], 3), round(r["entropy"], 4)] for r in log]
    val = [[k, seed, i * SNAP_EVERY, round(v, 3)] for i, v in enumerate(vals)]
    return a, rows, laps, curve, val, np.stack(snaps), right_turning(trained_on)


def baseline_rows(seeds):
    sets = test_sets()
    tried = {t: float((one_lap(lambda d: open_side_rule(d, t), sets["validation"]) >= 1).mean()) for t in THRESHOLDS}
    best = max(tried.values())
    ties = [t for t in THRESHOLDS if tried[t] == best]
    threshold = ties[len(ties) // 2]
    rows = []
    for name in ("unseen", "mirrored", "narrow"):
        share = one_lap(lambda d: open_side_rule(d, threshold), sets[name])
        rows.append(["rule", 0, name, "most likely", len(share), int((share >= 1).sum()), round(float(share.mean()), 4)])
        for seed in seeds:
            torch.manual_seed(seed)
            net = make_net()
            for mode, act in (("most likely", greedy(net)), ("sampled", sampled(net, seed))):
                share = one_lap(act, sets[name])
                rows.append(["untrained", seed, name, mode, len(share), int((share >= 1).sum()), round(float(share.mean()), 4)])
    return rows, {"threshold": threshold, "validation_laps_by_threshold": tried}


def write(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    started = time.time()
    rows, laps, curves, vals, nets, right = [], {}, [], [], {}, []
    jobs = [(k, s) for s in range(a.seeds) for k in SETUPS]
    with Pool(a.workers) as pool:
        for (k, s), r, l, c, v, n, rt in pool.imap(job, jobs):
            rows += r
            laps.update(l)
            curves += c
            vals += v
            nets["%d_%d" % (k, s)] = n
            right.append([k, s, round(rt, 4)])
            print(k, s, [(x[2], "%d/%d" % (x[5], x[4])) for x in r if x[3] == "most likely"], flush=True)
    base, rule = baseline_rows(range(a.seeds))
    j = lambda n: os.path.join(a.out, n)
    write(j("runs.csv"), ["setup", "seed", "test_set", "action", "laps", "finished", "mean_lap_share"], rows + base)
    write(j("curves.csv"), ["n_tracks", "seed", "update", "decisions", "crashes", "meters_per_crash", "points_per_100m", "entropy"], curves)
    write(j("validation_curve.csv"), ["n_tracks", "seed", "update", "laps_finished_share"], vals)
    write(j("training_tracks.csv"), ["n_tracks", "seed", "right_turning_share"], right)
    np.savez_compressed(j("laps.npz"), **laps)
    np.savez_compressed(j("nets.npz"), **nets)
    json.dump({
        "seeds": a.seeds, "setups": SETUPS, "config": asdict(Config()), "rule": rule,
        "minutes": round((time.time() - started) / 60, 1),
        "car": {"speed": E.SPEED, "dt": E.DT, "turn": E.TURN, "radius": E.CAR_RADIUS, "sensor_max": E.SENSOR_MAX,
                "checkpoint": E.CHECKPOINT, "crash": E.CRASH},
        "track": {"points": T.POINTS, "min_radius": T.MIN_RADIUS, "width": T.WIDTH, "checkpoint_gap": T.CHECKPOINT_GAP},
        "test_ids": [TEST[0], TEST[-1]], "validation_ids": [VALIDATION[0], VALIDATION[-1]],
    }, open(j("meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

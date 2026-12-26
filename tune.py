"""Try learner settings on the validation tracks only. The test tracks are never touched here.

    python tune.py            # appends to results/tuning.csv
"""
import argparse
import csv
import itertools
import os
from multiprocessing import Pool

from rl.evaluate import greedy, one_lap
from rl.learn import Config, train
from rl.track import make_track

VALIDATION = range(800000, 800050)
FIELDS = ["lr", "gamma", "entropy", "updates", "n_tracks", "seed", "val_laps_finished", "val_lap_share", "final_meters_per_crash"]


def job(a):
    lr, gamma, entropy, updates, k, seed = a
    # tuning seeds start at 100, so their tracks are not used by the real runs either
    ids = [1000 * seed + i for i in range(k)]
    net, log = train(ids, seed, Config(lr=lr, gamma=gamma, entropy=entropy, updates=updates))
    share = one_lap(greedy(net), [make_track(i) for i in VALIDATION])
    return [lr, gamma, entropy, updates, k, seed, round(float((share >= 1).mean()), 3),
            round(float(share.mean()), 3), round(log[-1]["meters_per_crash"], 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, nargs="+", default=[0.01, 0.03])
    ap.add_argument("--gamma", type=float, nargs="+", default=[0.9, 0.95, 0.98])
    ap.add_argument("--entropy", type=float, nargs="+", default=[0.0, 0.01])
    ap.add_argument("--updates", type=int, nargs="+", default=[150])
    ap.add_argument("--tracks", type=int, nargs="+", default=[1, 50])
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    jobs = list(itertools.product(a.lr, a.gamma, a.entropy, a.updates, a.tracks, range(100, 100 + a.seeds)))
    os.makedirs("results", exist_ok=True)
    new = not os.path.exists("results/tuning.csv")
    with open("results/tuning.csv", "a", newline="") as f, Pool(10) as pool:
        w = csv.writer(f)
        if new:
            w.writerow(FIELDS)
        for row in pool.imap(job, jobs):
            w.writerow(row)
            f.flush()


if __name__ == "__main__":
    main()

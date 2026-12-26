"""Look for reasons behind two results. Written after seeing the test results,
so this is explanation, not a second test. Writes results/analysis.json.

1. Networks that finish their own track but fail mirrored tracks: do they ever turn right?
2. Networks that fail narrow tracks: how far from the middle do they drive on normal ones?
"""
import csv
import json
from multiprocessing import Pool

import numpy as np

from replay import load_net
from rl import env as E
from rl.evaluate import greedy, one_lap
from rl.policy import open_side_rule
from rl.track import curvature, make_track

TEST = range(900000, 900100)


def drive_stats(act, tracks):
    """Actions used and distance from the middle of the road, until crash or lap end."""
    env = E.Cars(tracks, len(tracks), 0, jitter=False)
    alive = np.ones(env.n, bool)
    used, offs = np.zeros(3, int), [[] for _ in tracks]
    while alive.any():
        a = act(env.sense())
        used += np.bincount(a[alive], minlength=3)
        _, crashed = env.step(a)
        alive &= ~crashed & (env.last_progress < env.length)
        i = env.nearest()
        side = np.abs(((env.pos - env.center[env.track_of, i]) * env.normal[env.track_of, i]).sum(1))
        for k in np.flatnonzero(alive):
            offs[k].append(side[k])
    allv = np.concatenate([o for o in offs if o])
    return used, allv, float(np.mean([max(o) if o else np.nan for o in offs]))


def job(a):
    k, s = a
    act = greedy(load_net(k, s))
    own = [make_track(1000 * s + i) for i in range(k)]
    u_own, _, _ = drive_stats(act, own)
    u, off, widest = drive_stats(act, [make_track(i) for i in TEST])
    um, _, _ = drive_stats(act, [make_track(i, mirror=True) for i in TEST])
    sharpest = max(0.0, max(float(-curvature(t.center).min()) for t in own))
    return dict(n_tracks=k, seed=s, own_right=int(u_own[2]), own_left=int(u_own[0]), unseen_right=int(u[2]), mirrored_right=int(um[2]),
                mean_offset=float(off.mean()), widest_offset=widest,
                share_past_narrow_limit=float((off > 6 / 2 - E.CAR_RADIUS).mean()),
                tightest_right_bend_radius=1 / sharpest if sharpest > 0 else None)


def main():
    with Pool(10) as p:
        rows = p.map(job, [(k, s) for k in (1, 5, 50) for s in range(30)], chunksize=3)
    fin = {(r["setup"], r["seed"], r["test_set"]): int(r["finished"]) for r in csv.DictReader(open("results/runs.csv")) if r["action"] == "most likely"}
    for r in rows:
        for n in ("trained on", "unseen", "mirrored", "narrow"):
            r[n] = fin[str(r["n_tracks"]), str(r["seed"]), n]
    act = lambda d: open_side_rule(d, 3)
    _, off, widest = drive_stats(act, [make_track(i) for i in TEST])
    rule = dict(mean_offset=float(off.mean()), widest_offset=widest)
    rng = np.random.default_rng(0)
    nar = {k: np.array([r["narrow"] for r in rows if r["n_tracks"] == k]) for k in (1, 5, 50)}
    boot = {}
    for a, b in ((50, 1), (50, 5), (5, 1)):
        d = nar[a] - nar[b]
        m = d[rng.integers(0, 30, (20000, 30))].mean(1)
        boot["%d minus %d" % (a, b)] = [float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
    big = [r for r in rows if r["unseen"] == 100]
    out = dict(networks=rows, rule=rule, narrow_difference_in_laps_of_100=boot,
               correlation_widest_offset_vs_narrow=float(np.corrcoef([r["widest_offset"] for r in big], [r["narrow"] for r in big])[0, 1]),
               correlation_networks=len(big))
    json.dump(out, open("results/analysis.json", "w"), indent=1)
    return out


if __name__ == "__main__":
    o = main()
    for r in o["networks"][:30]:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    for k in (1, 5, 50):
        g = [r for r in o["networks"] if r["n_tracks"] == k]
        print(k, "mean offset %.2f widest %.2f past limit %.3f" % tuple(np.mean([r[x] for r in g]) for x in ("mean_offset", "widest_offset", "share_past_narrow_limit")))
    print(o["rule"], o["narrow_difference_in_laps_of_100"], o["correlation_widest_offset_vs_narrow"], o["correlation_networks"])

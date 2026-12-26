"""Is learning needed here? Networks against two drivers with no learning.

    python compare_middle.py         # writes results/middle.json and results/middle.md

The stay-in-the-middle driver is tuned on the validation tracks for the smallest
average distance from the middle. Then everyone drives the 100 test tracks at
several road widths, and with random errors added to the three distances."""
import json
from multiprocessing import Pool

import numpy as np

from replay import load_net
from rl import env as E
from rl.evaluate import greedy
from rl.middle import StayInMiddle
from rl.policy import open_side_rule
from rl.track import make_track

TEST, VALIDATION = range(900000, 900100), range(800000, 800050)
WIDTHS = (8.0, 7.0, 6.0, 5.0, 4.0)
NOISE = (0.0, 0.5, 1.0, 2.0, 3.0)      # metres, standard deviation
_tracks = {}


def tracks(ids, width):
    key = (ids[0], width)
    if key not in _tracks:
        _tracks[key] = [make_track(i, width=width) for i in ids]
    return _tracks[key]


def drive(act, ts, noise=0.0, seed=0):
    """Laps finished, average distance from the middle, steering changes per 100 m."""
    env, rng = E.Cars(ts, len(ts), 0, jitter=False), np.random.default_rng(seed)
    alive, done = np.ones(env.n, bool), np.zeros(env.n, bool)
    off, n, changes, last = 0.0, 0, 0, None
    for _ in range(700):
        d = env.sense()
        if noise:
            d = np.clip(d + rng.normal(0, noise, d.shape), 0, E.SENSOR_MAX)
        a = act(d)
        if last is not None:
            changes += int((a != last)[alive].sum())
        last = a
        _, crashed = env.step(a)
        done |= alive & ~crashed & (env.last_progress >= env.length)
        alive &= ~crashed & ~done
        i = env.nearest()
        side = np.abs(((env.pos - env.center[env.track_of, i]) * env.normal[env.track_of, i]).sum(1))
        off, n = off + side[alive].sum(), n + alive.sum()
        if not alive.any():
            break
    return int(done.sum()), float(off / max(n, 1)), float(100 * changes / max(n, 1))


def tune():
    rows = []
    for threshold in (0.5, 1, 1.5, 2, 3, 4, 6):
        for damping in (0, 0.5, 1, 2, 3, 4):
            f, off, ch = drive(StayInMiddle(threshold, damping), tracks(VALIDATION, 8.0))
            rows.append(dict(threshold=threshold, damping=damping, finished=f, offset=off, changes=ch))
    full = [r for r in rows if r["finished"] == len(VALIDATION)]
    return min(full, key=lambda r: r["offset"]), rows


def job(a):
    who, seed, width, noise, best = a
    act = StayInMiddle(best["threshold"], best["damping"]) if who == "middle" else \
        (lambda d: open_side_rule(d, 3)) if who == "rule" else greedy(load_net(int(who), seed))
    return (who, width, noise) + drive(act, tracks(TEST, width), noise, seed)


def main():
    best, tried = tune()
    conditions = [(w, 0.0) for w in WIDTHS] + [(8.0, s) for s in NOISE[1:]]
    # the fixed drivers repeat over 30 noise seeds so everyone gets 3,000 laps where luck matters
    jobs = [(who, s, w, n, best) for w, n in conditions for who in ("1", "5", "50", "rule", "middle")
            for s in range(30 if who.isdigit() or n else 1)]
    with Pool(10) as p:
        res = p.map(job, jobs, chunksize=8)
    out = {}
    for who in ("1", "5", "50", "rule", "middle"):
        for w, n in conditions:
            r = [x for x in res if x[:3] == (who, w, n)]
            out.setdefault(who, {})["width %g noise %g" % (w, n)] = dict(
                finished=sum(x[3] for x in r), laps=100 * len(r), offset=float(np.mean([x[4] for x in r])),
                steering_changes_per_100m=float(np.mean([x[5] for x in r])))
    json.dump(dict(chosen=best, tuning=tried, results=out), open("results/middle.json", "w"), indent=1)
    names = {"1": "Trained on 1 track", "5": "Trained on 5 tracks", "50": "Trained on 50 tracks", "rule": "Fixed rule (more room)", "middle": "Stay in the middle"}
    md = ["Stay in the middle: threshold %g, damping %g, picked on validation tracks." % (best["threshold"], best["damping"]), ""]
    for title, cond in (("Road width, exact sensors", [(w, 0.0) for w in WIDTHS]), ("Sensor error, 8 m road", [(8.0, s) for s in NOISE])):
        md += ["### " + title, "", "| Laps finished | " + " | ".join(("%g m" % w) if title[0] == "R" else ("+/- %g m" % n) for w, n in cond) + " |", "|---" * (len(cond) + 1) + "|"]
        for who in names:
            cells = []
            for w, n in cond:
                q = out[who]["width %g noise %g" % (w, n)]
                cells.append("%.1f%%" % (100 * q["finished"] / q["laps"]))
            md.append("| %s | %s |" % (names[who], " | ".join(cells)))
        md.append("")
    md += ["### On the normal 8 m road", "", "| | distance from the middle | steering changes per 100 m |", "|---|---|---|"]
    for who in names:
        q = out[who]["width 8 noise 0"]
        md.append("| %s | %.2f m | %.0f |" % (names[who], q["offset"], q["steering_changes_per_100m"]))
    open("results/middle.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

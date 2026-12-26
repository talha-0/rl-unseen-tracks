"""The pictures used by both the figures and the video. Every number is read from
results/ or replayed from the saved networks."""
import csv
import functools
import json

import numpy as np

import draw as D
from replay import drive, load_net, what_if
from rl.evaluate import greedy
from rl.track import make_track

SHOW = 6                # training seed used in the pictures, one of 3 of 30 that never learned right turns
OWN = 1000 * SHOW       # its training track
NEW = 900006            # a test track
CORNER = dict(update=25, step=156)
CROWD = (10, 20, 30, 150)
CROWD_STEPS = 400
SUMMARY = json.load(open("results/summary.json"))


@functools.lru_cache(None)
def own_track():
    return make_track(OWN)


@functools.lru_cache(None)
def new_track():
    return make_track(NEW)


@functools.lru_cache(None)
def lap(k, where):
    return drive(load_net(k, SHOW), own_track() if where == "own" else new_track())


@functools.lru_cache(None)
def crowd(update):
    return drive(load_net(1, SHOW, update), own_track(), cars=250, steps=CROWD_STEPS, seed=update, mode="sampled", jitter=True)


@functools.lru_cache(None)
def corner():
    """Force left or straight at one saved moment, 1,000 times each."""
    d, s, t = lap(1, "own"), CORNER["step"], own_track()
    pos, head = d["pos"][s, 0], d["heading"][s, 0]
    i = int(((t.center - pos) ** 2).sum(1).argmin())
    net = load_net(1, SHOW, CORNER["update"])
    out = {name: what_if(net, t, pos, head, i * t.spacing, a) for name, a in (("left", 0), ("straight", 1))}
    return pos, head, d["dist"][s, 0], out


@functools.lru_cache(None)
def turning_step():
    """The first moment from the corner on where the trained network picks left."""
    d, net = lap(1, "own"), load_net(1, SHOW)
    return next(s for s in range(CORNER["step"], 236) if greedy(net)(d["dist"][s])[0] == 0)


def finished(k, test_set):
    rows = csv.DictReader(open("results/runs.csv"))
    return next(int(r["finished"]) for r in rows
                if (r["setup"], r["seed"], r["test_set"], r["action"]) == (str(k), str(SHOW), test_set, "most likely"))


def end_of(d):
    """Last step to draw: the crash, or the end of the lap."""
    return min(int(d["crash"][0]), int(d["lap"][0]))


def source(path, first, last):
    """Lines of a repo file from the one containing `first` to the one containing `last`."""
    lines = open(path).read().split("\n")
    a = next(i for i, s in enumerate(lines) if first in s)
    b = next(i for i, s in enumerate(lines) if i >= a and last in s)
    cut = min(len(s) - len(s.lstrip()) for s in lines[a:b + 1] if s.strip())
    return [s[cut:] for s in lines[a:b + 1]]


def fmt(p):
    return "%+.1f" % p


def crowd_panel(c, rect, update, step, size=1.7, label=True):
    d, t = crowd(update), own_track()
    v = D.View.fit(c, rect, t)
    D.track(v, t, dashes=False)
    order = np.argsort(-d["crash"])                 # draw crashed cars last
    for i in order[::-1]:
        hit = d["crash"][i] <= step
        D.car(v, d["pos"][step, i], d["heading"][step, i], D.CRASH if hit else D.GOOD, size)
    done = int((d["lap"] <= step).sum())
    return done, int((d["crash"] <= step).sum())


def strips(c, rect, reveal=1.0):
    """One bar per network, sorted. Height is laps finished out of 100."""
    x0, y0, x1, y1 = rect
    sets = (("unseen", "New tracks"), ("mirrored", "Mirrored"), ("narrow", "Narrower, 6 m"))
    rows = [r for r in csv.DictReader(open("results/runs.csv")) if r["action"] == "most likely"]
    label_w, gap = 150, 28
    pw = (x1 - x0 - label_w - 2 * gap) / 3
    rh = (y1 - y0 - 50) / 3
    for j, (key, name) in enumerate(sets):
        px = x0 + label_w + j * (pw + gap)
        c.text((px, y0), name, "demi", 28, D.INK)
        for i, k in enumerate(("1", "5", "50")):
            top, base = y0 + 96 + i * rh, y0 + 50 + (i + 1) * rh - 14
            if j == 0:
                c.text((x0, top + 6), "%s track%s" % (k, "" if k == "1" else "s"), "heavy", 30, D.INK)
                c.text((x0, top + 46), "to train on", "regular", 22, D.SOFT)
            v = sorted((int(r["finished"]) for r in rows if r["setup"] == k and r["test_set"] == key), reverse=True)
            bw = pw / len(v)
            c.line([(px, base), (px + pw, base)], (24, 34, 42, 90), 1.5)
            for n, x in enumerate(v):
                if n >= reveal * len(v):
                    break
                h = max(2, (base - top) * x / 100)
                c.d.rectangle([D.S(px + n * bw), D.S(base - h), D.S(px + (n + 1) * bw - 2), D.S(base)], fill=D.GOOD if x == 100 else D.CRASH)
            m = SUMMARY["setups"][k][key]["most likely"]
            c.text((px, top - 36), "{:,} of {:,} laps".format(m["finished"], m["laps"]), "demi", 23, D.INK)

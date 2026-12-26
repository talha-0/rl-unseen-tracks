"""The vertical video and its thumbnail, drawn from the saved networks and results.

    python render_video.py                    # media/rl_unseen_tracks.mp4, media/thumbnail.png
    python render_video.py --preview 0,300    # single frames as PNG

Needs ffmpeg on PATH.
"""
import argparse
import os
import subprocess
from multiprocessing import Pool

import numpy as np

import draw as D
import scenes as Z
from replay import load_net
from render_figures import clip
from rl.env import DT

W, H, FPS = 1080, 1920, 30
RATE = DT * FPS           # frames per decision at real speed


def head(c, title, sub):
    c.text((56, 120), title, "heavy", 62)
    for i, s in enumerate(sub):
        c.text((58, 208 + i * 46), s, "regular", 35, D.SOFT)


def note(c, s):
    c.text((58, 1800), s, "regular", 25, D.MUTED)


def at(d, x, i=0):
    """Position, heading and sensors between two decisions."""
    a = int(min(x, len(d["pos"]) - 1))
    b, f = min(a + 1, len(d["pos"]) - 1), min(x, len(d["pos"]) - 1) - a
    return d["pos"][a, i] * (1 - f) + d["pos"][b, i] * f, d["heading"][a, i] * (1 - f) + d["heading"][b, i] * f, d["dist"][a, i], a


def learn_code(c, y, on):
    lines = Z.source("rl/learn.py", "chosen = p.gather", "loss = -(") + [s.strip() for s in Z.source("rl/learn.py", "(loss - cfg", "opt.step()")]
    c.box(40, y, W - 40, y + 60 + len(lines) * 50, D.CARD)
    c.text((W - 70, y + 16), "rl/learn.py", "demi", 24, D.MUTED, "ra")
    D.code(c, (70, y + 50), lines, 29, 1.65, highlight=on)


def s_hook(c, k):
    x = k / RATE * 1.6
    d = Z.crowd(10)
    head(c, "Nobody told these cars", ["when to turn. They learn it by crashing."])
    done, hit = moving_crowd(c, (30, 330, W - 30, 1330), d, x)
    c.box(40, 1420, W - 40, 1610, D.CARD)
    c.text((W / 2, 1515), "%d of 250 have hit a wall" % hit, "heavy", 50, D.INK, "mm")
    note(c, "Replayed with the saved network after 10 updates of training")


def moving_crowd(c, rect, d, x, size=1.5):
    t = Z.own_track()
    v = D.View.fit(c, rect, t)
    D.track(v, t, dashes=True)
    a = int(min(x, Z.CROWD_STEPS))
    for i in np.argsort(-d["crash"])[::-1]:
        p, h, _, _ = at(d, min(x, Z.CROWD_STEPS), i)
        D.car(v, p, h, D.CRASH if d["crash"][i] <= a else D.GOOD, size)
    return int((d["lap"] <= a).sum()), int((d["crash"] <= a).sum())


def s_network(c, k):
    d = Z.lap(1, "own")
    p, h, dist, _ = at(d, 128 + k / RATE)
    head(c, "Three distances in", ["That is all it sees. The network turns them",
                                   "into a chance for left, straight and right."])
    v = D.View(c, (0, 340, W, 960), p + 9 * np.array([np.cos(h), np.sin(h)]), 19)
    clip(c, v, lambda: (D.track(v, Z.own_track()), D.sensors(v, p, h, dist, size=32), D.car(v, p, h)))
    D.network(c, (40, 1010, W - 40, 1740), load_net(1, Z.SHOW), dist, size=27)
    note(c, "Real weights after training. Teal adds, orange subtracts.")


def s_score(c, k):
    t, d = Z.own_track(), Z.lap(1, "own")
    p, h, _, a = at(d, 2 * k / RATE)
    n = int(d["passed"][a, 0])
    head(c, "One rule for points", ["+1 for each new checkpoint, -5 for hitting a wall.",
                                    "Nothing about steering."])
    v = D.View.fit(c, (30, 360, W - 30, 1360), t)
    D.track(v, t, dashes=False, checkpoints=True, passed=n)
    D.car(v, p, h, D.GOOD, 1.4)
    c.box(40, 1430, W - 40, 1650, D.CARD)
    c.text((80, 1540), "%+d" % n, "heavy", 120, D.GOLD, "lm")
    c.text((360, 1505), "%d of %d checkpoints" % (n, t.n_checkpoints), "demi", 40, D.INK, "lm")
    c.text((360, 1565), "one lap is %.0f m" % t.length, "regular", 34, D.SOFT, "lm")
    note(c, "Checkpoints drawn where the simulator has them")


def s_corner(c, k):
    pos, h, _, out = Z.corner()
    head(c, "Rewind one corner", ["Same car, same spot. Only the first move differs,",
                                  "then the partly trained network drives on."])
    v = D.View(c, (0, 360, W, 1080), pos + 17 * np.array([np.cos(h + .35), np.sin(h + .35)]), 20)
    grown = {"straight": max(0, min(46, (k - 10) / 1.3)), "left": max(0, min(46, (k - 80) / 1.3))}

    def paint():
        D.track(v, Z.own_track())
        for name, col in (("straight", D.CRASH), ("left", D.GOOD)):
            n = int(grown[name])
            for i in range(25):
                if n:
                    c.line(v(out[name][2][:n + 1, i]), col + (150,), 2.5)
        D.car(v, pos, h, D.INK)
    clip(c, v, paint)
    for x, name, title, col, show in ((40, "straight", "Straight first", D.CRASH, 65), (W / 2 + 10, "left", "Left first", D.GOOD, 135)):
        c.box(x, 1130, x + W / 2 - 50, 1400, D.CARD)
        c.text((x + 30, 1152), title, "demi", 36, col)
        if k >= show:
            c.text((x + 30, 1204), Z.fmt(out[name][0].mean()), "heavy", 88)
            c.text((x + 44 + c.width(Z.fmt(out[name][0].mean()), "heavy", 88), 1256), "points", "regular", 30, D.SOFT)
            c.text((x + 30, 1330), "%.0f %% crash" % (100 * out[name][1]), "demi", 34)
    if k >= 165:
        learn_code(c, 1440, {1})
    note(c, "Average of {:,} drives each over the next 100 m, 25 drawn".format(len(out["left"][0])) if k < 165 else "")


def s_crowd(c, k):
    each = 125
    j = min(k // each, len(Z.CROWD) - 2)
    u = Z.CROWD[1 + j]
    x = min((k - j * each) * 3.6, 270)      # a lap takes about 240, then hold the result
    head(c, "Then repeat", ["All 250 cars share one network, and every",
                            "crash and checkpoint adjusts it."])
    done, hit = moving_crowd(c, (30, 360, W - 30, 1360), Z.crowd(u), x)
    c.box(40, 1430, W - 40, 1650, D.CARD)
    c.text((80, 1475), "After %d updates" % u, "demi", 36, D.SOFT)
    c.text((80, 1530), "%d of 250 finished a lap" % done if done or x >= 270 else "%d of 250 still driving" % (250 - hit), "heavy", 56)
    note(c, "Replayed from the saved networks, sped up")


def s_new(c, k):
    a, b, t = Z.lap(1, "new"), Z.lap(50, "new"), Z.new_track()
    ea, eb = Z.end_of(a), Z.end_of(b)
    x = max(0, k - 15) * 1.15
    head(c, "Now a track it never saw", ["Both cars can finish the tracks they trained on."])
    v = D.View.fit(c, (30, 340, W - 30, 1340), t)
    D.track(v, t)
    for d, e, col in ((b, eb, D.GOOD), (a, ea, D.CRASH)):
        xx = min(x, e - 1)
        p, h, _, i = at(d, xx)
        c.line(v(np.vstack([d["pos"][:i + 1, 0], p[None]])), col, 6)
        D.car(v, p, h, col, 1.6)
        if d is a and x >= ea:
            q = v(p)
            c.tag((q[0] + 20, q[1] - 75), "crash", D.CRASH, 34)
    for x0, title, col, over, l1, l2 in (
            (40, "Trained on 1 track", D.CRASH, x >= ea, "Hit the wall", "Mirrored tracks: %d of 100" % Z.finished(1, "mirrored")),
            (W / 2 + 10, "Trained on 50", D.GOOD, x >= eb, "Finished the lap", "Mirrored tracks: %d of 100" % Z.finished(50, "mirrored"))):
        c.box(x0, 1410, x0 + W / 2 - 50, 1670, D.CARD)
        c.text((x0 + 28, 1434), title, "heavy", 38, col)
        c.text((x0 + 28, 1500), l1 if over else "Driving", "demi", 36)
        if x >= eb:
            c.text((x0 + 28, 1580), l2, "regular", 31, D.SOFT)
    note(c, "On its own lap it never turned right. 3 of 30 one-track networks failed like this.")


def s_results(c, k):
    head(c, "All 90 networks", ["100 new tracks, tested three ways. Each bar is one",
                                "network, its height is laps finished out of 100."])
    Z.strips(c, (56, 380, W - 56, 1230), reveal=min(1, k / 40))
    r = Z.SUMMARY["setups"]["rule"]
    total = sum(r[q]["most likely"]["finished"] for q in ("unseen", "mirrored", "narrow"))
    c.box(40, 1290, W - 40, 1740, D.CARD)
    for i, (when, a, b) in enumerate(((50, "One track was usually enough.", "26 of 30 finished every new track."),
                                      (110, "More tracks did not fix narrow roads.", "Nothing rewarded staying off the walls."),
                                      (175, "A simple fixed rule finished all %d." % total, "Turn to the side with more room."))):
        if k >= when:
            c.text((76, 1318 + i * 138), a, "heavy", 40)
            c.text((76, 1374 + i * 138), b, "regular", 33, D.SOFT)
    note(c, "Toy simulation. Code, networks and results are in the repo.")


SCENES = ((s_hook, 150), (s_network, 240), (s_score, 170), (s_corner, 260), (s_crowd, 375), (s_new, 290), (s_results, 330))
THUMB = (s_new, 250)


def render(spec):
    f, k = spec
    c = D.Canvas(W, H)
    f(c, k)
    return c.image().tobytes()


def main():
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", default="")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    assert Z.SUMMARY["setups"]["1"]["unseen"]["most likely"]["perfect_networks"] == 26
    frames = [(f, k) for f, n in SCENES for k in range(n)]
    print("%d frames, %.1f s" % (len(frames), len(frames) / FPS))
    if a.preview:
        os.makedirs("media/frames", exist_ok=True)
        for n in map(int, a.preview.split(",")):
            Image.frombytes("RGB", (W, H), render(frames[n])).save("media/frames/%05d.png" % n)
        return
    Image.frombytes("RGB", (W, H), render(THUMB)).save("media/thumbnail.png")
    out = "media/rl_unseen_tracks.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H),
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    with Pool(a.workers) as pool:
        for buf in pool.imap(render, frames, chunksize=6):
            ff.stdin.write(buf)
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg failed")
    print("wrote", out)


if __name__ == "__main__":
    main()

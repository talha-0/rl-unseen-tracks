"""The still pictures, 1080 x 1350, in media/figures/.

    python render_figures.py
"""
import os

import numpy as np

import draw as D
import scenes as Z
from replay import load_net

W, H = 1080, 1350


def page(n, title, sub, foot):
    c = D.Canvas(W, H)
    c.text((56, 46), title, "heavy", 58)
    for i, s in enumerate(sub):
        c.text((58, 128 + i * 42), s, "regular", 31, D.SOFT)
    c.text((58, H - 48), foot, "regular", 22, D.MUTED, "lm")
    c.text((W - 56, H - 48), "%d / 7" % n, "demi", 22, D.MUTED, "rm")
    return c


def network():
    t, net = Z.own_track(), load_net(1, Z.SHOW)
    d = Z.lap(1, "own")
    s = Z.turning_step()
    pos, head, dist = d["pos"][s, 0], d["heading"][s, 0], d["dist"][s, 0]
    c = page(1, "Three distances in, one turn out",
             ["All the car knows is how far the wall is in three directions.",
              "The network turns that into a chance for each action."],
             "Real reading and real weights after training. Teal adds, orange subtracts.")
    v = D.View(c, (0, 230, W, 700), pos + 11 * np.array([np.cos(head), np.sin(head)]), 19)
    clip(c, v, lambda: (D.track(v, t), D.sensors(v, pos, head, dist, size=28), D.car(v, pos, head)))
    D.network(c, (40, 740, W - 40, 1270), net, dist)
    return c


def clip(c, v, draw):
    """Draw, then repaint everything outside the panel."""
    keep = c.img.copy()
    draw()
    x0, y0, x1, y1 = [D.S(q) for q in v.rect]
    part = c.img.crop((x0, y0, x1, y1))
    c.img.paste(keep)
    c.img.paste(part, (x0, y0))


def scoring():
    t = Z.own_track()
    c = page(2, "Nobody tells it when to turn",
             ["It gets +1 for each new checkpoint and -5 for hitting a wall.",
              "This training track has %d checkpoints, one lap is %.0f m." % (t.n_checkpoints, t.length)],
             "Checkpoints drawn where the simulator has them.")
    v = D.View.fit(c, (40, 240, W - 40, 1130), t)
    D.track(v, t, dashes=False, checkpoints=True, passed=7)
    gates = D.gates(t)
    s = next(i for i in range(400) if Z.lap(1, "own")["passed"][i, 0] == 7)
    D.car(v, Z.lap(1, "own")["pos"][s, 0], Z.lap(1, "own")["heading"][s, 0])
    mid = v(sum(gates[7]) / 2)
    c.tag((mid[0], mid[1] - 80), "+1", D.GOLD, 40)
    c.box(56, 1160, W / 2 - 14, 1270, D.CARD)
    c.box(W / 2 + 14, 1160, W - 56, 1270, D.CARD)
    c.text((86, 1215), "+1", "heavy", 54, D.GOLD, "lm")
    c.text((190, 1215), "new checkpoint", "demi", 32, D.INK, "lm")
    c.text((W / 2 + 44, 1215), "-5", "heavy", 54, D.CRASH, "lm")
    c.text((W / 2 + 144, 1215), "hits a wall", "demi", 32, D.INK, "lm")
    return c


def corner():
    pos, head, dist, out = Z.corner()
    n = len(out["left"][0])
    c = page(3, "One corner, tried both ways",
             ["Same car, same spot, partway through training. Only the first",
              "move differs. Average points over the next 100 m."],
             "Network %d, update %d. %s drives per choice, 25 paths drawn." % (Z.SHOW, Z.CORNER["update"], "{:,}".format(n)))
    v = D.View(c, (0, 240, W, 960), pos + 17 * np.array([np.cos(head + .35), np.sin(head + .35)]), 20)

    def paint():
        D.track(v, Z.own_track())
        for name, col in (("straight", D.CRASH), ("left", D.GOOD)):
            for i in range(25):
                c.line(v(out[name][2][:46, i]), col + (150,), 2.5)
        D.car(v, pos, head, D.INK)
    clip(c, v, paint)
    for x, name, title, col in ((56, "left", "Turns left first", D.GOOD), (W / 2 + 14, "straight", "Goes straight first", D.CRASH)):
        c.box(x, 990, x + W / 2 - 70, 1270, D.CARD)
        c.text((x + 30, 1012), title, "demi", 32, col)
        c.text((x + 30, 1060), Z.fmt(out[name][0].mean()), "heavy", 84)
        c.text((x + 40 + c.width(Z.fmt(out[name][0].mean()), "heavy", 84), 1110), "points", "regular", 28, D.SOFT)
        c.text((x + 30, 1190), "%.0f %% crash within 100 m" % (100 * out[name][1]), "demi", 30)
    return c


def crowd():
    c = page(4, "250 cars, one network",
             ["Every car drives with the same network, and every crash and",
              "checkpoint is used to adjust it. Same track, four moments."],
             "Replayed from the saved networks. 40 seconds each, crashed cars stop.")
    for i, u in enumerate(Z.CROWD):
        x, y = 40 + (i % 2) * 505, 240 + (i // 2) * 520
        c.box(x, y, x + 495, y + 508, D.CARD)
        Z.crowd_panel(c, (x + 10, y + 96, x + 485, y + 500), u, Z.CROWD_STEPS)
        d = Z.crowd(u)
        c.text((x + 26, y + 16), "After %d updates" % u, "demi", 30)
        c.text((x + 26, y + 54), "%d of 250 finished a lap" % (d["lap"] <= Z.CROWD_STEPS).sum(), "regular", 26, D.SOFT)
    return c


def code():
    c = page(5, "The part that learns",
             ["Decisions that led to more points become more likely.",
              "Straight from the repo."], "rl/policy.py and rl/learn.py")
    y = 250
    for name, lines in (("rl/policy.py", Z.source("rl/policy.py", "return nn.Sequential(", "nn.Softmax") + [")"]),
                        ("rl/learn.py", Z.source("rl/learn.py", "points = (points - points.mean())", "opt.step()"))):
        h = 80 + len(lines) * 44.7
        c.box(40, y, W - 40, y + h, D.CARD)
        c.text((70, y + 18), name, "demi", 24, D.MUTED)
        D.code(c, (70, y + 62), lines, 26, 1.72)
        y += h + 26
    return c


def new_track():
    a, b = Z.lap(1, "new"), Z.lap(50, "new")
    u = Z.end_of(a)
    c = page(6, "Then it meets a new track",
             ["Both cars can finish the tracks they trained on.",
              "Neither has seen this one."],
             "Test track %d. Training seed %d, 1 of 3 in 30 that failed this way." % (Z.NEW, Z.SHOW))
    v = D.View.fit(c, (40, 230, W - 40, 1010), Z.new_track())
    D.track(v, Z.new_track())
    c.line(v(b["pos"][:Z.end_of(b), 0]), D.GOOD, 5)
    c.line(v(a["pos"][:u, 0]), D.CRASH, 6)
    D.car(v, a["pos"][u - 1, 0], a["heading"][u - 1, 0], D.CRASH, 1.5)
    share = Z.SUMMARY["one_track_networks"][Z.SHOW]
    assert share["seed"] == Z.SHOW
    for x, title, col, l1, l2 in (
            (56, "Trained on 1 track", D.CRASH, "Hit the wall at a right bend", "Mirrored tracks: %d of 100" % share["mirrored"]),
            (W / 2 + 14, "Trained on 50 tracks", D.GOOD, "Finished the lap", "Mirrored tracks: %d of 100" % Z.finished(50, "mirrored"))):
        c.box(x, 1040, x + W / 2 - 70, 1270, D.CARD)
        c.text((x + 28, 1062), title, "heavy", 34, col)
        c.text((x + 28, 1124), l1, "demi", 27)
        c.text((x + 28, 1174), l2, "regular", 27, D.SOFT)
    return c


def results():
    c = page(7, "90 networks, 300 test laps each",
             ["100 new tracks, tested three ways. Each bar is one network, its",
              "height is laps finished out of 100. Teal finished all 100."],
             "Every network had the same amount of driving, 7.5 million decisions.")
    Z.strips(c, (56, 240, W - 56, 1010))
    c.box(40, 1040, W - 40, 1275, D.CARD)
    r = Z.SUMMARY["setups"]["rule"]
    total = sum(r[k]["most likely"]["finished"] for k in ("unseen", "mirrored", "narrow"))
    for i, s in enumerate(("One track was usually enough, but not always.",
                           "More tracks did not fix narrower roads.",
                           "A fixed rule, turn to the side with more room,",
                           "finished all %d laps with no learning at all." % total)):
        c.text((70, 1062 + i * 50), s, "demi", 32)
    return c


def main():
    os.makedirs("media/figures", exist_ok=True)
    for i, f in enumerate((network, scoring, corner, crowd, code, new_track, results)):
        f().image().save("media/figures/%d_%s.png" % (i + 1, f.__name__))


if __name__ == "__main__":
    main()

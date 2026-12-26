"""Shared drawing code for the figures and the video. Everything is drawn from
the simulator's own objects: same walls, same checkpoints, same sensor rays."""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rl.env import SENSOR_ANGLES

SS = 2      # draw at twice the size, then shrink

PAPER = (244, 239, 230)
INK = (24, 34, 42)
SOFT = (60, 70, 76)
MUTED = (120, 124, 122)
ROAD = (70, 82, 90)
EDGE = (24, 34, 42)
DASH = (150, 158, 160)
CARD = (255, 255, 255)
CRASH = (226, 84, 44)
GOOD = (10, 140, 132)
GOLD = (214, 158, 20)
BLUE = (52, 96, 170)
SENSOR = (GOOD, GOLD, BLUE)          # left, ahead, right, the same everywhere
SENSOR_NAMES = ("Left", "Ahead", "Right")

FONT_DIRS = ["/System/Library/Fonts", "/Library/Fonts", "/usr/share/fonts/truetype/dejavu"]
_fonts = {}


def font(kind, size):
    """kind: 'heavy', 'demi', 'regular' or 'mono'."""
    key = (kind, size)
    if key not in _fonts:
        choices = {
            "heavy": [("Avenir Next.ttc", 8), ("DejaVuSans-Bold.ttf", 0)],
            "demi": [("Avenir Next.ttc", 2), ("DejaVuSans-Bold.ttf", 0)],
            "regular": [("Avenir Next.ttc", 5), ("DejaVuSans.ttf", 0)],
            "mono": [("Menlo.ttc", 0), ("DejaVuSansMono.ttf", 0)],
        }[kind]
        for name, idx in choices:
            path = next((os.path.join(d, name) for d in FONT_DIRS if os.path.exists(os.path.join(d, name))), None)
            if path:
                _fonts[key] = ImageFont.truetype(path, int(size * SS), index=idx)
                break
        else:
            raise SystemExit("no usable font found for %s" % kind)
    return _fonts[key]


def S(v):
    return int(round(v * SS))


class Canvas:
    def __init__(self, w, h, bg=PAPER):
        self.w, self.h = w, h
        self.img = Image.new("RGB", (w * SS, h * SS), bg)
        self.d = ImageDraw.Draw(self.img, "RGBA")

    def text(self, xy, s, kind, size, fill=INK, anchor="la"):
        self.d.text((S(xy[0]), S(xy[1])), s, font=font(kind, size), fill=fill, anchor=anchor)

    def width(self, s, kind, size):
        return font(kind, size).getlength(s) / SS

    def line(self, pts, fill, width):
        self.d.line([(S(x), S(y)) for x, y in pts], fill=fill, width=S(width), joint="curve")

    def dot(self, xy, r, fill, outline=None, width=0):
        x, y = xy
        self.d.ellipse([S(x - r), S(y - r), S(x + r), S(y + r)], fill=fill, outline=outline, width=S(width))

    def box(self, x0, y0, x1, y1, fill, r=22, outline=None, width=0):
        self.d.rounded_rectangle([S(x0), S(y0), S(x1), S(y1)], S(r), fill=fill, outline=outline, width=S(width))

    def tag(self, xy, s, color, size=30, anchor="mm"):
        """A small coloured label with white text."""
        w = self.width(s, "demi", size) + size
        h = size * 1.55
        x, y = xy
        x0 = x - w / 2 if anchor[0] == "m" else (x if anchor[0] == "l" else x - w)
        self.box(x0, y - h / 2, x0 + w, y + h / 2, color, r=h / 2)
        self.text((x0 + w / 2, y), s, "demi", size, (255, 255, 255), "mm")

    def image(self):
        return self.img.resize((self.w, self.h), Image.LANCZOS)


class View:
    """Maps metres to a rectangle on the canvas."""

    def __init__(self, canvas, rect, center, scale):
        self.c, self.rect, self.center, self.scale = canvas, rect, np.asarray(center, float), scale

    @classmethod
    def fit(cls, canvas, rect, track, pad=5):
        lo = np.minimum(track.left.min(0), track.right.min(0)) - pad
        hi = np.maximum(track.left.max(0), track.right.max(0)) + pad
        x0, y0, x1, y1 = rect
        return cls(canvas, rect, (lo + hi) / 2, min((x1 - x0) / (hi[0] - lo[0]), (y1 - y0) / (hi[1] - lo[1])))

    def __call__(self, p):
        p = (np.asarray(p, float) - self.center) * self.scale
        x0, y0, x1, y1 = self.rect
        return np.stack([(x0 + x1) / 2 + p[..., 0], (y0 + y1) / 2 - p[..., 1]], axis=-1)

    def poly(self, pts):
        return [(S(x), S(y)) for x, y in self(pts)]


def track(v, t, dashes=True, checkpoints=False, passed=0):
    d = v.c.d
    ring = [np.vstack([w, w[:1]]) for w in (t.left, t.right)]
    d.polygon(v.poly(np.vstack([ring[0], ring[1][::-1]])), fill=ROAD)
    if dashes:
        n = len(t.center)
        for i in range(0, n, 6):
            v.c.line(v(t.center[[i, (i + 1) % n, (i + 2) % n]]), DASH, 0.16 * v.scale)
    if checkpoints:
        for k, (a, b) in enumerate(gates(t)):
            on = k <= passed
            v.c.line(v(np.stack([a, b])), GOLD if on else (225, 228, 228), (0.34 if on else 0.2) * v.scale)
    for w in ring:
        v.c.line(v(w), EDGE, 0.45 * v.scale)
    a, b = gates(t)[0]
    for i in range(8):                      # start line, a row of squares
        p = a + (b - a) * (i + 0.5) / 8
        along, across = t.tangent[0] * 0.5, (b - a) / 16
        for side in (-1, 1):
            q = p + along * side
            fill = (255, 255, 255) if (i + (side > 0)) % 2 else INK
            d.polygon(v.poly([q - along - across, q + along - across, q + along + across, q - along + across]), fill=fill)


def gates(t):
    """End points of every checkpoint, starting with the start line."""
    out = []
    for k in range(t.n_checkpoints):
        i = int(round(k * len(t.center) / t.n_checkpoints)) % len(t.center)
        out.append((t.left[i], t.right[i]))
    return out


def car(v, pos, heading, color=GOOD, size=1.0, alpha=255):
    f = np.array([np.cos(heading), np.sin(heading)]) * size
    s = np.array([-f[1], f[0]])
    p = np.asarray(pos, float)

    def quad(a0, a1, w):
        return v.poly([p + f * a0 + s * w, p + f * a1 + s * w, p + f * a1 - s * w, p + f * a0 - s * w])
    v.c.d.polygon(quad(-1.3, 1.3, 0.72), fill=color + (alpha,), outline=(255, 255, 255, alpha), width=max(1, S(0.12 * v.scale * size)))
    v.c.d.polygon(quad(0.15, 0.62, 0.5), fill=(255, 255, 255, alpha))


def sensors(v, pos, heading, dist, labels=True, size=30):
    for i, (ang, d) in enumerate(zip(SENSOR_ANGLES, dist)):
        a = heading + ang
        end = np.asarray(pos) + d * np.array([np.cos(a), np.sin(a)])
        v.c.line(v(np.stack([pos, end])), SENSOR[i], max(3, 0.22 * v.scale))
        v.c.dot(v(end), max(6, 0.45 * v.scale), SENSOR[i], (255, 255, 255), 2)
        if labels:
            out = v(np.asarray(pos) + (d + 34 / v.scale) * np.array([np.cos(a), np.sin(a)]))
            v.c.tag(out, "%s %.1f m" % (SENSOR_NAMES[i], d), SENSOR[i], size)


def network(c, rect, net, dist, size=26, values=True):
    """The real network: line width is the size of the weight, teal is positive
    and orange is negative. Returns the three probabilities it gives for dist."""
    import torch
    w1, w2 = net[1].weight.detach().numpy(), net[3].weight.detach().numpy()
    with torch.no_grad():
        x = torch.tensor(np.asarray(dist)[None], dtype=torch.float32)
        hid = net[2](net[1](net[0](x)))[0].numpy()
        prob = net(x)[0].numpy()
    x0, y0, x1, y1 = rect
    cols = [x0 + 78, (x0 + x1) / 2, x1 - 78]
    ys = lambda n, pad: np.linspace(y0 + pad, y1 - pad, n)
    a, h, o = ys(3, 80), ys(len(hid), 14), ys(3, 80)
    for w, xa, xb, ya, yb in ((w1.T, cols[0], cols[1], a, h), (w2.T, cols[1], cols[2], h, o)):
        m = np.abs(w).max()
        for i in range(w.shape[0]):
            for j in range(w.shape[1]):
                k = abs(w[i, j]) / m
                c.line([(xa, ya[i]), (xb, yb[j])], (GOOD if w[i, j] > 0 else CRASH) + (int(30 + 200 * k),), 0.6 + 5 * k)
    for y, val in zip(h, hid):
        shade = tuple(int(255 + (g - 255) * abs(val)) for g in (GOOD if val > 0 else CRASH))
        c.dot((cols[1], y), 13, shade, INK, 2)
    for i in range(3):
        c.dot((cols[0], a[i]), 66, CARD, SENSOR[i], 5)
        c.text((cols[0], a[i] - 15), SENSOR_NAMES[i], "regular", size - 2, SOFT, "mm")
        c.text((cols[0], a[i] + 17), "%.1f m" % dist[i], "heavy", size + 2, INK, "mm")
        best = prob[i] == prob.max()
        c.dot((cols[2], o[i]), 66, SENSOR[i] if best else CARD, SENSOR[i], 5)
        c.text((cols[2], o[i] - 15), ("Left", "Straight", "Right")[i], "regular", size - 2, CARD if best else SOFT, "mm")
        c.text((cols[2], o[i] + 17), "%.0f %%" % (100 * prob[i]), "heavy", size + 4, CARD if best else INK, "mm")
    return prob


def code(c, xy, lines, size=26, lead=1.5, highlight=None):
    """Lines of the repo's own code, lightly coloured."""
    import keyword
    import re
    x, y = xy
    for i, s in enumerate(lines):
        yy = y + i * size * lead
        if highlight is not None and i in highlight:
            c.box(x - 14, yy - 5, c.w - x + 14, yy + size * 1.3, (10, 140, 132, 30), r=8)
        xx = x
        for part in re.findall(r"#.*|\s+|\w+|[^\w\s]", s):
            col = MUTED if part[0] == "#" else CRASH if keyword.iskeyword(part) else BLUE if part[0].isdigit() else INK
            c.text((xx, yy), part, "mono", size, col)
            xx += c.width(part, "mono", size)

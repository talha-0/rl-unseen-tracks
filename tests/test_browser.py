"""The JavaScript car must drive the same laps as the Python one."""
import json
import shutil
import subprocess

import pytest

from page_data import page_data
from replay import load_net
from rl.env import Cars
from rl.evaluate import greedy
from rl.middle import StayInMiddle
from rl.policy import open_side_rule
from rl.track import make_track

# a real sketch from someone using the page, in metres on the 200 m wide drawing area
SPIKY = [[round((x - 1646) * 200 / 327, 1), round((402 - y) * 200 / 327, 1)] for x, y in (
    (1758, 262), (1757, 322), (1804, 270), (1826, 368), (1862, 280), (1885, 287), (1893, 220), (1880, 175), (1855, 172),
    (1762, 226), (1757, 205), (1725, 188), (1690, 200), (1660, 235), (1662, 270), (1690, 290), (1735, 290), (1755, 275))]

JS = """
const C = require("./site/car.js"), D = JSON.parse(require("fs").readFileSync(0));
const out = [];
for (const tr of D.tracks) for (const mirror of [false, true]) for (const width of [8, 6]) for (const who of ["1", "5", "50", "rule", "middle"]) {
  const t = C.buildTrack(tr.center, width, mirror), car = C.newCar(t);
  while (car.state === "driving" && car.steps < 700) {
    const d = C.sense(t, car, D.car), p = !D.nets[who] ? null : C.think(D.nets[who], d, D.car);
    C.step(t, car, p ? p.indexOf(Math.max(...p)) : C.rule(d, who === "middle" ? D.middle : D.threshold), D.car);
  }
  out.push([tr.id, mirror, width, who, car.state, car.steps]);
}
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_browser_car_matches_python():
    data = page_data()
    js = json.loads(subprocess.run(["node", "-e", JS], input=json.dumps(data), capture_output=True, text=True, check=True).stdout)
    assert len(js) == 6 * 2 * 2 * 5
    acts = {k: greedy(load_net(int(k), 6)) for k in ("1", "5", "50")}
    acts["rule"] = lambda d: open_side_rule(d, data["threshold"])
    acts["middle"] = StayInMiddle(data["middle"], 0)
    for tid, mirror, width, who, state, steps in js:
        env = Cars([make_track(tid, width=float(width), mirror=mirror)], 1, 0, jitter=False)
        for n in range(1, 701):
            _, crashed = env.step(acts[who](env.sense()))
            if crashed[0] or env.last_progress[0] >= env.length[0]:
                break
        assert (state, steps) == ("crashed" if crashed[0] else "finished", n), (tid, mirror, width, who)


DRAWN = """
const C = require("./site/car.js"), D = JSON.parse(require("fs").readFileSync(0));
const loop = (f, n = 90) => Array.from({length: n}, (_, i) => f(2 * Math.PI * i / n));
const shapes = {
  oval: loop(a => [40 * Math.cos(a), 28 * Math.sin(a)]),
  clockwise: loop(a => [40 * Math.cos(a), -28 * Math.sin(a)]),
  shaky: loop(a => [(38 + 1.5 * Math.sin(23 * a)) * Math.cos(a), (30 + 1.5 * Math.cos(31 * a)) * Math.sin(a)]),
  bean: loop(a => [(34 + 9 * Math.cos(2 * a + 1)) * Math.cos(a), (34 + 9 * Math.cos(2 * a + 1)) * Math.sin(a)]),
  spiky: %s,
  corners: [[-40, -30], [40, -30], [40, 30], [-40, 30]],
  eight: loop(a => [45 * Math.sin(a), 35 * Math.sin(2 * a)]),
  tiny: loop(a => [6 * Math.cos(a), 6 * Math.sin(a)]),
  thin: loop(a => [48 * Math.cos(a), 4 * Math.sin(a)]),
  tap: [[0, 0]], nothing: [], same_spot: [[1, 1], [1, 1], [1, 1], [1, 1]],
};
const out = {};
for (const [name, pts] of Object.entries(shapes)) {
  const r = C.trackFromDrawing(pts, D.track);
  out[name] = r;
  if (r.error) continue;
  const t = C.buildTrack(r.center, 8, false);
  r.drives = {};
  for (const who of ["50", "rule"]) {
    const car = C.newCar(t);
    while (car.state === "driving" && car.steps < 1500) {
      const d = C.sense(t, car, D.car), p = who === "rule" ? null : C.think(D.nets[who], d, D.car);
      C.step(t, car, p ? p.indexOf(Math.max(...p)) : C.rule(d, D.threshold), D.car);
    }
    r.drives[who] = [car.state, car.steps];
  }
}
console.log(JSON.stringify(out));
""".replace("%s", json.dumps(SPIKY), 1)


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_drawn_tracks():
    import numpy as np
    from page_data import DRAW_RADIUS
    from rl.track import Track, curvature
    data = page_data()
    out = json.loads(subprocess.run(["node", "-e", DRAWN], input=json.dumps(data), capture_output=True, text=True, check=True).stdout)
    for name in ("oval", "clockwise", "shaky", "bean", "corners", "spiky"):
        assert "error" not in out[name], (name, out[name])
        c = np.array(out[name]["center"])
        assert len(c) >= 256
        assert 1 / np.abs(curvature(c)).max() >= DRAW_RADIUS * 0.99, name
        for who, act in (("50", greedy(load_net(50, 6))), ("rule", lambda d: open_side_rule(d, data["threshold"]))):
            env = Cars([Track(c, 8.0)], 1, 0, jitter=False)
            for n in range(1, 1501):
                _, crashed = env.step(act(env.sense()))
                if crashed[0] or env.last_progress[0] >= env.length[0]:
                    break
            assert out[name]["drives"][who] == ["crashed" if crashed[0] else "finished", n], (name, who)
        assert out[name]["drives"]["rule"][0] == "finished", name
    assert curvature(np.array(out["clockwise"]["center"])).sum() < 0      # keeps the direction it was drawn in
    for name in ("eight", "tiny", "thin", "tap", "nothing", "same_spot"):
        assert out[name].get("error"), name
    # the road must follow a spiky drawing, not turn it into a blob
    q = np.array(SPIKY + SPIKY[:1], float)
    line = np.concatenate([a + (b - a) * np.linspace(0, 1, 60)[:, None] for a, b in zip(q, q[1:])])
    away = np.linalg.norm(line[:, None] - np.array(out["spiky"]["center"])[None], axis=2).min(1)
    assert away.mean() < 3 and away.max() < 20
    assert "cross" in out["eight"]["error"]
    assert "bigger" in out["tiny"]["error"]

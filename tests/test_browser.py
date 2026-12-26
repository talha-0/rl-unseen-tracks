"""The JavaScript car must drive the same laps as the Python one."""
import json
import shutil
import subprocess

import pytest

from page_data import page_data
from replay import load_net
from rl.env import Cars
from rl.evaluate import greedy
from rl.policy import open_side_rule
from rl.track import make_track

JS = """
const C = require("./site/car.js"), D = JSON.parse(require("fs").readFileSync(0));
const out = [];
for (const tr of D.tracks) for (const mirror of [false, true]) for (const width of [8, 6]) for (const who of ["1", "5", "50", "rule"]) {
  const t = C.buildTrack(tr.center, width, mirror), car = C.newCar(t);
  while (car.state === "driving" && car.steps < 700) {
    const d = C.sense(t, car, D.car), p = who === "rule" ? null : C.think(D.nets[who], d, D.car);
    C.step(t, car, p ? p.indexOf(Math.max(...p)) : C.rule(d, D.threshold), D.car);
  }
  out.push([tr.id, mirror, width, who, car.state, car.steps]);
}
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_browser_car_matches_python():
    data = page_data()
    js = json.loads(subprocess.run(["node", "-e", JS], input=json.dumps(data), capture_output=True, text=True, check=True).stdout)
    assert len(js) == 6 * 2 * 2 * 4
    acts = {k: greedy(load_net(int(k), 6)) for k in ("1", "5", "50")}
    acts["rule"] = lambda d: open_side_rule(d, data["threshold"])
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
    while (car.state === "driving" && car.steps < 900) {
      const d = C.sense(t, car, D.car), p = who === "rule" ? null : C.think(D.nets[who], d, D.car);
      C.step(t, car, p ? p.indexOf(Math.max(...p)) : C.rule(d, D.threshold), D.car);
    }
    r.drives[who] = [car.state, car.steps];
  }
}
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_drawn_tracks():
    import numpy as np
    from rl.track import MIN_RADIUS, Track, curvature
    data = page_data()
    out = json.loads(subprocess.run(["node", "-e", DRAWN], input=json.dumps(data), capture_output=True, text=True, check=True).stdout)
    for name in ("oval", "clockwise", "shaky", "bean", "corners"):
        assert "error" not in out[name], (name, out[name])
        c = np.array(out[name]["center"])
        assert len(c) == 256
        assert 1 / np.abs(curvature(c)).max() >= MIN_RADIUS * 0.99, name
        for who, act in (("50", greedy(load_net(50, 6))), ("rule", lambda d: open_side_rule(d, data["threshold"]))):
            env = Cars([Track(c, 8.0)], 1, 0, jitter=False)
            for n in range(1, 901):
                _, crashed = env.step(act(env.sense()))
                if crashed[0] or env.last_progress[0] >= env.length[0]:
                    break
            assert out[name]["drives"][who] == ["crashed" if crashed[0] else "finished", n], (name, who)
        assert out[name]["drives"]["rule"][0] == "finished", name
    assert curvature(np.array(out["clockwise"]["center"])).sum() < 0      # keeps the direction it was drawn in
    for name in ("eight", "tiny", "thin", "tap", "nothing", "same_spot"):
        assert out[name].get("error"), name
    assert "cross" in out["eight"]["error"]
    assert "bigger" in out["tiny"]["error"]

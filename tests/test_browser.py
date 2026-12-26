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

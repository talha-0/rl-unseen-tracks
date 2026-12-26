"""What the page needs: a few tracks, three networks and the car's constants."""
import json

import scenes as Z
from replay import load_net
from rl.track import make_track

DRAW_RADIUS = 7.5        # drawn tracks may bend tighter than training ones, the car itself needs 6.7 m
TRACKS = (6000, 900006, 900008, 900012, 900016, 900022)


def page_data():
    nets = {}
    for k in (1, 5, 50):
        w1, b1, w2, b2 = [p.detach().numpy().astype(float).tolist() for p in load_net(k, Z.SHOW).parameters()]
        nets[str(k)] = dict(w1=w1, b1=b1, w2=w2, b2=b2)
    meta = Z.SUMMARY["meta"]
    return dict(tracks=[dict(id=i, center=[[round(float(v), 7) for v in p] for p in make_track(i).center]) for i in TRACKS],
                nets=nets, car=meta["car"], track=dict(meta["track"], draw_radius=DRAW_RADIUS), threshold=meta["rule"]["threshold"],
                middle=json.load(open("results/middle.json"))["chosen"]["threshold"])


if __name__ == "__main__":
    print(json.dumps(page_data()))

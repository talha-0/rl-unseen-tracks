"""results/*.csv -> results/summary.json and results/summary.md"""
import csv
import json
from collections import defaultdict

import numpy as np

SETS = ("trained on", "unseen", "mirrored", "narrow")
NAMES = {"1": "Trained on 1 track", "5": "Trained on 5 tracks", "50": "Trained on 50 tracks",
         "untrained": "Untrained network", "rule": "Fixed rule: steer to the open side"}


def main():
    groups = defaultdict(list)
    for r in csv.DictReader(open("results/runs.csv")):
        groups[r["setup"], r["test_set"], r["action"]].append(r)
    out = {}
    for (setup, name, mode), rows in groups.items():
        fin, laps = [int(r["finished"]) for r in rows], [int(r["laps"]) for r in rows]
        rate = [f / n for f, n in zip(fin, laps)]
        out.setdefault(setup, {}).setdefault(name, {})[mode] = {
            "networks": len(rows), "finished": sum(fin), "laps": sum(laps), "rate": sum(fin) / sum(laps),
            "perfect_networks": sum(x == 1 for x in rate), "worst_network": min(rate), "median_network": float(np.median(rate)),
            "mean_lap_share": float(np.mean([float(r["mean_lap_share"]) for r in rows]))}

    # one-track networks: did they learn their own track, and what did that track look like?
    own = {r["seed"]: int(r["finished"]) for r in groups["1", "trained on", "most likely"]}
    right = {r["seed"]: float(r["right_turning_share"]) for r in csv.DictReader(open("results/training_tracks.csv")) if r["n_tracks"] == "1"}
    one = []
    for r in groups["1", "unseen", "most likely"]:
        s = r["seed"]
        mir = next(int(x["finished"]) for x in groups["1", "mirrored", "most likely"] if x["seed"] == s)
        nar = next(int(x["finished"]) for x in groups["1", "narrow", "most likely"] if x["seed"] == s)
        one.append({"seed": int(s), "finished_own_track": bool(own[s]), "right_turning_share": right[s],
                    "unseen": int(r["finished"]), "mirrored": mir, "narrow": nar})
    meta = json.load(open("results/meta.json"))
    json.dump({"meta": meta, "setups": out, "one_track_networks": one}, open("results/summary.json", "w"), indent=1)

    md = []
    for mode in ("most likely", "sampled"):
        md += ["### Action: %s" % mode, "", "| | " + " | ".join(SETS) + " |", "|---" * (len(SETS) + 1) + "|"]
        for setup in ("1", "5", "50", "rule", "untrained"):
            cells = []
            for name in SETS:
                c = out.get(setup, {}).get(name, {}).get(mode)
                cells.append("" if c is None else "%.1f %% (%d of %d)" % (100 * c["rate"], c["finished"], c["laps"]))
            if any(cells):
                md.append("| %s | %s |" % (NAMES[setup], " | ".join(cells)))
        md.append("")
    md += ["### Networks that finished every lap of the test (most likely action)", "",
           "| | unseen | mirrored | narrow | worst network, unseen |", "|---|---|---|---|---|"]
    for setup in ("1", "5", "50"):
        c = [out[setup][n]["most likely"] for n in SETS[1:]]
        md.append("| %s | %s | %.0f %% |" % (NAMES[setup], " | ".join("%d of %d" % (x["perfect_networks"], x["networks"]) for x in c), 100 * c[0]["worst_network"]))
    md += ["", "### The 1-track networks, sorted by how much of their track bends right", "",
           "| seed | track bends right | finished own track | unseen | mirrored | narrow |", "|---|---|---|---|---|---|"]
    for r in sorted(one, key=lambda r: r["right_turning_share"]):
        md.append("| %d | %.0f %% | %s | %d | %d | %d |" % (r["seed"], 100 * r["right_turning_share"], "yes" if r["finished_own_track"] else "no", r["unseen"], r["mirrored"], r["narrow"]))
    open("results/summary.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

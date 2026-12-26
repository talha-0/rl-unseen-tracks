"""Build the page in docs/ from the saved results.

    python build_site.py
"""
import html
import json
import os
import shutil

from PIL import Image, ImageDraw

import draw as D
import scenes as Z
from page_data import page_data

REPO = "https://github.com/talha-0/rl-unseen-tracks"
SITE = "https://talha-0.github.io/rl-unseen-tracks/"
SETS = ("unseen", "mirrored", "narrow")
FIGS = (("1_network", "A real sensor reading going through the trained network"),
        ("2_scoring", "The training track with its checkpoints and the points rule"),
        ("3_corner", "One corner tried with two different first moves"),
        ("4_crowd", "250 cars after 10, 20, 30 and 150 updates"),
        ("6_new_track", "The one-track car crashing on a new track that the 50-track car finishes"),
        ("7_results", "Laps finished by each of the 90 networks"))


def pct(x):
    """One decimal, but never round a miss up to 100."""
    s = "%.1f" % (100 * x)
    return "99.9" if s == "100.0" and x < 1 else s


def preview():
    c = D.Canvas(1200, 630)
    v = D.View.fit(c, (560, 10, 1200, 620), Z.new_track())
    D.track(v, Z.new_track())
    a, b = Z.lap(1, "new"), Z.lap(50, "new")
    n = Z.end_of(a)
    c.line(v(b["pos"][:Z.end_of(b), 0]), D.GOOD, 4)
    c.line(v(a["pos"][:n, 0]), D.CRASH, 5)
    D.car(v, a["pos"][n - 1, 0], a["heading"][n - 1, 0], D.CRASH, 1.6)
    for i, s in enumerate(("Did it learn", "to drive, or", "learn one track?")):
        c.text((56, 110 + i * 78), s, "heavy", 62)
    c.text((58, 390), "Reinforcement learning, tested", "regular", 31, D.SOFT)
    c.text((58, 432), "on tracks it has never seen", "regular", 31, D.SOFT)
    c.image().save("docs/preview.png")


def favicon():
    shutil.copy("site/favicon.svg", "docs/favicon.svg")
    k = 12
    img = Image.new("RGB", (64 * k, 64 * k), D.PAPER)
    d = ImageDraw.Draw(img)
    d.ellipse([7 * k, 13 * k, 57 * k, 53 * k], fill=(70, 82, 90))
    d.ellipse([17 * k, 23 * k, 47 * k, 43 * k], fill=D.PAPER)
    d.ellipse([37.5 * k, 13.5 * k, 54.5 * k, 30.5 * k], fill=(255, 255, 255))
    d.ellipse([40.5 * k, 16.5 * k, 51.5 * k, 27.5 * k], fill=D.GOOD)
    img.resize((64, 64), Image.LANCZOS).save("docs/favicon.png")
    img.resize((180, 180), Image.LANCZOS).save("docs/favicon-180.png")


def main():
    s, an = Z.SUMMARY["setups"], json.load(open("results/analysis.json"))
    cfg, seeds = Z.SUMMARY["meta"]["config"], Z.SUMMARY["meta"]["seeds"]
    rows = []
    for key, name in (("1", "Trained on 1 track"), ("5", "Trained on 5 tracks"), ("50", "Trained on 50 tracks"),
                      ("rule", "Fixed rule: turn to the side with more room"), ("untrained", "Untrained network")):
        cells = "".join('<td class="n">%s%%</td>' % pct(s[key][t]["most likely"]["rate"]) for t in SETS)
        rows.append("    <tr><td>%s</td>%s</tr>" % (name, cells))
    one = Z.SUMMARY["one_track_networks"]
    never = [r for r in one if r["finished_own_track"] and r["mirrored"] == 0]
    failed_own = [r for r in one if not r["finished_own_track"]]
    offs = {k: sum(r["mean_offset"] for r in an["networks"] if r["n_tracks"] == k) / seeds for k in (1, 5, 50)}
    lo, hi = an["narrow_difference_in_laps_of_100"]["50 minus 1"][1:]
    findings = [
        "<p><b>One track was usually enough.</b> %d of %d one-track networks finished all 100 new tracks. The missing laps come from "
        "four networks: %d never managed its own track, and %d finished their own track but then failed all 100 mirrored ones.</p>"
        % (s["1"]["unseen"]["most likely"]["perfect_networks"], seeds, len(failed_own), len(never)),
        "<p><b>What those %d had missed was turning right.</b> All loops are driven counterclockwise, and their training tracks had only gentle "
        "right bends. The one in the video never turned right once on its own lap. A few other networks learned right turns from similar tracks, so "
        "a gentle track makes this more likely, not certain. With 5 or 50 training tracks it did not happen.</p>" % len(never),
        "<p><b>More tracks did not fix narrower roads.</b> The trained networks drive about 1.5 m off the middle (%.1f, %.1f and %.1f m for 1, 5 and "
        "50 tracks), against %.2f m for the fixed rule. Points come from checkpoints and crashes, so nothing rewards leaving room. "
        "The 50-track networks did worst here, but the difference from one track is uncertain (95%% interval %.0f to %+.0f laps of 100).</p>"
        % (offs[1], offs[5], offs[50], an["rule"]["mean_offset"], lo, hi),
        "<p><b>A simple rule matched or beat them all.</b> Turning to whichever side has more room finished every lap on all three tests, with no training.</p>"]
    mid = json.load(open("results/middle.json"))
    cols = (("8 m road", "width 8 noise 0"), ("6 m", "width 6 noise 0"), ("5 m", "width 5 noise 0"), ("4 m", "width 4 noise 0"),
            ("Error 1 m", "width 8 noise 1"), ("Error 3 m", "width 8 noise 3"))
    mrows = ["    <tr><th>Driver</th>%s</tr>" % "".join('<th class="n">%s</th>' % c for c, _ in cols)]
    for key, name in (("1", "Trained on 1 track"), ("5", "Trained on 5 tracks"), ("50", "Trained on 50 tracks"), ("rule", "Fixed rule"), ("middle", "Stay in the middle")):
        q = mid["results"][key]
        mrows.append("    <tr><td>%s</td>%s</tr>" % (name, "".join('<td class="n">%s%%</td>' % pct(q[c]["finished"] / q[c]["laps"]) for _, c in cols)))
    assert mid["chosen"]["damping"] == 0, "the page describes the driver without damping"
    fill = {"REPO": REPO, "SITE": SITE, "NETS": str(3 * seeds), "SEEDS": str(seeds), "SHOW": str(Z.SHOW),
            "DECISIONS": "%.1f" % (cfg["cars"] * cfg["steps"] * cfg["updates"] / 1e6), "ROWS": "\n".join(rows), "MIDDLE": "\n".join(mrows), "MID_T": "%g" % mid["chosen"]["threshold"],
            "MID_OFF": "%.2f" % mid["results"]["middle"]["width 8 noise 0"]["offset"],
            "FINDINGS": "\n".join("  " + f for f in findings),
            "FIGS": "\n".join('    <a href="%s.png"><img src="%s.png" alt="%s" width="1080" height="1350" loading="lazy"></a>' % (f, f, a) for f, a in FIGS),
            "CODE": html.escape("\n".join(Z.source("rl/learn.py", "points = (points - points.mean())", "opt.step()"))),
            "CAR_JS": open("site/car.js").read(), "DATA": json.dumps(page_data(), separators=(",", ":"))}
    page = open("site/template.html").read()
    for k, v in fill.items():
        page = page.replace("{{%s}}" % k, v)
    assert "{{" not in page, "unfilled placeholder"
    os.makedirs("docs", exist_ok=True)
    open("docs/index.html", "w").write(page)
    open("docs/.nojekyll", "w").close()
    for f in ["media/rl_unseen_tracks.mp4", "media/thumbnail.png"] + ["media/figures/%s.png" % f for f, _ in FIGS]:
        shutil.copy(f, "docs/")
    preview()
    favicon()


if __name__ == "__main__":
    main()

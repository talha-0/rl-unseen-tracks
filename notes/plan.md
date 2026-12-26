# Build plan

Goal: build and measure the project in [design.md](design.md). Each task ends with passing checks, a commit and a push.

Stack: Python 3.9+, numpy (simulator), PyTorch (network), Pillow and ffmpeg (visuals), pytest.

## Rules for every task

- Every number shown comes from a run saved in `results/`.
- Test tracks (ids 900000 to 900099) are used only by the final evaluation. Tuning uses validation tracks (ids 800000 to 800049). Training seed `i` uses ids `1000*i` onward.
- Results that go against the expected story are reported as they are.

## Cases most likely to cause trouble

1. A generated track that crosses itself or has overlapping lanes: must be rejected.
2. Progress across the start line: must wrap, not jump back a lap.
3. A car that crashes: must score -5 once, then restart on its own track.
4. A return cut off by the end of a batch: must not be used for learning.
5. The browser version drifting from the Python one: must be compared step by step.

## Tasks

- [x] 1. `rl/track.py`: `make_track(track_id, width=8.0, mirror=False) -> Track`. Tests: same id gives the same track; tightest radius at least 10 m; no overlapping lanes; mirrored track turns the other way.
- [x] 2. `rl/env.py`: `Cars(tracks, n_cars, seed)` with `reset()`, `sense()`, `step(actions)`. Tests: sensor distances on a known circle; checkpoint reward; wrap at the start line; crash scores -5 once.
- [x] 3. `rl/policy.py`, `rl/learn.py`: `make_net()`, `reward_to_go(rewards, crashed, gamma)`, `train(track_ids, seed, cfg)`. Tests: returns stop at a crash; cut-off returns are masked; training improves one easy track.
- [x] 4. `tune.py`: settings tried on validation tracks only, all logged to `results/tuning.csv`. Freeze the settings.
- [ ] 5. `run_experiments.py`, `summarize.py`: all setups, baselines and test sets to `results/`.
- [ ] 6. `render_figures.py`: sensors, network, checkpoints, one corner rewound, learning curves, results.
- [ ] 7. `render_video.py`: vertical video and thumbnail from the saved runs.
- [ ] 8. `build_site.py`: page with the video, results and the trained car driving in the browser. Compare the browser and Python runs.
- [ ] 9. README, final decision log, post draft with every number traced to a results file.

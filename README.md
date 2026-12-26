# Did the car learn to drive, or learn one track?

A small neural network learns to steer a car by trial and error. Nobody tells it when to turn: it gets a point for each new checkpoint and loses five for hitting a wall. That demo is common, so this repo asks the next question: what happens on a track it has never seen, and does training on more tracks help?

The page lets you put the trained networks on the test tracks, or draw your own track and watch them drive it. The road follows your drawing and is rounded only where the car could not turn. It is in `docs/` and needs no server: open `docs/index.html`.

![A one-track car hitting the wall on a new track that a 50-track car finishes](media/figures/6_new_track.png)

## Results

90 networks, 30 for each training setup, all with 7.5 million decisions of practice. Each was tested on 100 new tracks, the same 100 mirrored, and the same 100 narrowed from 8 m to 6 m. Laps finished without touching a wall:

| | New tracks | Mirrored | Narrower |
|---|---|---|---|
| Trained on 1 track | 2763 of 3000 (92.1%) | 2603 of 3000 (86.8%) | 1895 of 3000 (63.2%) |
| Trained on 5 tracks | 3000 of 3000 | 2999 of 3000 | 2028 of 3000 (67.6%) |
| Trained on 50 tracks | 3000 of 3000 | 2998 of 3000 | 1283 of 3000 (42.8%) |
| Fixed rule: turn to the side with more room | 100 of 100 | 100 of 100 | 100 of 100 |
| Untrained network | 0 of 3000 | 86 of 3000 (2.9%) | 0 of 3000 |

What I take from this:

- **One track was usually enough.** 26 of 30 one-track networks finished every new track. I expected a wider gap.
- **When it failed, it had not learned right turns.** All loops run counterclockwise. Three networks finished their own track and then failed all 100 mirrored ones. Their training tracks had only gentle right bends, and one of them (seed 6, the one in the video) never turned right on its own lap. A few others did learn right turns from similar tracks. A fourth network never managed its own track, which is a failure to learn, not to generalize.
- **Five tracks fixed that.** Every 5-track and 50-track network finished all 100 new tracks.
- **More tracks did not fix narrower roads.** The networks drive about 1.5 m off the middle, against 0.35 m for the fixed rule, and nothing in the points rewards leaving room. The 50-track networks did worst, but the gap to the one-track networks is uncertain (95% bootstrap interval -43 to +3 laps of 100).
- **The task does not need learning.** The fixed rule finished everything. The interesting part is what the training did and did not pick up.

The full tables, including actions sampled from the network instead of the most likely one, are in [results/summary.md](results/summary.md). With sampled actions the narrow road results are much worse (5% to 20%).

## Do you need learning for this?

No. A driver with no learning and one job, stay in the middle, beats every network. It sees the same three distances and turns toward the side with more room until left and right are within 1.5 m of each other ([rl/middle.py](rl/middle.py), tuned on the validation tracks). Laps finished on the 100 test tracks:

| | 8 m road | 6 m | 5 m | 4 m | sensor error 1 m | sensor error 3 m |
|---|---|---|---|---|---|---|
| Trained on 1 track | 92.1% | 63.2% | 10.4% | 0.0% | 91.4% | 66.8% |
| Trained on 5 tracks | 100.0% | 67.6% | 6.7% | 0.0% | 99.9% | 72.1% |
| Trained on 50 tracks | 100.0% | 42.8% | 1.8% | 0.0% | 99.9% | 61.2% |
| Fixed rule (threshold 3 m) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Stay in the middle (threshold 1.5 m) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

Sensor error is random error added to every distance on the 8 m road. The middle driver stays 0.15 m from the centre on average, the networks about 1.5 m. Full table: [results/middle.md](results/middle.md), made by `compare_middle.py`.

So for this problem, with exact distances handed to the car, a two-line rule is the right tool and machine learning is not. There is also no computer vision here: nothing is read from an image. Learning would start to matter if the distances had to be worked out from a camera, or if nobody could write the rule down. This repo does not test that.

## How it works

| | |
|---|---|
| Car | constant 10 m/s, 10 decisions a second, turns 0.15 rad per decision |
| Sees | distance to the wall 45 degrees left, ahead and 45 degrees right |
| Does | turn left, go straight or turn right |
| Points | +1 per new checkpoint (about every 8 m), -5 for a crash |
| Network | 3 inputs, 16 hidden units, 3 probabilities (PyTorch) |
| Learning | policy gradient (REINFORCE), 250 cars sharing one network, 150 updates |

![Three distances going through the trained network](media/figures/1_network.png)

The part that learns, from [rl/learn.py](rl/learn.py):

```python
p = net(x)
chosen = p.gather(1, act[:, None])[:, 0]
loss = -(points * chosen.log()).mean()
```

`points` is what each decision earned afterwards, scaled so the average is zero. Decisions that did better than average become more likely.

## Keeping the test fair

- Settings were tuned on 50 validation tracks. The 100 test tracks were not used until the settings were frozen ([results/tuning.csv](results/tuning.csv)).
- Every setup gets the same number of decisions, so more tracks does not mean more practice.
- Every training seed has its own tracks, so one lucky track cannot decide the result.
- The reasons given above come from [analyze.py](analyze.py), written after seeing the results. They are explanations, not a second test.

Every decision, with its reason, is in [notes/decisions.md](notes/decisions.md).

## Run it

Python 3.9 or newer, and `ffmpeg` for the video. There is no dataset: the tracks are generated from fixed ids, so the same code gives the same tracks.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

| What | Command |
|---|---|
| Tests | `.venv/bin/python -m pytest` |
| Train and test all 90 networks (about 5 minutes on an M4 Pro) | `.venv/bin/python run_experiments.py` |
| Result tables | `.venv/bin/python summarize.py` |
| Why some failed | `.venv/bin/python analyze.py` |
| Networks against the stay-in-the-middle driver | `.venv/bin/python compare_middle.py` |
| Figures | `.venv/bin/python render_figures.py` |
| Video and thumbnail | `.venv/bin/python render_video.py` |
| Web page | `.venv/bin/python build_site.py` |

The saved networks are in `results/nets.npz`, with a snapshot every 5 updates. Exact numbers can shift slightly with other PyTorch or numpy versions or other processors.

## Why this question matters

K. Cobbe, O. Klimov, C. Hesse, T. Kim, J. Schulman, "Quantifying Generalization in Reinforcement Learning", https://arxiv.org/abs/1812.02341. They note that it is common in reinforcement learning to train and test in the same environments, built a game with generated levels to separate the two, and found that agents overfit to surprisingly large training sets.

A. Kendall et al., "Learning to Drive in a Day", https://arxiv.org/abs/1807.00412, taught a real car lane following with a reward that is also very plain: distance driven before the safety driver takes over.

## Limits

- A toy simulation: a car that is a point with constant speed, exact sensors, no other traffic.
- All tracks come from one generator, so "new" means new shapes of the same kind.
- One network size, one learning method. The numbers describe this setup, not reinforcement learning in general.

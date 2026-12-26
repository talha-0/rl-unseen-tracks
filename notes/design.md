# Design: does the car learn to drive, or learn one track?

Approved 2026-12-26.

## Intent

A car learns to steer by trial and error, with no instructions about when to turn. That demo is common. This project adds the question the demo usually skips: does the trained car cope with a track it has never seen, and does training on more tracks help?

It is a portfolio piece: a short vertical video, a public repo, and a page where the trained car drives in the browser.

## Goals

- Measure lap completion on unseen tracks after training on 1, 5 or 50 tracks, with the same amount of driving for each.
- Visuals that show exactly what was used: the real sensor readings, the real network weights, the real checkpoints, the real code and the real runs.
- A decision log that can be turned into a post.

## Not goals

- A realistic car model, a camera, speed control, or beating a known benchmark.
- A particular result. If one track is enough, or a one-line rule drives just as well, that is what gets reported.

## Setup

| Part | Value |
|---|---|
| Car | constant 10 m/s, 10 decisions a second, so 1 m per decision |
| Actions | turn left, go straight, turn right (a turn is 0.15 rad per decision, radius about 6.7 m) |
| Sensors | 3 distances to the wall: 45 degrees left, ahead, 45 degrees right, capped at 40 m |
| Crash | car centre closer than 0.8 m to a wall |
| Track | random closed loop, driven counterclockwise, 8 m wide, tightest centre line radius 10 m |
| Checkpoints | about every 8 m along the centre line |
| Reward | +1 for each new checkpoint, -5 for a crash |
| Network | PyTorch, 3 inputs, 16 hidden units, 3 action probabilities |
| Learning | policy gradient (REINFORCE) on discounted reward-to-go, Adam |
| Crowd | 250 cars sharing one network |

## Experiment

- Train on 1, 5 or 50 tracks. 30 training seeds each (raised from 10 before any test run, see the decision log). Every seed gets its own tracks, and its 1-track set is inside its 5-track set, which is inside its 50-track set.
- Every run gets the same number of car decisions. A car that crashes goes back to the start line of its track.
- Test: one lap from the start line, taking the most likely action. Sampled actions are reported too.
- Test sets: the car's own training tracks, 100 unseen tracks, the same 100 mirrored (so mostly right turns), and the same 100 narrowed from 8 m to 6 m.
- Measures: laps finished, and how much of the lap was driven before a crash.
- Baselines: an untrained network, and a fixed rule that steers toward the more open side.
- Settings are tuned on 50 separate validation tracks. The test tracks are not used until the settings are frozen.

## Approaches considered

- A. One track against many, same driving budget. Chosen: it shows whether variety is what helps.
- B. One track only, then new ones. Simpler, but shows a failure without showing a fix.
- C. Camera image instead of 3 distances. Slower to train and harder to explain.

## Real-world tie-in

Cobbe et al., "Quantifying Generalization in Reinforcement Learning" (https://arxiv.org/abs/1812.02341), point out that RL agents are usually tested on the same environments they trained on, and use generated levels to separate training from testing. This project asks the same question at toy scale.

# Decision log

What was decided, when, and why. Newest at the bottom.

| Date | Decision | Why |
|---|---|---|
| 2026-12-26 | Ask whether the car copes with unseen tracks | "A car learns to drive" is a common demo. Testing on new tracks gives it a measured answer |
| 2026-12-26 | Compare 1, 5 and 50 training tracks | Shows whether variety is what helps, not only that one track falls short |
| 2026-12-26 | Same number of car decisions for every setup | Otherwise more tracks would also mean more practice |
| 2026-12-26 | Every training seed gets its own tracks | One lucky or unlucky track cannot decide the result |
| 2026-12-26 | Fix the test tracks before training, tune on other tracks | Tuning on the test tracks would make the score meaningless |
| 2026-12-26 | Add mirrored and narrower test tracks | All training loops run counterclockwise, so right turns are the likely weak spot |
| 2026-12-26 | Add an untrained network and a fixed steering rule | If a simple rule drives as well, readers should know |
| 2026-12-26 | Constant speed, 3 sensors, 3 actions | Small enough to show every number on screen |
| 2026-12-26 | Learner settings frozen: learning rate 0.03, discount 0.95, entropy bonus 0.01, 150 updates (7.5 million decisions) | Best average over the 1-track and 50-track setups on validation tracks. Discount 0.98 tied. All tries are in `results/tuning.csv` |
| 2026-12-26 | Keep a small entropy bonus | Without it, one of three 1-track tuning runs finished 0 of 50 validation laps |
| 2026-12-26 | Stay at 150 updates | Doubling to 300 did not help the 1-track runs on validation tracks (91% of laps against 92%) |
| 2026-12-26 | 30 training seeds instead of 10 | On validation tracks 5 of 6 one-track runs were perfect and 1 finished about half. A failure that rare needs more runs to measure. Changed before the test tracks were used |

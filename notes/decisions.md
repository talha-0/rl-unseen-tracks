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
| 2026-12-26 | Results came in: 1-track networks finished 92.1% of unseen laps, 5-track and 50-track networks 100% | 26 of 30 one-track networks were perfect, so one track is usually enough here. The failures are concentrated in 4 networks. Reported that way |
| 2026-12-26 | Separate "did not learn" from "did not transfer" | Network 0 could not finish its own track. Networks 6, 18 and 27 finished theirs and then failed all 100 mirrored tracks |
| 2026-12-26 | Look for causes after the test (`analyze.py`) and label it as explanation | Network 6 never turned right on its own lap. This was found after seeing results, so it is not a second test |
| 2026-12-26 | Report the narrow road result even though it goes against the expected story | 50-track networks finished 42.8% of narrow laps, 1-track networks 63.2%. The gap between them is uncertain (95% interval -43 to +3 laps of 100), so the claim is only that more tracks did not fix it |
| 2026-12-26 | Say plainly that the fixed rule finished every lap | "Turn to the side with more room" got 300 of 300. For this toy task learning was not needed, the point is what the learning did and did not pick up |
| 2026-12-26 | Use network 6 in the visuals | Clearest case of the failure. The visuals say it is one of 3 such networks out of 30, not the typical one |
| 2026-12-26 | Show lap counts instead of "100.0%" in the pictures | 2,999 of 3,000 rounds to 100.0%, which would hide a miss |
| 2026-12-26 | Show the finished count on screen for longer in the crowd scene | The first version showed 0 almost the whole time, which was misleading |
| 2026-12-26 | Test the browser car against the Python car | 96 laps, same outcome and same number of steps on each |
| 2026-12-26 | Compile the sensor code | About 4 times faster training with the same results, which made 30 seeds practical |
| 2026-12-26 | Let people draw their own track on the page | The project asks what happens on unseen tracks, and nothing is less seen than one a visitor just drew |
| 2026-12-26 | Smooth drawings to the training tracks' limits, refuse loops that cross or are too small | A bend tighter than the car can turn would make every driver fail and say nothing about learning. Drawn tracks are not counted in the results |
| 2026-12-26 | Drawn tracks follow the drawing: round only the bends the car cannot take (7.5 m, the car needs 6.7 m), then nudge the road back toward the line | The first version smoothed the whole loop until every bend was 10 m, which turned a spiky sketch into a blob. A real sketch is now a test |
| 2026-12-26 | Bigger drawing area, 200 m wide instead of 120 m | A finger sketch has detail that an 8 m road cannot show on a small map |
| 2026-12-26 | Add a stay-in-the-middle driver with no learning, tuned on validation tracks only | To answer plainly whether this problem needs learning. Damping was tried and not needed |
| 2026-12-26 | Test everyone on roads down to 4 m and with sensor error up to 3 m | The first tests could not separate the two rules from each other, both finished everything. They still do, and the networks fall to 0% at 4 m |
| 2026-12-26 | Say in the README, site and post that this problem does not need machine learning | That is what the numbers show. There is no computer vision in this project at all, the car is given exact distances |

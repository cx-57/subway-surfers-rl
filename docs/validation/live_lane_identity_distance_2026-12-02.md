# Live player lane, obstacle ID, and obstacle lane review

Three controlled Chrome gameplay runs on December 2, 2026 were captured with
the current obstacle and player YOLO checkpoints, the current `LiveEngine`, and
the configured gameplay crop. The runs used LEFT/JUMP, RIGHT/JUMP, and
LEFT/RIGHT inputs. Two additional attempts produced one 11-frame gameplay clip
and one zero-frame capture; they are retained locally but excluded from the
three-run totals. Original screenshots, annotated videos, `states.jsonl`, and
input times are under ignored `models/evaluation/live_tracking_1796272732570419000/`
and `models/evaluation/live_tracking_1796272810908537000/`.

## Results from the three controlled runs

| Measure | Live result | Meaning |
| --- | --- | --- |
| Player lane | 84/84 gameplay frames had a player box; 77/84 had a provisional lane, with 68/84 screen estimates stable. | Video visibly shows center-to-left in both LEFT runs and center-to-right in the RIGHT run. The lane estimate followed those moves. Seven frames were left without a lane during transitions. This is not an independent frame-by-frame accuracy measure. |
| Obstacle identity | 19 obstacle IDs across 189 active track observations; 170 consecutive observations retained an ID; no within-ID class change and no ambiguous-association flag. | The approaching train in the RIGHT run retained ID 2 for 20 observed frames, including its first nearby crossing at 1.84 s. A ground barrier retained ID 5 for 26 observed frames. No manually labeled object identities exist to establish ID-switch accuracy. |
| Obstacle lane | 18 candidate-set changes across continuing IDs. Eight of 70 nearby obstacle observations had multiple lane candidates. | Video review found distant train boxes move across screen columns as they approach. The approaching middle-rail train in the RIGHT run was represented by `(0, 1)` when it first became nearby: the correct middle lane was retained, but a false left possibility remained. Unique physical-lane accuracy is not established. |
| Distance gate | 70/189 active obstacle observations were nearby, spanning 14 IDs. | The train/ramp gate requires box bottom ≥0.65 image height and width ≥0.12 image width; other classes require ≥0.55 and ≥0.06. These are screen-space proxies, not meters or collision time. |

The RIGHT run's ID 2 train was first seen at 0.00 s. Its first nearby frame was
1.84 s, with bottom 0.66 and width 0.16 of the image and lane candidates
`(0, 1)`. The same run's ID 5 ground barrier was first seen at 1.84 s and
first nearby at 4.20 s, with bottom 0.56 and width 0.11 and lane `(1,)`.
This shows why first detection, nearby crossing, and lane certainty must be
reported separately.

All three runs ended within a few seconds of gameplay; a collision or the HUD
disappearing stopped capture. The visible lane outcomes were checked in the
saved screenshots, while keyboard issue times alone were not treated as proof
of movement. An unseen identity switch between visually similar obstacles is
still possible. No percentage accuracy for the three tasks is justified from
these short, partially labeled trials.

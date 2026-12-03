# Player lanes, obstacle IDs, and obstacle lanes: distance-aware reevaluation

This is a review of the current code and retained observations, not a new
ground-truth accuracy benchmark. The three saved `engine_live` logs below were
recorded before the latest player movement work; their player lane and obstacle
track fields were measured from those logs. Distance means **screen-space
proximity**, never meters or time to collision. A train or ramp is "nearby" only
when box bottom is at least 65% of image height and width at least 12% of image
width. Other obstacle classes use 55% and 6%, respectively, plus the detector's
confidence threshold. The current pillar live threshold is 80%.

## Findings

| Area | Measured result | Interpretation |
| --- | --- | --- |
| Player lane | 9/9 selected visually reviewed lane samples match logged estimates (2 in roll clip, 7 in jump clip). | Selected development samples; no population accuracy estimate. Lane is a provisional screen-position estimate, including airborne frames. It does not verify ground contact. |
| Player lane availability | 808/1,131 logged frames have an estimated lane; player boxes occur in 960/1,131 frames. | Availability varies with occlusion and detection; this is not accuracy. Counts are from three recordings with 360, 289, and 482 logged states. |
| Obstacle lane | In six selected, visually reviewed train examples, the current candidate sets include the reviewed lane in 6/6. Three are ambiguous two-lane sets. | Candidate recall on selected examples is not unique-lane accuracy. Only one of the six train boxes passes the current train distance filter. |
| Obstacle identity | 299 distinct obstacle IDs in 1,131 logged frames; 2,674 links between observations of the same ID within 0.35 s; zero logged class changes across those links. | ID continuity is a proxy. Without per-object identity labels, ID-switch rate and fragmentation accuracy cannot be calculated. The tracker matches same-class boxes by predicted/current IoU, skips ambiguous matches, and expires tracks after 0.6 s. |
| Distance handling | Legacy `agent/pipeline.py` logs put 612 missed/stale track instances among 1,820 nearby IDs in the three recordings. Both perception engines now exclude `track.missed` from nearby selection (post-report source correction; local retest pending). | The stale count is a real legacy-pipeline issue, especially if that path is used for hazards. It should not be read as 612 distinct obstacles or as a current live-observer error. |

The six reviewed train cases have normalized box bottoms 0.616, 0.747, 0.574,
0.645, 0.616, and 0.582, in fixture order. Only the 0.747 case passes the
train's 0.65 bottom cutoff **and** 0.12 width cutoff. Thus the existing reviewed
lane examples mostly test distant lookahead, not actionable nearby occupancy.
The train-lane correction broadens conflicting estimates to retain two
possibilities; it does not settle which physical rail is occupied. A box near
the horizon can also have a plausible screen column while its eventual lane is
still visually ambiguous.

## Per-recording availability and continuity

| Recording suffix | Frames | Player box | Estimated player lane | Active obstacle observations: far / middle / near | Distinct obstacle IDs |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1795801083516647000` | 360 | 202 | 156 | 325 / 189 / 429 | 126 |
| `1795828433554420000` | 289 | 280 | 216 | 280 / 187 / 346 | 73 |
| `1795972680264700000` | 482 | 478 | 436 | 550 / 247 / 436 | 100 |

For this table only, far/middle/near use box-bottom bands below 45%, 45–65%,
and at least 65% of image height. These bands are diagnostic and do not replace
the class-specific width and confidence distance gate. Counts are active box
observations, so one object contributes across multiple frames.

## Method and limits

- Read each retained `states.jsonl`; counted player boxes and estimates, active
  obstacle IDs, links with increasing timestamps at most 0.35 s apart, and
  `nearby_track_ids` whose associated track had `missed=true`.
- Compared player estimates with `review_frame_comparison.csv` in the roll and
  jump recordings. Those nine video marks were selected during earlier review.
- Ran current `obstacle_lanes()` on the six cases in
  `tests/fixtures/train_lane_cases.json` and applied the actual class-specific
  `NEARBY_LIMITS` to each saved box.
- These recordings and fixtures were used during development. They do not
  support a numerical player-lane, obstacle-ID, or obstacle-lane accuracy claim.
  A distance-stratified independent evaluation needs frame-level player rail,
  per-obstacle physical lane, and persistent object-ID labels, including
  occlusions, crossings, and at least one approach through the nearby gate.

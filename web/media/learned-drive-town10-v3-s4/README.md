# The learned two-network driver (`S-v3`) on Town10HD

**Non-commercial research recording.** This CARLA recording was made using a model trained on the Waymo Open Dataset provided by Waymo LLC. It is released under the Waymo Dataset License Agreement for Non-Commercial Use. Downstream use and modification are subject to that agreement, including the non-commercial restrictions in Section 4.
[Attribution](NOTICE.md) | [Agreement](WAYMO_DATASET_AGREEMENT.txt)

## One complete full-stack drive, Town10HD seed 4

The learned two-network driver completed the 1.5 km Town10HD free-drive route (`1,490.2 m` in `521.4 s`, `5,214` ticks) among 45 background vehicles, 50 pedestrians and staged hazards with a driving score of **99.3 / 100**, **0 collisions**, **0 red-light violations**, **0.0 s off-road**, **0 towed obstacles**, **3.99 m/s²** hardest braking, **4.88 steer reversals/min** (`1.22/min` hard, `std(dSteer) = 0.0068`), and **0.130 m** median open-road lane offset (`0.0 s` free-stand streak). Its "eyes" (multi-town lidar/radar detector `e14-ft`, a hand-written tracker, and 3-town traffic-light lamp reader `l11-multi` on camera cut-outs) listed the road users and light colours. Its "brain" (42.02M-parameter `R10-v2` / `S-v3` geometric World-Model Judge with 27-candidate Defensive Split-Decay Search and purely kinematic temporal continuity) planned the trajectory followed by a fixed path follower.

The car's own position and heading, the road map and the route were given, not perceived. On this full-stack seed-4 recording, the driver actively handled **4 of 4 reached hazards without stopping (`0.0 s` stopped, `0` towed)**: crossing jaywalker (`6.5 s`, `5.40 m` clearance), kerbside bystander (`7.8 s`, `7.71 m` clearance), stalled car blocking the lane (active lane change in `16.8 s`, `2.79 m` clearance), and double-parked Sprinter van on a curve (active lane change in `9.4 s`, `3.18 m` clearance). Full multi-town benchmarks (`Town10HD_Opt`, `Town05_Opt` Hazardous City, unseen `Town03_Opt`, and the 614-start replay exam) plus remaining limits are in [the learned-driver page](../../../docs/learned-driver.md).

The five onboard camera films are 10 fps and frame-aligned with `replay.json.gz`, which holds the eyes' list, the lights read, every weighed candidate path and a thinned lidar and radar sweep for each of the 5,214 frames. The trained models are not included, so the package replays this drive but cannot drive it again.

[Front](front.mp4) | [Left](left.mp4) | [Right](right.mp4) | [Rear left](rear_left.mp4) | [Rear right](rear_right.mp4) | [Frame data](replay.json.gz) | [Summary and sources](manifest.json) | [SHA-256 checksums](SHA256SUMS.txt)

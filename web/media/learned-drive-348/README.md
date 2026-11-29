# The learned two-network driver on the City Maneuvers course

**Non-commercial research recording.** This CARLA recording was made using a model trained on the Waymo Open Dataset provided by Waymo LLC. It is released under the Waymo Dataset License Agreement for Non-Commercial Use. Downstream use and modification are subject to that agreement, including the non-commercial restrictions in Section 4.
[Attribution](NOTICE.md) | [Agreement](WAYMO_DATASET_AGREEMENT.txt)

## One passing drive, seed 348

The learned driver completed the 1.7 km City Maneuvers course in Town03 in 345.3 s with all 13 staged encounters handled, no collision, no red-light violation and no yield violation. Its "eyes" (detector `e8-long-grid` on lidar and radar, a hand-written tracker, and the traffic-light reader `l7` on camera cut-outs) listed the road users and light colours. Its "brain" (planner `v10m-third`) turned that list, the map and the route into the path that was followed. A fixed path follower worked the pedals and steering.

The car's own position and heading, the road map and the route were given, not perceived. Two of the course's published checks read the v0.7 driver's internal state and are replaced by scene-side stand-ins for this driver; `manifest.json` names them.

This is one drive chosen because it passed. The results of the sealed test, including the drives that did not pass every check, are in [the learned-driver page](../../../docs/learned-driver.md).

The five camera films are 10 fps and frame-aligned with `replay.json.gz`, which holds the eyes' list, the lights read, every candidate path and a thinned lidar and radar sweep for each of the 3,453 frames. The trained models are not included, so the package replays this drive but cannot drive it again.

[Front](front.mp4) | [Left](left.mp4) | [Right](right.mp4) | [Rear left](rear_left.mp4) | [Rear right](rear_right.mp4) | [Frame data](replay.json.gz) | [Grade and sources](manifest.json) | [SHA-256 checksums](SHA256SUMS.txt)

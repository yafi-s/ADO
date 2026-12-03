# CARLA drive replay

The environment advances one recorded frame per 0.1 s decision. The chosen action is an array of eight box-centre waypoints in the planner frame, in metres, spaced 0.5 s apart. Only the test car has live motion. The package uses NumPy for the environment and loads the network backend when a policy is attached.

## Start a batch

```python
from ado.brain.replay import MapPack, ReplayEnv, Scenario, ScenarioBank, combine_reward
from ado.brain.replay.runner import BatchedPolicy

bank = ScenarioBank(Scenario.load(path) for path in scenario_paths)
town = MapPack.load(map_path)
policy = BatchedPolicy("brain.onnx")
env = ReplayEnv(bank, town, 64, episode_ticks=100, split="eval",
                pass_v2=policy.pass_v2, sampler="uniform", seed=17)
obs = env.observe()
transition = env.step(policy.act(obs))
reward = combine_reward(transition.terms, weights)  # weights are supplied by the trainer
```

One environment uses one town. The map-pack schema has no town identifier, so the caller supplies the map corresponding to the scenarios. The split is frozen by capture seed, independent of the planner that recorded the drive. Use `train` for seeds 13 and above or `eval` for seeds 1 through 12. Other integer seeds can be inspected with the pack checker.

The benchmark and reference runner select `sampler="uniform"`, which samples legal (scenario, tick) pairs uniformly with replacement. The simulator has no implicit training distribution. To set fixed starts, omit the sampler and call `env.reset([(scenario_index, tick), ...])`. Fixed pairs repeat at autoreset unless a sampler is configured. A callable sampler receives `(pool, count, rng)` and returns an integer array of shape `(count, 2)`. `pool.starts` contains the legal start ticks by bank index. `env.reset(new_sampler)` installs a sampler. `env.reset(pairs, slots=slot_indices)` resets selected slots and returns their observations in that order.

An episode of N actions uses N+1 consecutive valid recorded frames. Sampling trusts the producer's `tick_ok` mask, including its tow exclusions. Reset installs the recorded origin, yaw, velocity and ground station, and starts the follower and default actuators at zero.

At t, call `observe()` and choose a path. `step(paths)` applies the control for the interval and scores the live car against actors and lights at t+1. `StepResult` contains independent term arrays, `done`, `reason`, the executed controls, and the pre-reset scenario indices, ticks, ego states and stations. A slot ends at its requested horizon or when origin separation exceeds 45 m. All scored terms on that outside transition are zero. `observe()` after a finished step sees the next start. `terminal_observation(result)` packs the original endpoints for the finished slots, in slot order.

## Response model

Pass a response object, or its parameter JSON path, as `response=` to `ReplayEnv`. A custom model implements `initial_state(size)` and `step(ego, controls, state, dt)`, returning updated ego and per-slot response state. Pose is the CARLA vehicle origin, yaw in degrees clockwise, and planar velocity in world m/s. Controls are steer right, throttle and brake.

The built-in version 1 JSON overlays supplied fields on the measured follower tables. For example, `{"version": 1, "actuator_lag_s": [0.1, 0.2, 0.1]}` selects first-order lag for steering, throttle and brake. Table pairs are `throttle` with `pull_mps2`, `drag_speeds_mps` with `drag_mps2`, and `turn_speeds_mps` with `curvature_per_steer_inv_m`. `braking_per_unit_mps2` scales brake. Pull is net acceleration. Speed-dependent coasting drag replaces the zero-throttle knot and blends to the first powered knot. The default integrates a forward, flat-road, no-slip arc with continuous yaw. It does not model a hit changing either trajectory. This JSON schema is the adapter for the separately fitted model.

## Replay fidelity

- Supply `station` in ground metres at the **vehicle origin**. The live recorder's raw `route_station_m` is instead projected at the **box centre**. The drive's trace `s` is in nominal waypoint-distance coordinates. A converter can recover origin progress by running `roam._RouteProgress.step` over recorded origins, speeds and times. Replay uses a local projection to stay on the same branch at a route crossing, then projects the box centre for the planner window.
- Planner lane pieces are already right-handed. The raster, vehicle origins, stop points, actor offsets and velocities use CARLA axes. Planner packing expands pedestrian dimensions like `sim.agent_row`. Collision scoring uses the recorded physical extents.
- A world capture covers a 100 m circle about the recorded car. The actor detector box is reapplied around the live car. A perceived capture can only supply the actors originally listed. Readable light rows carry the original camera's read or held state. World light rows supply stop positions and state, but omit signal heads and camera visibility. Both use the planner's normal range and cap. Speed limits come from the recorded tick. The 45 m cut bounds divergence but cannot fill a missing view.
- Contact is tick-sampled overlap of planar oriented boxes. Margin, zero by default, grows each half-extent of the other actor. There is no collision impulse, pedestrian reaction, damage, or three-dimensional body dynamics. Fault is estimated from which party's box closed the prior separating gap. Passive or ambiguous encounters are suppressed for scoring for the rest of the episode. The actor remains in recorded observations. Unknown IDs use kinematic and footprint matching; long absences and look-alike actors can defeat identity recovery. Contacts for the same actor have the drive's three-second scrape cooldown.
- Red-light scoring matches listed stop coordinates to route signals. Missing or contradictory observations increment `unknown_light_crossings`. The crossing line is three metres past the supplied station, with the nose approximated by origin station plus half-length as in `Score`. A right turn exceeds 45 degrees between route tangents 10 m before and 30 m after the stop. Slowing below 2 m/s in the last 15 m before the crossing earns the allowance. For resets on the recorded approach, the scorer recovers a prior slowdown from its contiguous valid prefix. Waypoint rotations, signal IDs on the route and authoritative unlisted phases are absent from the schema. CARLA also filters stop waypoints by heading within 35 degrees of its route. The scorer trusts the supplied route_signals list for membership.
- Raster flags sample the vehicle origin at 0.25 m resolution. An off-road tick requires a missing/sidewalk cell and route separation over 2.5 m. An oncoming tick requires a driving cell outside a junction with heading error over 120 degrees. Out-of-raster positions have no lane. There is no vertical road-level disambiguation.
- `contacts` sums `vehicle_contacts`, `pedestrian_contacts`, `cyclist_contacts` and `object_contacts`. Cones use the object code. Other weighted terms are `progress_m`, `red_lights`, `offroad` and `oncoming`. The helper applies the caller's weights. Total and per-kind contact weights add when both are supplied. Right-on-red allowances and ambiguous observations are separate diagnostics. A cut transition always returns zero reward. Hazard metadata and recorded outcomes are available to the calling code. Reward weights, pass marks, curricula and policy optimization belong to the trainer.

## Offline tools

```text
python -m ado.brain.replay.check_pack scenario.npz town10_map.npz --every 10
python -m ado.brain.replay.runner --map town10_map.npz --policy brain.onnx --split eval --episode-ticks 100 --batch-size 8 --episodes 16 scenario.npz
python -m ado.brain.replay.bench
```

The pack checker compares all eight inputs at recorded poses using both versions of lane pieces by default. A scenario stores the chosen mode index rather than its eight waypoint positions. Real trajectory reproduction also requires the original policy or saved paths, matching perception inputs, and a calibrated response model. The synthetic benchmark uses a random full-sized Brain and reports preparation, world, scoring and policy costs separately.

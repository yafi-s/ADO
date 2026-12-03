# CARLA drive replay

The environment advances one recorded frame per 0.1 s decision. The chosen action is an array of eight box-centre waypoints in the planner frame, in metres, spaced 0.5 s apart. Only the test car has live motion. The package uses NumPy for the environment and loads the network backend when a policy is attached.

## Start a batch

```python
from ado.brain.replay import MapPack, ReplayEnv, Scenario, ScenarioBank, combine_reward
from ado.brain.replay.runner import BatchedPolicy

bank = ScenarioBank(Scenario.load(path) for path in scenario_paths)
town = MapPack.load(map_path)
policy = BatchedPolicy("brain.onnx")
env = ReplayEnv(bank, town, 64, episode_ticks=100, split="train",
                pass_v2=policy.pass_v2, sampler="uniform", seed=17)
obs = env.observe()
transition = env.step(policy.act(obs))
train_rows = ~transition.warmup
training_reward = combine_reward(transition.terms, weights)[train_rows]
```

One environment uses one town. The map-pack schema has no town identifier, so the caller supplies the map corresponding to the scenarios. The split is frozen by capture seed, independent of the planner that recorded the drive. Use `train` for seeds 13 and above or `eval` for seeds 1 through 12. Other integer seeds can be inspected with the pack checker.

The benchmark and sampled runner select `sampler="uniform"`, which samples legal (scenario, tick) pairs uniformly with replacement. To set fixed starts, omit the sampler and call `env.reset([(scenario_index, tick), ...])`. Fixed pairs repeat at autoreset unless a sampler is configured. A callable sampler receives `(pool, count, rng)` and returns an integer array of shape `(count, 2)`. `pool.starts` contains the legal start ticks by bank index. `env.reset(new_sampler)` installs a sampler. `env.reset(pairs, slots=slot_indices)` resets selected slots and returns their observations in that order.

A requested tick `k` is the **first scored decision**. With `warmup_ticks=W` (default 20), reset exposes frame `k-W`. Call the policy on every frame. For the first W actions the follower and response advance, then the ego pose, velocity and station are restored to the next recorded frame. At release the response takes the recorded steering command from `k-1` when available. The follower retains its own steer and braking carry. Finite warm-up approximates older history. Set `warmup_ticks=0` to start directly at the release pose.

`StepResult.warmup` is a per-slot boolean for the action just taken, including the action that reaches frame k. Each warm transition returns zero terms and `done=False`. Exclude those rows from training, discounting and episode length. `episode_ticks=N` counts live actions starting at k. `tick_ok` must hold from k-W through k+N, inclusive. The loader also checks k-W through k for physical box clearance over 0.15 m and excludes every tick of a pinned spell (at least 10 consecutive ticks below 0.05 m/s with throttle at least 0.3 and zero brake). Later live proximity is scored normally. To list the same releases as the environment, call `scenario.valid_starts(N, W)`. Its single-argument form retains the original zero-warm-up query.

At t, call `observe()` and choose a path. `step(paths)` scores a live action against actors and lights at t+1. The result contains per-slot term arrays, done flags and reasons, controls, scenario indices and the pre-reset endpoint tick, ego and station. A slot ends at its requested horizon or when its origin is more than 45 m from the recorded origin. The coverage cut returns zero scored terms. After autoreset, `observe()` sees the next warm-up start. `terminal_observation(result)` packs the original endpoints of the finished slots in slot order.

`state = env.snapshot()` returns a detached tree of NumPy arrays and Python values. `env.restore(state)` resumes on the same bank, map, response, sampling configuration and episode settings. It restores per-slot warm-up, controller memory, contact and signal history, and the sampler RNG. Immutable scene and map arrays stay in the bank. A custom sampler with a mutable cursor can provide `snapshot_key()`, `snapshot()` and `restore(state)`.

## Response model

The default `response="ado-ego-response-1"` loads the packaged `ego_response.json` measurements for the Lincoln MKZ at 10 Hz. Its tables give acceleration by throttle and speed, brake deceleration, and steering curvature and turning-point offset by speed. Each tick blends the current steering command (70%) with the previous one (30%) and integrates an arc about the turning point. The reference supplies scalar speed. Replay resolves the output velocity along the vehicle origin's tangent at the end of that arc. The at-rest gate uses 0.05 m/s and throttle 0.28. Above that speed threshold the low-speed, zero-throttle table can give positive acceleration. The tables clamp at their end knots, with the highest knots at 13 m/s for acceleration and 12 m/s for turning.

Use `response="follower-table"` for the round 1 follower-table baseline. Its version 1 parameter JSON still accepts overlays such as `{"version": 1, "actuator_lag_s": [0.1, 0.2, 0.1]}` for steer, throttle and brake lag in seconds. Both models accept a parameter file through `response=path`. A custom model implements `initial_state(size)` and `step(ego, controls, state, dt)` and may implement `seed_steer(state, previous_steer)` to set its steering memory at release. Poses refer to the CARLA vehicle origin, with clockwise yaw in degrees and world velocity in m/s.

## Replay fidelity

- Supply `station` in ground metres at the **vehicle origin**. The live recorder's raw `route_station_m` is instead projected at the **box centre**. The drive's trace `s` is in nominal waypoint-distance coordinates. A converter can recover origin progress by running `roam._RouteProgress.step` over recorded origins, speeds and times. Replay uses a local projection to stay on the same branch at a route crossing, then projects the box centre for the planner window. The recorded offset for this car is about 6 mm.
- The active planner selects the lane pieces. A scenario's `meta.pass_v2` describes the capture. Planner lane pieces are already right-handed. The raster, vehicle origins, stop points, actor offsets and velocities use CARLA axes. Planner packing expands pedestrian dimensions like `sim.agent_row`. Collision scoring uses the recorded physical extents.
- A world capture covers a 100 m circle about the recorded car. The actor detector box is reapplied around the live car. A perceived capture can only supply the actors originally listed. For lights, the planner sees the rows and colours from `light_seen`, including the camera's two-second hold. Readable-scope files have identical `light_seen` and `light_state`. World-scope files can contain additional true states, and the listed colour can lag a phase change. Older files without `light_seen` use `light_state` for both purposes. Visibility remains tied to the recorded cameras as the live car departs from their pose. Speed limits come from the recorded tick. The 45 m cut bounds divergence but cannot fill a missing view.
- Contact is tick-sampled overlap of planar oriented boxes. Margin, zero by default, grows each half-extent of the other actor. There is no collision impulse, pedestrian reaction, damage, or three-dimensional body dynamics. Fault is estimated from which party's box closed the prior separating gap. Passive or ambiguous encounters are suppressed for scoring for the rest of the episode. The actor remains in recorded observations. Unknown IDs use kinematic and footprint matching. Long absences and look-alike actors can defeat identity recovery. Contacts for the same actor have the drive's three-second scrape cooldown.
- Red-light scoring uses `light_state` and matches stop coordinates only at the current station's approach or crossing. Each pass through the same physical stop has its own station, slowdown and warning history. For a red crossing without a right-turn allowance, the matching stop must have been listed red or yellow to the planner on at least one input tick 10 through 60 ticks before crossing, inclusive. On that input tick the distance along the route from the nose to the stop point must be at least `v**2 / (2 * 4.0) + 1.0` metres, where `v` is the live car's planar speed in m/s. Warm-up counts. A later or absent warning produces the diagnostic `unseen_red`. Older snapshots start with empty warning history. Missing or contradictory observations increment `unknown_light_crossings`. The crossing line is three metres past the supplied station, with the nose approximated by origin station plus half-length as in `Score`. A right turn exceeds 45 degrees between route tangents 10 m before and 30 m after the stop. Slowing below 2 m/s in the last 15 m before the crossing earns the allowance. For resets on the recorded approach, the scorer recovers a prior slowdown from its contiguous valid prefix. The route stop rows omit waypoint rotations and signal IDs. Readable-scope captures have no independent truth for phases the cameras missed. CARLA also filters stop waypoints by heading within 35 degrees of its route. The scorer trusts the supplied route_signals list for membership.
- Raster flags sample the vehicle origin at 0.25 m resolution. An off-road tick requires a missing/sidewalk cell and route separation over 2.5 m. An oncoming tick requires a driving cell outside a junction with heading error over 120 degrees. Out-of-raster positions have no lane. There is no vertical road-level disambiguation.
- `contacts` sums `vehicle_contacts`, `pedestrian_contacts`, `cyclist_contacts` and `object_contacts`. Cones use the object code. Other weighted terms are `progress_m`, `red_lights`, `offroad` and `oncoming`. The helper applies the caller's weights. Total and per-kind contact weights add when both are supplied. Right-on-red allowances and ambiguous observations are separate diagnostics. A cut transition always returns zero reward. Hazard metadata and recorded outcomes are available to the calling code. Reward weights, pass marks, curricula and policy optimization belong to the trainer.

## Offline tools

```text
python -m ado.brain.replay.check_pack scenario.npz town10_map.npz --every 10
python -m ado.brain.replay.runner --map town10_map.npz --policy brain.onnx --split eval --episode-ticks 100 --batch-size 8 --episodes 16 scenario.npz
python -m ado.brain.replay.runner --map town10_map.npz --policy brain.pt --starts starts.json --episode-ticks 100 --output episodes.jsonl --trace episode.jsonl --trace-index 0 scenario.npz
python -m ado.brain.replay.bench --device cpu
python -m ado.brain.replay.bench --device cuda --amp
```

A start list such as `[{"scenario":"scenario.npz","tick":250}]` identifies release ticks by exact archive filename. The detailed runner writes one JSON object per requested occurrence in input order. Each contains the release, warm-up start, terminal tick and reason, scored ticks, progress, terms, red crossing ticks, off-road and oncoming ticks. The `events` list records every contact onset, including suppressed contacts with the reason, tick, kind, ego face, both speeds, and the actor ID or episode-local anonymous key. Signal events carry stop station, state and outcome. A scrape lasting several ticks has one onset. `minimum_gap_m` is the smallest uninflated box-to-box distance at the release and covered scored endpoints, including suppressed actors. It is zero for overlap and null if there was no road user in coverage. With the API, pass `details=True` to obtain sparse events and endpoint gaps. The optional trace covers every warm and scored action of one request, with its chosen index, controls, and start and endpoint poses, speeds and gaps.

`BatchedPolicy(model, device="cuda", amp=True)` packs the eight inputs in one transfer, runs a torch model under FP16 autocast, selects the first highest-scoring mode on-device and transfers the chosen path and index back. Torch defaults to CPU and full precision. ONNX uses the CPU provider. The benchmark reports total and scored ticks/s, plus milliseconds per vector step for observation, physics, scoring and policy. Policy timing includes transfers and mode selection.

The pack checker compares all eight inputs at recorded poses with both sets of lane pieces by default. A scenario stores the chosen mode index. Reproducing its planned path also requires the original policy or saved waypoints and matching perception inputs.

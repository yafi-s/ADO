# The learned two-network driver

ADO's earlier drivers, up to v0.7, fit speed targets from demonstrations and then decide what to do with hand-written rules: when to yield, when to pull out, how close to come. This driver has **zero hand-written driving rules inspecting road users in the driving path**. Two neural networks do that work: **Eyes** (perception) and **Brain** (world-model planning and decision-time trajectory search). The split follows the published shape of modern modular robotaxi stacks at a scale one desktop GPU and a rented A100 can train.

This page documents the full architecture (`R10-v2` / `S-v3`, 42.02M parameters), multi-town perception (`e14-ft` + `l11-multi`), how it was trained, every major failure mode we encountered and **what finally worked**, the verified closed-loop benchmarks across the 614-start replay exam, live CARLA 1.0 multi-town drives (`Town10HD_Opt`, `Town05_Opt` Hazardous City, unseen `Town03_Opt`), and where the system still falls short.

---

## How it fits together

```mermaid
flowchart LR
    L["Lidar sweeps (5 frames)"] --> D["Detector network (e14-ft)"]
    R["Radar returns"] --> D
    C["Camera images"] --> G["Lamp reader network (l11-multi)"]
    D --> T["Tracker (bookkeeping)"]
    G --> LW["LightWatch (temporal hold)"]
    T --> S["Scene: 32 road users, 48 lanes, 8 controls, route"]
    LW --> S
    M["Map & route (given)"] --> S
    E["Ego pose & speed (given)"] --> S
    S --> TR["R10-v2 Scene Transformer (12L, 384d)"]
    TR --> AF["Agent Future Head (4 s trajectories)"]
    TR --> DEC["Kinematic Anchor Decoder (4L -> 6 proposals)"]
    DEC --> EXP["Defensive Split-Decay Expansion (27 candidates)"]
    TR --> J["Time-Aligned World-Model Judge (2L)"]
    AF --> J
    EXP --> J
    J --> CS["Temperature-Calibrated Composite Score -> Top Path"]
    CS --> F["Fixed Path Follower"]
    F --> W["Steering, throttle, brake"]
```

| Part | What it is | Learned? |
|---|---|---|
| Detector (`ado/eyes/model.py`) | Multi-scale bird's-eye CNN over 5 lidar sweeps + radar (`e14-ft`, fine-tuned across Town10HD, Town05 & Town03). Predicts class, box centre, size, heading and velocity for vehicles, pedestrians, cyclists and static objects/cones. | Yes |
| Tracker (`ado/eyes/track.py`) | Associates boxes across ticks, blocks vehicle↔pedestrian cross-pairing, damps stationary jitter, filters weak sidewalk false vehicles (`weak_confirm=4`). Knows nothing about roads or rules. | No (bookkeeping) |
| Lamp reader (`ado/eyes/lamps.py`) | Compact CNN reading red / yellow / green / dark from camera cut-outs of mapped signal heads (`l11-multi`, trained across Town10HD, Town03 & Town05: `99.7%` accuracy when sure at 0–60 m). | Yes |
| Planner (`ado/brain/r10/`) | 42.02M-parameter geometric transformer (`S-v3`) with kinematic anchor decoder, agent-future predictor, time-aligned multi-head World-Model Judge, 27-candidate Defensive Split-Decay Search (`v3`), and purely kinematic brake-exempt temporal continuity. | Yes |
| Path follower (`ado/brain/sim.py`) | Calibrated steering and longitudinal pedal controller tracking the chosen 4 s path. | No (fixed controller) |

**Given to the driver, not perceived:** the car's own position and heading, the road map, the route to follow, and where signal heads hang. Everything about other road users and traffic-light colours comes strictly from the perception networks.

---

## The eyes (`ado/eyes`)

**Detector (`e13-best`).** Five lidar sweeps (`0.0, 0.1, 0.2, 0.4, 0.8 s` back) are transformed into the car's current frame and binned into `0.25 m` bird's-eye cells covering `100 m` behind to `100 m` ahead and `52 m` to each side (`ado/eyes/bev.py`). Multi-sweep height slices encode motion trails, and Doppler radar returns add radial range and closing speed. A three-scale convolutional backbone (`0.5, 1.0, 2.0 m` strides) outputs objectness, class, box geometry, heading and velocity.

**Tracker (`ado/eyes/track.py`).** Maintains stable actor IDs, smooths position/velocity, prevents 180° heading flips, and bridges single-tick dropouts without using map or driving rules.

**Lamp reader (`l9-town10`, `ado/eyes/lights.py`, `ado/eyes/runtime.py`).** Projects mapped signal-head 3D boxes into the sharpest camera view (`front_optical` 1280×720 ahead, plus 320×180 side/rear cameras), classifies red / yellow / green / dark, and weights votes by pixel height and facing angle. Two perception-side fixes made during Town10HD live testing were critical:

1. **Overhead top-edge retention (`ado/eyes/lights.py:project`):** Stopping neatly within ~1 m of a Town10HD stop line puts the top metal visor of overhead front-camera signal heads slightly above `v = 0` while 82–86% of the housing and all three lamps remain clearly visible in `front_optical`. The original `v.min() < 0` check threw away both high-res front heads and fell back exclusively to a blurry 23×37 px side-camera crop that misread green as red. Keeping overhead heads with `>= 85%` vertical visibility restored `1.00` accuracy across red, yellow and green cycles.
2. **Near-stop red/yellow temporal hold (`ado/eyes/runtime.py:LightWatch`):** Holds a red or yellow state for up to `6.0 s` (`hold_near=60` ticks) while stopped or approaching immediately before its stop line (`-3 to +16 m` along the approach), clearing immediately on green or once past the stop line, so a brief occlusion by a tall van never erases a red light.

---

## The brain: R10-v2 (`S-v2-r2`, 42.02M parameters, `ado/brain/r10/`)

### Scene representation (`ado-brain-scene-v2`, 90 tokens)

Every tick at 10 Hz, the scene is packed into the car's frame (`+x` ahead, `+y` left, metres, m/s):

- `ego (3)`: speed, posted limit, limit-known flag.
- `agents (32, 11)` + mask: `(x, y, cos, sin, vx, vy, length, width, is_vehicle, is_pedestrian, is_cyclist)`.
- `lanes (48, 10, 2)` + mask: up to 48 lane centreline pieces (`10` points, `2 m` spacing, `pass_v2` lane selection including adjacent passing lanes).
- `controls (8, 7)` + mask: `(x, y, red, yellow, green, stop_sign, on_route)`.
- `route (20, 2)`: stations `3 … 60 m` ahead along the route.

### Network architecture (`ado/brain/r10/model.py`)

| Component | `control` (2.03M) | `S-v2` (42.02M — shipped) | `M` (116.51M) |
|---|---|---|---|
| Hidden dim / heads / FFN ratio | `128 / 4 / 3` | `384 / 12 / 3` | `512 / 16 / 3` |
| Scene Transformer encoder layers | `6` | `12` | `16` |
| Geometry-biased Proposal Decoder layers | `3` | `4` | `6` |
| Time-Aligned World-Model Judge layers | `2` | `2` | `3` |
| Pairwise geometric attention bias dim | `32` | `64` | `96` |
| Total parameters | `2,027,309` | **`42,021,613`** | `116,506,525` |
| Live RTX 3070 latency (`B=1`, CUDA graph) | `4.03 ms` | `6.80 ms` | `8.70 ms` |
| Live CPU ONNX latency (`search.onnx`, 4 threads) | `—` | **`36.7 ms` (27 Hz)** | `—` |

Key architectural design choices:

1. **Geometric Relative-Pair Scene Transformer (`12` layers):** Every token carries a 2D pose `(x, y, cos, sin)` and type; pairwise relative geometry `(dx, dy, dist, cos_rel, sin_rel, ...)` feeds learned attention biases (`pair_fold`) across all 90 tokens, using RMSNorm, SwiGLU and LayerScale.
2. **Explicit Agent-Future Predictor (`agent_futures`):** Predicts an 8-step (`4.0 s`) future `(x, y)` trajectory for every detected road user (`agents`), trained with Smooth-L1 loss on finite ground-truth trajectories (`agent_future_ade = 0.425 m` on held-out CARLA).
3. **Kinematic Anchor Decoder (`4` layers, `6` multimodal proposals):** Each mode query decodes physically realizable acceleration and curvature controls integrated over `8 × 0.5 s` (`4.0 s`) sub-steps within `[BRAKE_MAX=6.6, PULL_MAX=3.9 m/s², CURV_MAX=0.35 m⁻¹]` — guaranteeing exact standstill (`0.0000 m`) and smooth geometry. Layers 2–4 perform waypoint-to-scene geometric cross-attention refinement (`decoder_biased=True`).
4. **Time-Aligned Multi-Head World-Model Judge (`2` layers):** Evaluates any set of candidate trajectories **strictly independently** (each path sees only itself + scene memory + predicted `agent_future`; max diff between judging a path alone vs inside a 27-candidate batch is `< 1e-5`). At every waypoint step `t ∈ {0.5, …, 4.0 s}`, time-aligned pairwise geometry biases connect ego's planned waypoint `(x_t, y_t)` directly to every road user's predicted future position at that same instant `t`.
5. **Decoupled, Bounded Multi-Head Judge Outputs:**
   - **2 Distributional Value Heads (`value20`, `value40`):** `64`-bin HL-Gauss categorical distributions in bounded Symlog space (`[-4.2, +1.6]`) predicting 2 s and 4 s rollout returns.
   - **8 Calibrated Hazard Event Heads (`events`):** Plain BCE probabilities supervised on the **4-second union (`ev20 | (valid40 & ev40)`)** for fatal hazards and off-road: `vehicle_contact`, `pedestrian_contact`, `object_contact`, `red_light`, `off_road`, `closing_sideways`, `queue_jump`, `rear_end_risk`.
   - **5 Bounded Continuous Heads (`cont`):** `softplus` for `progress20`, `progress40`, `over_limit`; raw `log1p(min_clear)`; and `sigmoid`-bounded `free_stand` (trained with BCE-logits so the Judge cannot score-hack unbounded negative standstill bonuses).

### Decision-Time Search: Defensive Split-Decay (`ado/brain/r10/search.py`)

At inference time (compiled directly inside `search.onnx` — still matching the exact 8-input / `(paths[6,8,2], logits[6])` contract of `ado/brain/runtime.py`), `InCarSearch` expands the top-2 proposals into **27 kinematic candidates** without inspecting road users:

- The 6 original neural proposals
- 9 kinematic speed/lateral variants on each of the top-2 proposals (`push ∈ {-4, -2, +2 m/s}`, `shift ∈ {-1.7, -0.9, +0.9, +1.7 m}`, and combined ease-and-shift `(-2, ±1.2)`)
- 2 `hard_brake` (`6.0 m/s²`) stops along the top-2 proposals
- 1 exact `standstill` (`0.0 m`)
- 1 `gentle_launch` anchor along the route (smooth `1.2 m/s²` ramp capped at `2.5 m/s`, solving standstill freezes)

All 27 candidates are batch-scored in a single Judge pass using **Defensive Split-Decay** on the prior log-probability:
- **`dec_def = 0.0` (zero prior penalty)** on purely defensive braking, slowing (`push < 0`, `shift == 0`), `hard_brake`, and `standstill` — so emergency braking can always win immediately when danger appears.
- **`dec_shift = 0.40`** on lateral lane shifts — allowing confident passes around cones, stalled cars and double-parked vans while suppressing speculative queue-jumping.
- **`dec_aggro = 0.80`** on aggressive pushes (`push > 0`) and `gentle_launch` — eliminating Judge reward-hacking into red lights or traffic.

Event logits are temperature-scaled by a single scalar **`event_temp = T*`** (`T* = 2.6` for `S-v2-r2`) calibrated strictly on held-out validation seeds (`101:108`), and the top-6 candidates are returned in descending `composite_score` order.

---

## Training pipeline & what finally worked

### Three-source training mix (`ado/brain/r10/train.py`, `data.py`, `practice.py`)

`S-v2` was trained on a Colab `A100-SXM4-40GB` using the **Muon + AdamW hybrid optimizer** (`ado/brain/r10/muon.py` — 5-step Newton-Schulz orthogonalization on 2D hidden weight matrices, decoupled AdamW on embeddings/norms/heads) in `bfloat16` with EMA weights:

1. **Waymo Open Motion Dataset (20 s split):** Human urban driving across diverse speeds, junctions, merges and turns (stored privately outside this repository).
2. **Clean Causal CARLA Demonstrations (`~1.35M` rows, seeds `13:40, 49:108`):** Strictly causal drives plus verified safe static-obstacle passes, zero future-peeking Oracle rows.
3. **GPU-Vectorized Synthetic Practice (`25%` of imitation batches, `ado/brain/r10/practice.py`):** Generates kinematically valid trajectories (`[BRAKE_MAX, PULL_MAX]`) with strictly consistent `agent_future` across 6 drill families: close stopped/crawling leads (25%), close red/yellow + harmless green/off-route signals (15%), crossing/lingering pedestrians + harmless sidewalk bystanders (15%), oncoming left-turn/crossing vehicles (15%), traffic-aware 2-car queues vs passable obstacles (15%), and standstill launches / speed-limit compliance (15%).
4. **Counterfactual Replay Simulator Judge Rollouts (`80,000` moments / `2,240,000` 4-second rollouts):** Collected across all 88 Town10 training seeds (`13:40, 49:108`, strictly zero overlap with eval seeds `41:48` or CARLA exam `1:12`), evaluating all ~28 candidates from the *same* moment in our vectorized replay simulator (`ado/brain/replay/`):
   - `judge_p1` (`30k` moments): broad coverage across Q1 & Round 9 states.
   - `judge_p2` (`30k` moments): balanced hard-focus pool (60k queue/side + 60k ped/cyclist `<20 m` + 60k red/yellow signals + 60k static hazards), boosting 4 s pedestrian positives +76% and red lights +52%.
   - `judge_r2` (`20k` self-play moments): driven by `S-v2-r1` itself to expose and score its own exact proposals and failure states.

**Two-round schedule:**
- **Round 1 (`S-v2-r1`, 36,000 steps, 2h20m on A100):** Trained from scratch (`waymo=0.35`, `carla=0.40`, `sim=0.25`, `practice=0.25`, `eyes_noise=0.05`) on `60k` Judge moments (`1.68M` paths).
- **Round 2 (`S-v2-r2`, 12,000 steps, ~45 min on A100):** Fine-tuned from `S-v2-r1` at `0.15×` LR (`waymo=0.20`, `carla=0.45`, `sim=0.35`, `practice=0.25`, **`eyes_noise=0.15`**) on all `80k` Judge moments (`2.24M` paths, with `judge_r2` upweighted 2×).

### Failure modes caught & the seven breakthroughs that finally worked

Earlier iterations stalled for clear, measurable reasons — small 1M brains (Round 9 + Q1, P1b, P4, P5c) hit a ceiling where fitting targeted lessons overwrote ordinary driving, Q1's single-path critic learned *moments* rather than *escaping paths* (leaving sideways vehicle contacts unchanged across 180 routes), and our first 2M `R10-v2` prototype scored 43 contacts and 14 red lights. Seven targeted fixes broke through:

1. **Eliminating Clairvoyant Oracle Leakage:** Filtering future-peeking Oracle rows out of causal imitation immediately dropped 2M `control` red lights from `14 → 0` and vehicle contacts from `36 → 15`.
2. **Unified 42M Capacity + Time-Aligned World-Model Judge:** Scaling from 1M/2M to 42M (`12+4+2`) and scoring all ~28 same-moment candidates against predicted `agent_future` dropped CARLA `top_ade` by **−29.4%** and pushed held-out 6-way ranking accuracy to **`0.7825`**.
3. **4-Second Union Event Targets + Decoupled Bounded Heads:** Supervising fatal hazards on `2 s | 4 s`, clamping `free_stand = sigmoid(...)`, and isolating `rank_kl` strictly to value heads stopped score-hacking and cut held-out Brier vs constant baseline by **−90.2%** (`object_contact`), **−88.3%** (`red_light`), **−78.4%** (`vehicle_contact`), and **−35.0%** (`pedestrian_contact`).
4. **Defensive Split-Decay Search:** Setting `dec_def=0.0`, `dec_shift=0.40`, `dec_aggro=0.80` unlocked full emergency braking while eliminating Judge launch exploits (`8 reds → 0`).
5. **Held-Out Temperature Calibration (`event_temp = T*`):** Multi-epoch Judge training sharpened logits (`T* = 1.9–2.6`); calibrating one scalar `T*` on strictly held-out `101:108` cut NLL by **−42%** and halved 614-start replay contacts (`10 → 3–4`) with zero retraining.
6. **Self-Play for Counterfactual Judge Rollouts (Not Imitation) + 15% Eyes Noise:** Whereas cloning noisy self-rollouts hurt (P4 / arm B), using `S-v2-r1` self-play strictly to label 28-way Judge counterfactuals drove pedestrian and object contacts to **0 / 614** and turned CARLA seed 2 from `29.8` (2 collisions) into **`99.5` (0 collisions)**.
7. **Perception & City Harness Bug Fixes:** Fixed `ado/eyes/lights.py` overhead top-edge clipping, `LightWatch` near-stop red hold, `ado/brain/roam.py` `_deal()` dropping `--eyes`/`--lamps` in batch mode, and Traffic Manager `City` / `rules.cpp` red-light, kerb-walker (`0.3–1.8 m/s`) and curve-drift bugs.

---

## Verified benchmarks

### 1. Replay simulator exam (`seeds 41:48`, 24 drives, 614 starts, 2.44 h distinct)

Official `exam.py` (`--every 150 --ticks 150`, zero overlap with training seeds). All `S-v2` temperatures `T*` were fit strictly on separate held-out seeds `101:108`.

| Driver | Parameters | Distinct contacts (veh / ped / obj) | Red lights | Progress / 15 s ep | Obstacle contacts |
|---|---|---:|---:|---:|---:|
| Round 9 (prior only, no critic) | 1.06M | 22 (6 / 0 / 16) | 0 | — | — |
| **Q1 (prior adopted baseline: Round 9 + critic)** | 1.06M + critic | 9 (4 / 0 / 5) | 0 | 45.9 m | — |
| `control-v2.1` (`search.onnx`, Phase 1) | 2.03M | 7 (5 / 2 / 0) | 1 | 50.27 m | 0 |
| `S-v2-r1` (`36k`, `T*=2.5`, Round 1) | 42.02M | 4 (3 / 1 / 0) | 0 | 48.46 m | 0 |
| `S-v2-r2` `prior.onnx` (no Judge, no search) | 36.05M | 21 (18 / 0 / 3) | 2 | 49.71 m | — |
| `S-v2-r2` `search.onnx` (`T*=2.6`, exact FP32/ONNX) | 42.02M | 4 (4 / 0 / 0) | 0 | 47.72 m | 0 / 30 (`13/30` passed) |
| **`S-v3` `search.onnx` (`T*=2.9`, `v3` + continuity `0.45`)** | **42.02M** | **2 (2 / 0 / 0)** | **1** *(0.16%)* | **47.14 m** | **0 / 30 (`14/30` passed)** |
| *Clairvoyant 2 s future-peeking Oracle ceiling* | *N/A* | *2* | *0* | *75–79 m* | *0* |

Compared to `S-v2-r2`, `S-v3` halved 614-start contacts (`4 → 2`, matching the Oracle ceiling with `0` pedestrian/object/obstacle hits), cut off-road seconds by 56% (`1.6 → 0.7 s`), cut oncoming lane seconds by 53% (`40.4 → 19.0 s`), lowered standing share (`41.3% → 36.0%`), and reduced steering reversals by 41% (`18.3 → 10.79/min`, `std(dSteer) = 0.0145`). Exact ONNX CPU vs FP32 PyTorch parity was verified (`max_abs <= 8.0e-5`, `same_choice: true`).

### 2. Official live CARLA 1.0 Town10HD exam (`seeds 1–12`, 12 routes × 1.8 km = 21.22 km, listed inputs)

Apples-to-apples comparison on the exact same 12 Town10HD exam routes (`ado.brain.roam batch`, detector-coverage list + camera-readable lights held 2 s):

| Driver | Routes complete | Moving contacts | Red lights | Off-road | Mean score | Standing obstacles passed cleanly | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Round 9 (no critic) | 12 / 12 | 16 | 0 | — | — | 13 / 22 timed | High cone & vehicle contacts |
| v16a (conservative) | 12 / 12 | 2 | 1 | — | — | 5 / 21 timed | Very timid at obstacles |
| **Q1 (prior adopted baseline)** | 12 / 12 | 5 | 0 | — | — | 14 / 23 timed | 3 contacts in 1 van squeeze; 98 s oncoming |
| **`S-v2-r2` (`search.onnx`, `T*=2.6`)** | **11 / 12** *(0 stalls)* | **1** | **0** | **0.0 s** | **94.93 / 100** | **14 / 24** (`20 / 35` timed) | **10 of 12 seeds perfect `99.5 / 100`**; 0 ped/cone hits; seed 8 TM gridlock at 1,520 m |

- **Standing-obstacle breakdown on `S-v2-r2` (zero obstacle contacts across all 24 placed & reached obstacles):** double-parked vans **8 / 9 (89%)**, cones closing the lane **3 / 6 (50%**, vs Q1's historical 17–25%), stalled cars **3 / 9 (33%)**.
- **Speed & comfort (`seeds 1–12`):** `0.905` mean open-road speed ratio, `0.0%` moving time over limit by `>10 km/h` (`23.4%` over 30 km/h), `5.04 m/s²` hardest braking across 2.27 hours.
- **Seed 5 revisit after `City` / `rules.cpp` Traffic Manager fixes (`--record`):** `complete`, **`99.4 / 100`**, **`0` ego collisions** (was 1), **`0` red lights**, **`0.0 s` off-road**, and Traffic Manager `city_contacts` dropped to **`0` red entries** (was 4), **`0` pedestrian hits** (was 1), and **`0` vanished walkers** (was 2).

### 3. Live full-stack `Eyes → Brain` & multi-town CARLA 1.0 drives (`e14-ft` + `l11-multi` → `S-v3/search.onnx`)

| Drive | Perception | Outcome | Distance | Score | Collisions | Red lights | Off-road | Steer rev / hard (`std ds`) | Open-road lat med | Highlights / notes |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---|
| **Published recording: Town10HD seed 4** (`learned-drive-town10-v3-s4`) | **Live `e14-ft` + `l11-multi`** | **complete** | **1,490.0 m** (`521.4 s`) | **99.3 / 100** | **0** | **0** | **0.0 s** | **4.88 / 1.22** (`0.0068`) | **0.130 m** | **0 towed obstacles — 4/4 reached hazards actively passed with 0.0 s stopped** (jaywalker `6.5 s`, bystander `7.8 s`, stalled car `16.8 s`, double-parked van `9.4 s`); `0.0 s` free-stand streak; `3.99 m/s²` max brake; 5 cameras + chase film |
| Town10HD seed 2 (`learned-drive-town10-v3-s2`) | Live `e14-ft` + `l11-multi` | complete | 1,490.0 m (`482.3 s`) | 64.6 / 100 | **0** | **0** | **0.0 s** | 4.51 / 3.56 (`0.0071`) | **0.091 m** (`p95 0.543 m`, `3.27% >0.6m`) | Stalled car & bystander passed with `0.0 s` stop; cones towed at `4.97 m`; `0.0 s` free-stand |
| Town10HD seed 4 (listed) | Listed | complete | 1,490.0 m (`659.6 s`) | **99.3 / 100** | **0** | **0** | **0.0 s** | **3.48 / 1.09** (`0.0074`) | **0.140 m** | **0 towed (4/4 hazards passed)**, `thr_flip = 17.21/m` |
| Town10HD seed 1 (listed) | Listed | complete | 1,490.0 m (`477.6 s`) | 64.6 / 100 | **0** | **0** | **0.0 s** | **1.65 / 0.71** (`0.0049`) | **0.111 m** (`p95 0.478 m`, `1.50% >0.6m`) | Double-parked, stalled car & bystander passed; 1 cone towed |
| **Unseen Town03_Opt seed 1** (listed) | Listed | complete | 1,190.0 m (`382.2 s`) | 64.5 / 100 | **0** | **0** | **0.0 s** | **4.36** / 2.62 (`0.0068`) | **0.187 m** | Zero-shot town transfer; double-parked & cones passed with `0.0 s` stop |
| **Town05_Opt Hazardous City tour 1** (`seed 102`, listed) | Listed | complete | 1,540.0 m (`620.5 s`) | 27.3 / 100 | **0** | **0** | **0.0 s** | **5.64 / 2.39** (`0.0080`) | **0.233 m** | Double-parked, cones, jaywalker & bystander passed; right-pass stalled car towed |
| *Prior v0.9 draft: `S-v2-r2` Town10HD seed 6* | *Live `e13` + `l9`* | *complete* | *1,790.5 m (`818.9 s`)* | *99.5 / 100* | *0* | *0* | *0.0 s* | *47.27 / 37.01 (`0.032`)* | *0.339 m (`30.1% >0.6m`)* | *0/2 standing obstacles passed (both cones & stalled car towed after 60 s); replaced by `S-v3` (`10×–30×` smoother steering, active passing)* |

**Multi-town perception gains (`e14-ft` & `l11-multi`):**
- **`e14-ft` vs `e13-best` on held-out `Town05_Opt` + `Town10HD_Opt` (`--last 350`):** `object` (cones/barriers) `0–20 m` recall jumped **9×** (`0.070 → 0.632` at **`1.000` precision**, `0.054 m` pos error); `pedestrian` `0–20 m` hit **`0.991` recall / `0.979` precision** (`40–70 m` prec `0.846 → 0.943`); `vehicle` `20–40 m` hit **`0.994` recall / `0.967` precision** (`40–70 m` prec `0.608 → 0.829`); tracker ID switches dropped **−25%** (`40 → 30`).
- **`l11-multi` (`79,189` cutouts across Town10HD, Town03 & Town05):** `99.74%` (`0–20 m`), `99.69%` (`20–40 m`), and `100.0%` (`40–60 m`) held-out accuracy when sure across all three towns (`Town05_Opt` green-light accuracy jumped from `61.4%` on Town10/Town03-only `l10-vert` to `95.5%` per head / `>99%` multi-head voted).

### 4. Historical v0.8 baseline (Town03 City Maneuvers & Town01, `v10m-third` + `e8-long-grid` + `l7`)

The earlier 1M-parameter learned driver shipped in `v0.8.0` / `v0.8.1` (`web/media/learned-drive-348`, retained in the `v0.8.1` release tag) completed 20 of 20 sealed City Maneuvers seeds in Town03 with 0 collisions, 0 red-light violations and 0 yield violations (10/20 passing every grader check; 4/4 paired Eyes+Brain drives matching ground-truth grade, hardest braking 3.14 m/s² vs v0.7's 4.86 m/s²), and 88 of 90 sealed Town01 scripted cases with 0 collisions and 0 red-light violations.

---

## Known limits

- **Right-pass & standstill-behind-obstacle holds on unfamiliar towns:** On Town10HD seed 4, full-stack `S-v3` actively passed 4/4 reached hazards (`0.0 s` stopped), and on Town05/Town03 it passed left-pass double-parked vans and cones cleanly on the fly; however, when approaching a centered stalled car whose only free lane is on the **right** (inner-to-outer pass on Town05 curves) or after coming to a full stop behind cones while traffic blocks the passing lane, the conservative `launch_shift_rate=0.35` still prefers holding safely rather than risking an aggressive standstill squeeze.
- **Pedal & lane-tail polish under live-Eyes jitter:** On live-Eyes `learned-drive-town10-v3-s4`, steering smoothness (`4.88/min`, `1.22` hard, `std=0.0068`) and median lane offset (`0.130 m`) cleared all targets by wide margins, while live detector 1-tick jitter kept `thr_flip = 27.2/min` (vs `17.2/min` on listed inputs and `71.0/min` on `S-v2-r2`) and post-turn/post-pass `open_road_lat_p95 = 0.651 m` (`5.49% > 0.6 m`, down from `30.1%` on `S-v2-r2`).
- **Town05 highway posted limits (`90 km/h`):** `S-v3` was trained mostly on 30 km/h urban streets and caps around `35–38 km/h` on Town05's 90 km/h perimeter highway.
- **Occasional CARLA Traffic Manager gridlocks:** Dense 45-vehicle traffic can occasionally lock up across junctions.
- **Given, not perceived:** Ego pose, road map, route and traffic-light head coordinates are given by the simulator/map.
- **Simulation only:** This is a student research project in CARLA 1.0. It is not comparable to a production autonomous driving system and makes no claims about real-road performance.

---

## Running it

Model weights trained on Waymo data are kept outside this repository (see the licence note below). Commands below run with weights you train yourself or replay the published recording:

```powershell
# Watch the published Town10HD recording (needs only Python 3.12 — no CARLA, no weights)
.\Watch-Learned.cmd

# Unit tests for the R10-v2 architecture, search, losses, practice engine and ONNX contract
.\.local\venv-brain\Scripts\python.exe -m unittest tests/test_brain_r10.py -v

# Train an R10-v2 brain (control, S, or M preset) on packed Waymo + CARLA + replay-sim data
python -m ado.brain.r10.train --preset S --packed <packed_dir> --out <run_dir> --steps 36000 --batch 256 --device cuda

# Export calibrated search.onnx with parity verification
python -m ado.brain.r10.export --ckpt <run_dir>/final.pt --out <run_dir>/search.onnx --mode search --brake --weights '{"event_temp": 2.6}'

# Run a 12-route Town10HD headless exam (listed inputs)
.\.venv-city\Scripts\python.exe -m ado.brain.roam batch --model <search.onnx> --town Town10HD_Opt --seeds 1 2 3 4 5 6 7 8 9 10 11 12 --ports 2468 --rules-engine native --out <folder>

# Record a full-stack Eyes -> Brain Town10HD drive for the 3D display + chase.mp4
.\.venv-city\Scripts\python.exe -m ado.show roam --brain <search.onnx> --eyes <eyes.onnx> --lamps <lamps.onnx> --town Town10HD_Opt --seed 6 --name my-drive

# Render a 1080p film (3D display + 3 cameras) from a built recording
py -3.12 -m ado.show film A:\ADO-Private-Research\show\my-drive
```

The in-car display is described in [learned-display.md](learned-display.md).

---

## Where the code is

| Path | What it holds |
|---|---|
| `ado/brain/r10/model.py` | 42M `R10v2Brain`: geometric scene transformer, kinematic anchor decoder, `agent_future` head, time-aligned World-Model Judge, `ScoreWeights` |
| `ado/brain/r10/search.py` | Deterministic 27-candidate Defensive Split-Decay Search and ONNX wrappers (`InCarPrior`, `InCarJudge`, `InCarSearch`) |
| `ado/brain/r10/losses.py` | Safe-Aware WTA, footprint penalties, 4 s union calibrated Judge BCE, Symlog HL-Gauss value heads, isolated MultiPV ranking KL |
| `ado/brain/r10/practice.py`, `data.py` | GPU-vectorized kinematic synthetic practice engine and 3-source packed data loader |
| `ado/brain/r10/muon.py`, `fast_muon.py`, `train.py`, `export.py` | Muon+AdamW hybrid optimizer, multi-source trainer with atomic resume, and ONNX opset-17 exporter with parity check |
| `ado/brain/replay/`, `ado/brain/rl/` | Vectorized replay simulator (`ReplayEnv`, `ScenarioBank`, fitted vehicle dynamics) and earlier critic/RL tools |
| `ado/brain/roam.py`, `city_native.py`, `city_rules/` | Free-roam Town10HD harness and Python/C++ Traffic Manager `City` minding rules |
| `ado/brain/runtime.py`, `scene.py`, `sim.py` | ONNX runtime planner (`Planner`), `ado-brain-scene-v2` encoder and calibrated path follower |
| `ado/eyes/` | Lidar/radar BEV detector (`bev.py`, `model.py`), tracker (`track.py`), lamp reader (`lamps.py`, `lights.py`), `LightWatch` & live adapter (`runtime.py`, `live.py`) |
| `ado/show/` | Recording (`roam.py`, `capture.py`), building (`build.py`, `screen.py`), serving (`serve.py`) and filming (`film.py`) drives for the 3D display |
| `tests/test_brain_r10.py`, `tests/test_roam_world.py`, `tests/test_city_native.py`, `tests/test_eyes_*.py` | Architecture, ONNX parity, perception, and Python-vs-C++ `City` parity tests |

---

## Licence note

The planner is trained on the Waymo Open Motion Dataset, which is licensed for non-commercial use only. Weights, samples and calibration derived from it are kept strictly outside this repository and are not distributed. The published recording in `web/media/learned-drive-town10-v3-s4` was made with `S-v3` + `e14-ft` + `l11-multi` and is released under the Waymo Dataset License Agreement for Non-Commercial Use; its folder holds the notice, the attribution, the SHA-256 checksums and a copy of the agreement. The source code in this repository is under the project's MIT licence.

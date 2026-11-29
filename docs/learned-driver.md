# The learned two-network driver

ADO's earlier drivers, up to v0.7, fit speed targets from demonstrations and then decide what to do with hand-written rules: when to yield, when to pull out, how close to come. This driver has no such rules. Two neural networks do that work: one perceives, one plans. The split follows the published shape of Waymo's driver, at a scale one PC and a rented GPU can train.

This page explains how it is built, how it was trained and tested, what it scored on seeds that nothing was tuned on, and where it falls short.

## How it fits together

```mermaid
flowchart LR
    L[Lidar sweeps] --> D
    R[Radar returns] --> D
    C[Camera images] --> G
    D[Detector network] --> T[Tracker]
    G[Light reader network] --> S
    T --> S[Scene: road users and light colours]
    M[Map and route] --> P
    E[Car's own position and speed] --> P
    S --> P[Planner network]
    P --> F[Path follower]
    F --> W[Steering, throttle, brake]
```

| Part | What it is | Learned? |
|---|---|---|
| Detector | Convolutional network over a bird's-eye grid of lidar and radar. Finds vehicles, pedestrians, cyclists and loose objects, with size, heading and velocity. | Yes |
| Tracker | Pairs each tick's boxes with the ones before, so a road user keeps one identity and a steady box. | No, bookkeeping |
| Light reader | Small network that reads a signal head's colour from a camera cut-out. It has been shown red and green only. | Yes |
| Planner | Transformer that turns the scene, the map and the route into six candidate paths with a confidence each. | Yes |
| Path follower | Turns the chosen path into steering and pedals. | No, a fixed controller |

Given to the driver, not perceived: the car's own position and heading, the road map, the route to follow, and where each signal head hangs. Everything about other road users and the colour of the lights comes from the two perception networks.

## The eyes

Code: `ado/eyes`.

**Detector.** Lidar points from the current sweep and four earlier ones (0.1, 0.2, 0.4 and 0.8 s back) are brought into the car's present frame and counted into 0.25 m cells. The current sweep is split into height slices, and each earlier sweep adds coarser ones, so something that moves leaves a trail the network can read a speed from. Radar adds where each return landed and how fast that point moves along the beam. The network looks at the grid at three scales (cells of 0.5, 1 and 2 m) and answers, per 0.5 m cell, how likely a box centre of each kind is there and the box's exact place, size, heading and velocity.

The grid covers 100 m behind and ahead of the car and 52 m to each side. An earlier grid ended 48 m behind, and on one test drive the planner pulled out to overtake in front of a car coming up at 40 km/h from 69 m back that was not in its list (there was no contact). On two recorded drives the detector was not trained on, the longer grid lists 98 to 99% of the moving vehicles 48 to 70 m behind in line with the car, where the shorter one listed half or fewer. The far ends of the grid are weaker: a moving vehicle is listed about 56% of the time 70 to 100 m behind and about 71% of the time 80 to 100 m ahead.

**Tracker.** The detector answers every tick afresh. The tracker holds each road user's identity from tick to tick, filters position and velocity, settles which way a box points and carries a track through a short gap. It knows nothing about roads or rules.

**Light reader.** For each signal head the map says is in view, a cut-out of the camera image goes to a small network that answers red, yellow, green or dark. Only an answer it is sure of is believed, and a colour is kept for 2 seconds after the last sure reading. On held-out cut-outs it reads 99.3% correctly. Every cut-out it was trained and tested on is red or green: the recorded drives show no yellow light and no dark head, so those two answers are untried.

**Training.** Both networks were trained on drives recorded in the simulator with the car's own sensor rig: seven drives for training and two held out, one to pick the detector's checkpoint and one to score it. The closed-loop test drives are on seeds that were never recorded. The detector's labels are the simulator's own boxes, limited to what a lidar return actually touched; the light reader's are the simulator's own light states.

## The brain

Code: `ado/brain`.

**Input.** One scene per tick, all in the car's frame: the car's speed; the route as 20 points over the next 60 m; up to 32 road users, each as place, heading, velocity, size and kind; up to 48 pieces of lane centre-line; and up to 8 traffic controls, each as a stop point, its colour and whether it is on the route.

**Network.** About one million parameters. Every item becomes a token, four attention layers let the tokens read each other, and six learned queries each decode one candidate path: eight points, half a second apart, covering the next four seconds. A second head scores the candidates. The top-scored path is driven. Training uses a winner-takes-all loss, so each candidate is free to stand for a different choice, such as go, wait or pull out.

**What it learns from.**

| Source | Size | What it gives |
|---|---|---|
| Waymo Open Motion Dataset | 2.4 million samples | How people drive: speeds, gaps, turns, giving way |
| Demonstrations by ADO's v0.7 driver in the simulator | about 240,000 samples from 22 drives | The course's own situations: cones, barriers, a stopped bus, a cyclist |
| Designed practice examples, made during training | a share of every batch | Situations recorded driving almost never shows |

A quarter of every batch is drawn from the simulator demonstrations. Seven of those drives are written out with only the road users a lidar return touched, and three of them once more as an early detector listed them, so the planner also learns on lists with the sensors' gaps in them.

**Designed practice examples.** Recorded drivers are careful, so the data rarely shows what to do when things are already close. Each of the following was added after a test drive failed and the cause was traced. In every case a recorded scene is altered and a physically smooth answer is worked out for it.

| Practice | What is added to the scene | The answer shown |
|---|---|---|
| Stopped obstacle | A standing car or pedestrian on the route | Brake at 2 m/s² to stand a set distance short |
| Slow vehicle ahead | The same, but crawling along the route at up to 5 m/s | Close up and follow |
| Crossing traffic | A vehicle or pedestrian on a course across the path | Hold short until it has passed |
| Lingering pedestrian | A pedestrian who reaches the path early and stays | Come up able to stop |
| Left turn, already turning | An oncoming car as the path swings left | Wait short of its lane |
| Left turn, still ahead | An oncoming car while the turn is up to 45 m off, some only just setting off | Slow early and wait before the junction |
| Car waiting opposite | A standing car at the far side of the junction | Approach at 13 km/h at most, then carry on |
| Red light | A red stop point on the route, from 3 m to 40 m ahead | Roll up and stand 2 m short |
| Sharp bend | The whole scene ahead bent into a corner of 5 to 14 m radius | Slow in time to take it at 2 m/s² across the car |
| Car at rest | The car's own speed set to zero in a scene the driver drove through | Pull away |
| Bystander | The same, with a pedestrian standing clear of the road | Still pull away |
| Off the line | The car moved sideways or turned a little | The path back |

Three lessons came out of building these. An answer has to be smooth: the first versions cut the recorded path off dead at the stopping point, and the planner learned to brake late and hard. It has to reach right up to the hazard: red lights were at first never nearer than 6 m, and the planner crept over the line. And it has to include the moving case: with only standing obstacles to learn from, every version drove into the back of a car crawling at 5 km/h.

## The path follower

Code: `Follower` in `ado/brain/sim.py`.

The follower steers for a point on the chosen path and sets the pedals to hold the path's speed. It was calibrated from recorded drives of this car: how tightly it really turns per unit of steering, what each throttle position really gives, and how fast it slows with both pedals up. Three corrections made during this work matter to the results:

- **Drag by speed.** With both pedals up the car slows at about 0.15 m/s² below 11 km/h, not the 0.4 first assumed, so it rolled past where the plan stopped.
- **Nearer aim in bends.** Aiming a fixed distance ahead puts the aim point round a tight corner, and the straight line to it cuts the bend.
- **Stop where planned.** When a plan ends at rest, brake to be standing within the distance the plan covers. Before this, each new plan rolled on a little and the car crept at walking pace up to a stop line.

## How it was tested

Every drive is closed-loop in the CARLA simulator: the driver's own choices decide what it sees next.

**Realism settings.** The planner was at first tested on the simulator's full knowledge and looked better than it was. From then on every test used:

- only the traffic lights a camera on the car could read (about 15% of the lights the simulator lists)
- the light reader's 2-second memory
- only road users inside the detector's coverage
- the corrected follower

**Two courses.**

- *City Maneuvers* in Town03: 1.72 km with 13 staged encounters among other traffic, graded by the published v0.7 grader. Two of that grader's checks read v0.7's internal state and are replaced here by checks on the scene.
- *Town01 suite*: nine short scripted cases (clear road, pedestrian, occluded pedestrian, lead car, braking lead car, right turn, red light, left turn across oncoming traffic, mixed trip). No Town01 drive is in the training data. The same nine cases were used on other seeds during development, though, and several practice examples were designed from failures seen in them, so the sealed Town01 seeds test new starting positions and timing, not new kinds of situation.

**Paired drives.** The eyes' output feeds the brain, with a ground-truth drive of the same seed alongside, so a difference can be put down to the eyes or to the brain.

**Seeds.** Development seeds were used freely. City seeds 260 to 279 and Town01 seeds 101 to 110 were sealed until one version was frozen, then driven once. The plan for that run, including what would be reported, was written before the first sealed drive. A sealed city seed is new traffic and new timing on the course the demonstrations were recorded on; it is not a new road.

**Training runs differ.** Training the same recipe twice gave noticeably different drivers. The final recipe was therefore trained four times (three alike, one with one extra option); all four completed every development city drive without a violation, and the best on development drives was frozen.

## Results on the sealed seeds

Planner `v10m-third`, detector `e8-long-grid`, light reader `l7`. One drive per seed, none repeated.

**City Maneuvers, 20 seeds, brain alone**

| | Result |
|---|---|
| Completed the course | 20 of 20 |
| Collisions, red-light violations, yield violations | 0 |
| Encounters handled | 250 of 260 |
| Passed every check of the published grader | 10 of 20 |

All ten drives that did not pass every check are on the two "clear feeder" traffic schedules, and the one unhandled encounter is the same each time: overtaking a slow vehicle. In all ten the driver stayed behind it for 13 to 17 seconds, pulled out with no vehicle in the next lane within 100 m behind or 60 m ahead, passed with 3.5 m between centres and returned to its lane. The grader counts the encounter only if the driver was still waiting when scripted traffic came past in the next lane. On the plain clear-feeder schedule no driver, v0.7 included, has scored it.

**Town01, 10 seeds, nine cases, brain alone**

| | Result |
|---|---|
| Completed | 88 of 90 |
| Collisions | 0 |
| Red-light violations | 0 |
| Lane departures | 1 |
| Stalls | 1 |
| Yield violations by the suite's stop-line rule | 8, all on left turns |
| Left turns completed without a collision | 10 of 10 |
| Hardest braking on any left turn | 2.2 m/s² |

By the suite's strict count 80 of 90 are clean. Eight of the other ten are left turns where the car rolls into the junction to wait for the oncoming car; the suite records a yield violation whenever the car crosses the stop line before the oncoming car has passed. Two training runs of one recipe scored 6 of 12 and 0 of 12 on that rule, so it was not used to choose the version.

**Eyes and brain together, 4 seeds**

| Traffic schedule | With the eyes | Brain alone on ground truth |
|---|---|---|
| Continuous | passed, 13 of 13 | passed, 13 of 13 |
| Later gap | passed, 13 of 13 | passed, 13 of 13 |
| Clear feeder, later gap | completed, 12 of 13 | completed, 12 of 13 |
| Clear feeder | completed, 12 of 13 | completed, 12 of 13 |

Same grade as ground truth on all four, with no collision or violation in the eight drives. A sibling training run had already been driven on these four seeds when the version was chosen, so for the planner they were not strictly blind; for the eyes they were.

**Against v0.7 on City Maneuvers**

Medians per completed drive. All three columns are different seeds. v0.7 drove from its own cameras, lidar and radar at low graphics quality, which weakens its cameras, so pass counts are not compared. The middle column is the learned driver from its own detector and light reader (four drives). The last is the planner alone on the simulator's list cut to the detector's coverage (the 20 sealed drives). In both learned columns the car's position and the map are given.

| Measure | v0.7, own sensors (19 drives) | Learned, own eyes (4 drives) | Learned, planner alone (20 drives) |
|---|---|---|---|
| Time round the course | 363 s | 344 s | 343 s |
| Hardest braking | 4.86 m/s² | 3.14 m/s² | 3.15 m/s² |
| Brake applications over 3 m/s² | 9 | 1 | 1 |
| Share of moving time braking over 2 m/s² | 8.0% | 2.2% | 2.2% |
| Jerk, worst 1% of the drive | 7.24 m/s³ | 3.79 m/s³ | 3.64 m/s³ |
| Hardest pull-away | 2.47 m/s² | 4.01 m/s² | 3.91 m/s² |
| Closest to the crossing pedestrian | 4.70 m | 3.52 m | 2.83 m |
| Closest to the cyclist | 5.83 m | 4.46 m | 4.40 m |

The learned driver is quicker and far smoother under braking. v0.7 pulls away more gently and leaves more room for the pedestrian and the cyclist.

## Known limits

- **Indecision.** On one sealed drive the car stopped correctly for a red light, then after it changed flipped between "go" and "stay" several times a second and crawled until the test timed out. Nothing makes the planner keep a choice from one tick to the next.
- **Tight corners in an unfamiliar town.** One lane departure in 20 sealed right-turn and trip drives.
- **Firm braking for pedestrians in Town01.** It stops well clear every time, but typically at 3.3 to 3.9 m/s².
- **Overtaking order.** It overtakes when the lane is clear, which the published grader does not count on two of four traffic schedules.
- **Speed.** About 42 km/h at most on a 40 km/h course. This is reported, not graded.
- **A few seconds slower from the eyes.** The frozen planner takes 2.4 to 5.3 s longer on the eyes' list than on ground truth cut to the same coverage. The cause has not been examined.
- **Narrow training ground for the eyes.** The detector and the light reader were trained and tested on the same city course, with different traffic.
- **Not perceived.** The car's position, the map and the positions of the signal heads are given.
- **Yellow lights.** The light reader has never seen one, and this course shows none, so nothing here says how the driver handles a yellow.

This is a student project in a simulator. It is not comparable to a production driving system, and nothing here says how it would drive on a real road.

## Running it

The model weights are not in this repository (see the licence note below), so these commands need weights you have trained yourself.

```powershell
# One City Maneuvers drive by the planner alone, with the test settings used above
.\.venv-city\Scripts\python.exe -m ado.brain.city student --model <brain.onnx> --seed 212 --readable-lights --light-hold 2 --speed-drag --near-in-bends --eyes-reach --stop-where-planned --out <folder>

# The Town01 suite
.\.venv-city\Scripts\python.exe -m ado.brain.gate --model <brain.onnx> --out <folder> --readable-lights --light-hold 2 --speed-drag --near-in-bends --eyes-reach --stop-where-planned

# Compare drivers on comfort and clearances
.\.venv-city\Scripts\python.exe -m ado.brain.scorecard --group A <drive folders> --group B <drive folders>

# Watch a recorded drive on the in-car display
.\.venv-city\Scripts\python.exe -m ado.show serve
```

The in-car display for these drives is described in [learned-display.md](learned-display.md).

## Where the code is

| Path | What it holds |
|---|---|
| `ado/eyes/bev.py`, `model.py`, `train.py` | The detector: its grid, network and trainer |
| `ado/eyes/track.py` | The tracker |
| `ado/eyes/lamps.py`, `lights.py` | The light reader and which heads a camera can see |
| `ado/eyes/drive.py`, `runtime.py` | Paired drives: the eyes feeding the brain |
| `ado/brain/scene.py` | The scene the planner reads |
| `ado/brain/model.py` | The planner network |
| `ado/brain/train.py` | The trainer and every designed practice example |
| `ado/brain/sim.py` | The simulator adapter and the path follower |
| `ado/brain/city.py`, `gate.py`, `scorecard.py` | The two test courses and the comparison |
| `ado/show` | Recording and serving drives for the in-car display |
| `tests/test_brain_*.py`, `tests/test_eyes_*.py` | Unit tests |

## Licence note

The planner is trained on the Waymo Open Motion Dataset, which is licensed for non-commercial use only. Weights, samples and calibration derived from it are kept outside this repository and are not distributed. The one published recording of this driver, in `web/media/learned-drive-348`, was made with that planner and is released under the Waymo Dataset License Agreement for Non-Commercial Use; its folder holds the notice, the attribution and a copy of the agreement. The code here is under the project's MIT licence.

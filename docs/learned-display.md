# The learned driver on the in-car display

The Drive page plays recordings made by the learned two-network driver: the "eyes" (lidar and radar detector, tracker and traffic-light lamp reader, `ado/eyes`) feeding the "brain" (42M `R10-v2` geometric World-Model Judge planner, `ado/brain/r10/`). The page is the same one that plays earlier recordings. What it draws for such a drive comes strictly from the networks, and it says so.

## Run it

The current recording published with the site (`v0.9.0`) is `web/media/learned-drive-town10-v3-s4` (planner `S-v3`, multi-town detector `e14-ft`, 3-town lamp reader `l11-multi`, Town10HD free drive seed 4: 1,490.0 m complete in 521.4 s, 99.3/100 score, 0 collisions, 0 red lights, 0.0 s off-road, 0 towed obstacles — all 4 reached hazards actively passed without stopping — 5,214 ticks). It is the entry in `web/media/viewer-catalog.json`, so the public Drive page opens on it, and it needs no server beyond plain static files. The earlier v0.8 Town03 recording (`learned-drive-348`) remains in the `v0.8.1` release tag. The planner was trained on the Waymo Open Dataset, so the recording carries `NOTICE.md` and a copy of the Waymo Dataset License Agreement for Non-Commercial Use in its folder, and the "Learned driver" card shows that sentence with a link to the notice. The Console, Map and frame inspector pages play it too; the Console outlines the traffic-light cut-outs the lamp reader was shown (scaled accurately to the source `front_optical` 1280×720 view), since this driver has no camera object detector.

Every other recording of the learned driver, the drives they are built from and the trained model files stay outside the repository, under `A:\ADO-Private-Research\show`. The commands below build and play those. A recording is copied into `web/media` by hand, with its notice and licence files, only when it is to be published. Three commands, all from the repository root with `.venv-city`:

```
.venv-city\Scripts\python.exe -m ado.show serve
```

opens the Drive page in the browser on the newest built recording (http://127.0.0.1:8760, this computer only). Other recordings are in the Run list at the top, ahead of the v0.7 drives. A recording that is both in the private folder and published in `web/media` is listed once, from the private folder. Ctrl+C stops it. A recording built while it runs appears in the Run list after reloading the page. If the port is already taken by a server started earlier, it says so instead of starting a second one.

```
.venv-city\Scripts\python.exe -m ado.show build A:\ADO-Private-Research\eyes\drives\<drive folder>
```

makes a finished paired drive playable. It needs no simulator and takes about half a minute. A drive made by `ado.eyes.drive` has no camera footage and no lidar returns, and the screen says so.

```
.venv-city\Scripts\python.exe -m ado.show capture --brain <brain.onnx> --eyes <eyes.onnx> --lamps <lamps.onnx> --seed 344 --speed-drag --near-in-bends --stop-where-planned
```

drives the course again with the traffic schedule and crossing delay the paired drives of that seed use, and keeps the five cameras' pictures and a thinned lidar and radar sweep of every tick, then builds the recording. It is `python -m ado.eyes.drive` with the same options, rig and scoring; nothing is added to the car. It needs the simulator with rendering, takes about 25 minutes, and should only run while the PC is free. It does not watch for a game starting: stop it by hand if the PC is needed. The recording `learned-drive-344` was made with exactly this command (planner v10h-ahead, detector e8-long-grid, lamp reader l7) and passed the course: 13 of 13 encounters, no collision or violation. `learned-drive-348` is the same with the frozen planner v10m-third on seed 348, and passed the same way.

## Other towns, free drives and a film

```
.venv-city\Scripts\python.exe -m ado.show towns Town10HD_Opt Eixample
```

exports what the display needs to draw a town (lanes and buildings into `web/media/towns`, signal posts, lane paint and crossings into `web/media/map-features`) from the simulator's own road description. It starts the simulator without rendering, so it needs no graphics card time. Town03, Town10HD and Eixample are there.

A free drive through a town has no staged course. Its harness makes one `ado.show.recorder.Recorder` and calls it once per tick with what the driver saw and decided; the module's opening text lists what to pass. The folder it leaves is built like a course drive. Such a recording shows a "Hazard" line and hazard marks on the timeline where the course showed its encounters, and its card heading gives the distance driven and the collisions and red lights counted, since there is no course grade. Those come from the harness's own bookkeeping and are listed under "Given".

```
.venv-city\Scripts\python.exe -m ado.show roam --brain <search.onnx> --eyes <eyes.onnx> --lamps <lamps.onnx> --town Town10HD_Opt --seed 4 --length 1500 --vehicles 45 --walkers 50 --hazards 6 --name learned-drive-town10-v3-s4
```

drives a full Town10HD (or `--town Town05_Opt --course hazardous-city --variant 1`) route with traffic and staged hazards using live Eyes and Brain, keeps all five onboard cameras plus a 1280 × 720 chase camera, thinned lidar/radar, tracker IDs, accurately sized lamp cut-outs and all candidate paths, and builds both the display recording and `chase.mp4` into `A:\ADO-Private-Research\show\<name>`. The published `learned-drive-town10-v3-s4` recording was made with exactly this command (`S-v3/search.onnx`, `e14-ft/eyes.onnx`, `l11-multi/lamps.onnx`).

### Display & tracker fidelity fixes (v0.9.0 v3 rework)

Visual inspection of earlier recordings revealed 11 display and tracker artifacts, all fixed and verified on live WebGL renders:
1. **Cones & barriers** now map cleanly to `traffic_cone` / `barrier` instead of spinning gray `unknown` cubes (`ado/show/screen.py`, `web/learned-drive.mjs`).
2. **Stationary car jitter** damped with stationary position/velocity/yaw deadbands and gentler size EMA (`ado/eyes/track.py`).
3. **Pedestrian ↔ vehicle cross-pairing** blocked in the tracker alongside cross-class exclusion in `e14-ft` (`ado/eyes/track.py`, `ado/eyes/bev.py`).
4. **Sidewalk ghost vehicles** filtered via `weak_confirm=4` hits for low-confidence stationary vehicles (`ado/eyes/track.py`).
5. **Traffic-light pole & mast-arm alignment** matches `governs_yaw` within `50°` and `14 m` with one arm per `(post, light)` group (`ado/show/screen.py`, `web/signal-heads.js`).
6. **Behind-camera looming signal booms** fade out automatically behind the follow camera (`web/signal-heads.js`, `web/perception-scene.js`).
7. **Underpass road clipping & seams** fixed by lowering the scene floor below `minZ - 0.25` and overlapping lane end-caps in both 3D and `city.html` (`web/perception-scene.js`, `web/city-view.js`).
8. **Multi-level overpass height jumps** prevented by bounding `height(x, z, near)` within `3.5 m` of `near` (`web/perception-scene.js`).
9. **Front-camera lamp box scaling** now carries the true `front_optical` (`1280×720`) image dimensions instead of defaulting to `front` (`640×360`) (`ado/show/roam.py`, `ado/show/recorder.py`).
10. **Hazardous City course labels** flow cleanly from `roam.py` into `entry.json` and `manifest.json` (`ado/show/roam.py`, `ado/show/build.py`).

```
py -3.12 -m ado.show film A:\ADO-Private-Research\show\<recording>
```

makes `film.mp4` in the recording's folder: 1920 x 1080, the 3D view on top and the left, front and right cameras below. It is drawn tick by tick from the recording with the display's own scene code, not grabbed from a screen. It needs Playwright with Chromium and FFmpeg. On the graphics card, 20 seconds of driving took 13 seconds to film.

## What is on the screen

| On the screen | Where it comes from |
|---|---|
| Cars, trucks, pedestrians, cyclists and plain boxes | The list the eyes hand the planner on that tick, drawn as listed: place, heading, length and width. The detector network finds road users in the lidar and radar returns, and the eyes' tracker (hand-written, not a network) numbers and steadies them. The display adds nothing, holds nothing and turns nothing to fit a lane. A road user the eyes miss is missing, and one listed back to front is drawn back to front. |
| Lit traffic-light heads | The lamp reader network's colour for that light, read from camera cut-outs of its mapped heads. The eyes keep a colour for 2 s after the last reading, and one colour lights every head of that light. A light with no colour stays unlit. The card counts lights, not heads. |
| The green band ahead of the car | The brain network's path that was followed on that tick (4 s ahead). |
| The blue band behind the car | Given, not planned: the last 70 m the car actually covered, from its recorded positions. |
| Pale thin lines inside the green band, each ending in a dot | The other paths the brain weighed. They mostly run along the same line and differ in how far they get, so the dot marks where each would have the car after 4 s. A firmer line had more of the planner's confidence. |
| Camera views, lidar and radar returns | What the car's sensors delivered on that tick (captured drives only). The lidar and radar dots are switched off when the page opens; the Returns button (or R) shows them. The lamp reader's cut-outs are outlined in the camera view. The screen keeps up to 800 lidar returns of each sweep (road surface and anything above 5 m left out), so the count in the sidebar is what is drawn, not what the scanner returned. |
| The car itself, the road, lanes, the route line, unlit signal heads and their poles | Given, not perceived: the car's position and heading are taken from the simulator, and the road, the route and where the signal heads hang come from the map. |
| Speed, pedals, steering | Measured from the car. The pedals and steering come from a fixed path follower, not from a network. |
| "Scenario" line and the encounter list | The course's own bookkeeping of which staged encounter is under way. The driver does not see it. |

The "Learned driver" card at the top of the sidebar repeats this split on the page, shows what the two networks produced on the current frame, the course grade of the drive, and which models drove.

Simulator ground truth of other road users is not drawn anywhere on the Drive page for these recordings.

The night display is styled after the visualisation in Waymo's video "Demonstrably Safe AI For Autonomous Driving": a dark navy street seen from above and behind, other vehicles as pale-blue see-through shapes, people as cream figures on a round disc, cones in orange, buildings as dark see-through blocks, a green band ahead of the car and a blue one behind it. Along with the colours and the camera angle, the restyle added the blue band, made the outlines under vehicles and the short trails behind moving road users faint, and starts with the lidar and radar dots switched off. What the networks produced is still drawn as the table says. Marked crossings are drawn the way this town paints them (two lines), not as zebra bars.

Two things on the screen are stand-ins. The eyes name four kinds (vehicle, pedestrian, cyclist, object), so a vehicle gets the car, truck or bus symbol its listed length suggests. The eyes list no heights, so symbols have a usual height for their kind.

For a drive that was not captured, three things are filled in afterwards and the card lists them: the planned paths are worked out again by running the planner on the saved list (the build refuses the drive unless they match what the drive noted on every tick), road-user numbers are given by following each one from tick to tick, and the signal heads are placed from the light table of another drive on the same map.

## How it is put together

- `ado/show/screen.py` writes one display frame per tick, marked `perception_version: "learned-v1"`.
- `ado/show/build.py` joins a drive's files into `replay.json.gz`, `manifest.json`, `entry.json`, `town.json` and the camera films.
- `ado/show/capture.py` runs the paired drive with the pictures, returns, tracker numbers, lamp cut-outs and all candidate paths kept. It swaps three classes of `ado.eyes` and `ado.brain` at run time for subclasses that remember what passes through them; their code is not edited.
- `ado/show/serve.py` serves `web/` as it is and answers `/media/<recording>/…` from the private folder.
- `web/learned-drive.mjs` hands the eyes' list to the scene as listed, bypassing the memory in `web/object-memory.mjs` that steadies v0.7's tracker. `web/learned-paths.js` draws the candidate paths. The card is in `web/index.html` and `web/ado-home.js`.
- Tests: `tests/test_show_screen.py` and `tests/test_learned_drive.mjs`.

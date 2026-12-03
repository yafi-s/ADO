# Planner reinforcement learning

The planner produces fresh paths every 0.1 s. Collection samples a candidate index at the configured temperature. `--hold-ticks K` uses that index for K scored ticks, taking its new waypoints each tick. The default is 1. Evaluation selects the highest-scoring candidate every tick. The deployed planner takes the same eight scene inputs and returns paths and logits.

## Start a run

Use an environment with NumPy, PyTorch, ONNX and ONNX Runtime. This example assumes a single town, training seeds 13–89 and fixed validation starts from seeds 90–99. Substitute the bank, matching town map, checkpoint and starts for your run.

```powershell
python -m ado.brain.rl.train --bank captures/scenarios --map captures/town_map.npz --init checkpoints/initial/checkpoint.pt --out runs/planner-rl --device cuda --envs 512 --horizon 64 --iters 100 --eval-starts captures/eval-starts.json --train-seeds 13:89 --eval-seeds 90:99
```

Each entry in the starts JSON identifies a scenario and its first scored tick, for example `[{"scenario":"drive-090.npz","tick":240}]`. With the default `--warmup-ticks 20`, the first policy action for this example is at tick 220. Replay clamps the ego to the recording while its control memories warm. Paths are relative to the bank. An integer scenario indexes the sorted bank-relative NPZ filenames starting at zero, excluding the supplied map. Replay validates the warm-up and episode window. Repeated entries count as repeated starts.

Both pools use replay's training split (seeds 13 and above). The trainer withholds the fixed starts' **capture seeds** from training, including when the requested ranges overlap. An explicit evaluation range reserves that entire range. Without ranges, training uses the remaining eligible seeds. By default, training draws uniformly with replacement over legal scenario/tick pairs. All selected scenarios share one town. The map pack needs to match that town.

`--env-workers N` gives each of N host processes a contiguous block of cars and an independent random stream derived from the run seed. Each process loads its training bank and its share of evaluation work. The same processes serve both environments. Observations, chosen paths, resets and per-tick results use shared memory. The planner runs once per batch in the main process. The default of zero runs replay in-process. Set the same worker count on resume.

`--focus-starts FILE --focus-share P` mixes listed training releases into the uniform sampler. The list uses the evaluation JSON format. Each reset independently chooses the list with probability P, then draws an occurrence uniformly. Repeated entries have proportionally greater weight. The trainer validates every listed tick, including its warm-up and episode horizon, before the first rollout. A withheld evaluation seed is an error. The default share is zero. With a list configured, each iteration logs `focus_starts`, the number of episodes drawn from that list, including the initial batch in iteration one. Checkpoints retain the file digest, share and sampler state.

The initial weights follow the replay checkpoint loader's evaluated raw/EMA selection. The final imitation `checkpoint.pt` can take its lane version from the accompanying `metrics.json`. Supply `--lane-version v1` or `v2` for an older checkpoint without lane metadata. Training and evaluation use the fitted `ado-ego-response-1` by default. `--response follower-table` selects the baseline, or pass a response parameter JSON path. Both exports use the selected lane format.

## Objective and defaults

- The critic is a separate two-layer MLP over the mean of the normalized decoder queries. Dropout and speed dropout stay disabled during collection and optimization so that PPO can reproduce the collection likelihoods. Collection runs one batched action forward per tick. Endpoint values are evaluated separately in bounded batches. Rollout observations and frozen targets live in host memory.
- `--scope decoder` trains the learned queries, decoder, final normalization, path head, score head and critic. `score` trains the score head and critic. `all` also trains the scene embeddings and encoder. The optimizer is Adam at `1e-4`, with a separate `1e-5` encoder rate in full-network training.
- Collection defaults to 512 slots, 64 ticks, temperature 1 and seed 17. PPO runs three shuffled epochs with 64 rows per minibatch. It normalizes advantages across valid rollout rows, clips the policy ratio at 0.2, uses GAE λ = 0.95, multiplies critic MSE by 0.5, awards 0.01 times categorical entropy and clips the combined gradient norm at 0.5. PPO updates use full precision. The CLI defaults to CPU and two math threads.
- The anchor is the exact initial planner, fixed for the entire run. Matched candidate and waypoint indices incur a coordinatewise smooth L1 loss in metres. The categorical penalty is KL(frozen ‖ current) at the collection temperature. Each loss defaults to a coefficient of 0.1 and has a separate flag, `--path-coef` or `--kl-coef`. The learner caches reference outputs once per valid state per iteration.
- In `--scope score`, collection saves the normalized decoder queries for each scored decision in host FP32, including pending held choices. The two score heads and critic use those queries for PPO, anchor KL and diagnostics. Frozen candidate paths have zero anchor distance. `--no-score-cache` selects the full-forward reference. Decoder and all-parameter updates use full observations. A separate supervised minibatch still requires encoding its own inputs.
- `--amp` enables CUDA FP16 autocast in the planner's feature extractor during collection and evaluation. The score, path and value heads operate in FP32, as do the losses and optimizer. The default is off.
- A counted contact or red crossing ends a choice and episode immediately with zero bootstrap. Length and coverage cuts bootstrap from the pre-reset endpoint and stop the GAE trace. Warm-up actions contribute zero samples, reward, driving time and events. An iteration updates the learner when at least one scored choice finishes.
- A choice covering d ticks stores its starting observation, sampled index and original log probability once. Its reward is the sum of the d tick rewards discounted at the per-tick rate. Its bootstrap uses `discount**d`, and GAE applies one lambda per completed choice. The collection horizon counts physical vector steps. The trainer carries an unfinished choice across collection windows and checkpoints, including its starting likelihood. API callers collecting successive windows should supply the same `TrackReturns`.
- The shipped reward gives one point per forward metre, clipping each tick to [0, 1.5] m. Off-road and oncoming ticks cost 0.5 and 0.15. Vehicle and cyclist contacts cost 40 + 8v, pedestrian contacts cost 80 + 10v, and object contacts cost 10 + 2v. Here v is the live endpoint speed in m/s. A red crossing costs 40. Simultaneous counted events add. A coverage cut gives zero reward. Discount is 0.995 per tick and episodes last up to 150 ticks. Override individual fields with `--reward` and a JSON object using the keys in [reward.json](reward.json).
- Supervised loss defaults to zero. `Learner.update(samples, supervised=iterator)` accepts the imitation trainer's `(inputs, future, ...)` batches. Set `--supervised-coef` to weight `planning_loss`. The CLI accepts `--supervised <folder>` containing `train-*.npz` with the eight inputs and `future`. It loads those shards into host memory and samples one logged minibatch with replacement per PPO minibatch.

## Evaluation and checkpoints

The starting planner runs first. Its results go into `baseline.json`. Every fifth iteration the learner drives **every fixed start once**, greedily, in batches of up to 64. Evaluation counts a slot until its first termination. The default selection gate requires at least 90% of starting **total signed metres** on the identical list. Eligible checkpoints rank by lowest combined counted contact and red-light rate per driving hour, then greater progress. The earlier checkpoint wins a complete tie. The starting planner is the fallback. Set `--progress-basis per-hour` to gate on pace, `--min-progress-fraction` to change the floor, or `--select-by return|progress` to change the ranking. `--eval-every` controls the cadence, including across restarts.

`metrics.jsonl` has one line per training iteration. Counts and signed reward components are totals for that collection window. Rates divide by valid ticks × 0.1 s. Progress is also logged before reward clipping. The off-road and oncoming rates are seconds per driving hour. Standing means speed below 0.2 m/s. Mean return is the mean **undiscounted completed-episode return**, including earlier windows of those episodes. It is null when no episode completed. Evaluation uses the same units. `unseen_red` and `unseen_red_per_hour` report red crossings without a timely listed warning. These crossings carry no red-light fine and the episode continues.

Anchor distance is mean Euclidean waypoint displacement in metres. KL and choice entropy describe the updated policy at decision starts. Choice disagreement compares the sampled action to the frozen planner's greedy action. Value loss is the optimization MSE. Explained variance compares the final critic with rollout return targets and is null for constant targets.

`valid_ticks` counts scored ticks, `physical_ticks` includes warm-up, and `decision_count` counts completed PPO rows. The corresponding driving hours use only scored ticks. Evaluation also reports `executed_slot_ticks`, which includes padding and slots that already finished. Training logs `env_ticks_per_second` (scored) and `physical_env_ticks_per_second` (total) over collection plus learning. Observe, model and step timings include warm-up. The `warmup_*` phase estimates apportion shared vector calls by the fraction of warm slots. Endpoint values and terminal resets belong to the scored work. Periodic evaluation has its own timer.

During worker collection, each step returns its original endpoint and handles contact or red-light resets before packing the next observation. These operations share one worker round trip and contribute to `step_seconds`. Compare `observe_seconds + step_seconds` across worker counts for total host cost. Evaluation runs the greedy planner once per tick. With workers or AMP, inference and observation packing skip padding and completed slots.

The output folder retains `start.pt`, `best.pt`, `last.pt`, `last-1.pt` and `last-2.pt` as iterations become available. Each contains planner `state` and `config`, critic, optimizer, iteration, RNGs, the replay snapshot, unfinished episode returns and pending choices. The initial planner in `start.pt` supplies the anchor at restart. Retention rotates before writing a replacement, and best uses a hard link where supported. Checkpoint publication precedes log append so a restart can recover an interrupted line. On completion the existing exporter writes `best.onnx` and `last.onnx` and checks parity.

Resume with the same inputs and training flags, append `--resume`, and set `--iters` to the **total** desired iteration count. The initial checkpoint for resume is already in the output folder. A round 1 planner checkpoint can supply `--init` for a new run. Exact continuation requires the new replay snapshot and held-choice state. Input checks use file names and NPZ member sizes and CRCs. Use the same software, device and thread count for exact reproducibility. Recorded scenario and map arrays stay out of the checkpoints.

## Synthetic checks

```powershell
python -m unittest discover -s tests -p "test_brain_rl_*.py"
python -m ado.brain.rl.proof
python -m ado.brain.rl.bench --batch-sizes 64 256 --horizon 4 --warmup 1 --repeats 3
python -m ado.brain.rl.bench --cli --batch-sizes 64 256 --horizon 4 --repeats 3
python -m ado.brain.rl.bench --throughput --json dense-times.json
python -m ado.brain.rl.bench --throughput --paired-host 4 --host-steps 16 --repeats 2
python -m ado.brain.rl.bench --amp-agreement --checkpoint last.pt --bank captures/scenarios --map captures/town_map.npz --eval-starts captures/eval-starts.json --batch-size 64
```

The throughput matrix uses 512 cars, 80 occupied road users in 96 archive slots, and both cache settings for 0, 2, 4 and 8 workers. The paired host check alternates arm order, feeds the same planner paths to both arms and checks each observation and transition. The AMP comparison reports policy speed and index agreement on identical observations along the FP32 trajectory.

The proof retains the original follower-table response, zero warm-up and one tick per choice. It fits six advancing or near-stationary candidates and a mode-neutral occupancy feature on generated seeds 13 and 14. Initially tied scores make greedy selection choose a fast path on both road types. Sixteen score-only PPO updates use 3,584 transitions. The proof uses a small 24-wide planner, 1.4 s episodes, learning rate 0.006, critic coefficient 0.001 and zero anchor coefficients. The short trainer benchmark also defaults to zero episode warm-up so its four-tick windows exercise learning. It accepts `--warmup-ticks` and `--hold-ticks`.

On seeds 15 and 16, eight parked-car starts went from eight vehicle contacts to zero. Their combined progress fell from 15.669 m to 4.836 m. Eight matched open-road starts went from 57.334 m to 57.334 m with zero contacts both times. Two single-thread CPU runs reproduced those results in about 11 s each. This tests ranking prepared alternatives on two generated road geometries. Learning to pass an obstacle and performance on captured drives need separate evidence.

The original in-process CLI measurement on a shared Ryzen 7 5800X used two math threads, the full-size planner, default decoder PPO, a four-tick horizon and three iterations. The wall clock runs from process launch through the last ONNX check. It includes initial and periodic greedy evaluation, checkpoint rotation and export. The numerator counts only training ticks. Synthetic fixture generation precedes the timer.

- At B = 64 the CLI processed 768 ticks in 15.841 s, **48.5 ticks/s**. Observe, model inference, replay step and learning took 0.056, 1.181, 0.042 and 5.410 s. Periodic evaluation took 0.977 s. The remaining 8.175 s includes startup, baseline, log and checkpoint I/O, exports and rollout bookkeeping.
- At B = 256 the CLI processed 3,072 ticks in 36.057 s, **85.2 ticks/s**. The same four phases took 0.162, 5.897, 0.066 and 21.987 s. Periodic evaluation took 0.885 s. The remaining 7.060 s includes startup, baseline, I/O, exports and bookkeeping.

Within those CLI runs, collection and learning alone achieved 114.7 and 109.2 ticks/s. A separate steady-training measurement, after one warm-up and under heavier shared host load, gave 46.9 and 51.8 ticks/s. Learning occupied about 78% and model inference about 20–21% of those steady measurements. Host load and the short measured horizon matter when extrapolating to a long run.

If learning is unstable, first repeat with `--scope score` and otherwise identical settings and starts. That isolates whether reward can improve ranking with fixed paths. If the KL or clip fraction jumps even there, reduce the policy learning rate before allowing the decoder to move again.

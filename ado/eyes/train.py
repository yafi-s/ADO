"""Train the detector on recorded drives: python -m ado.eyes.train --data <folder of drives> ... --out <run folder>

Drives whose seed is listed under --val are never trained on; they give the
loss that picks the best weights. The run folder gets train.log, last.pt (to
carry on from after an interruption), best.pt and, at the end, eyes.onnx with
eyes.json beside it saying what grid the file expects.

Needs PyTorch. Written to run on a rented GPU; `--workers 0 --batch 2
--minutes 1` on a CPU is enough to see that it runs.
"""
import argparse
import json
import math
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from . import bev, data, model


class Ticks(Dataset):
    """Every `stride`-th tick of every drive. With `augment`, each is turned, mirrored and shifted anew every time."""

    def __init__(self, drives, stride=1, augment=False, seed=0, use_radar=True):
        self.drives, self.augment, self.seed, self.use_radar = drives, augment, seed, use_radar
        self.index = [(d, t) for d, drive in enumerate(drives) for t in range(0, drive.ticks, stride)]
        self.epoch = 0

    def __len__(self):
        return len(self.index)

    def __getitem__(self, item):
        d, tick = self.index[item]
        random = np.random.default_rng((self.seed, self.epoch, item)) if self.augment else None
        if random is not None:
            tick = min(self.drives[d].ticks - 1, tick + int(random.integers(0, 2)))
        return tuple(torch.from_numpy(a) for a in data.example(self.drives[d], tick, random, self.use_radar))


def _grid(x_range, y_range, _worker=None):
    """Loader processes that are started afresh would build the default grid: give each the one in use."""
    bev.use(x_range, y_range)


def seed_of(folder):
    return int(Path(folder).name.split("-", 1)[0])


def export(detector, target, meta):
    detector.eval()
    grid = torch.zeros(1, bev.CHANNELS, bev.ROWS, bev.COLUMNS)
    torch.onnx.export(model.Exported(detector).cpu(), grid, str(target), input_names=["grid"],
                      output_names=["heat", "answers"], opset_version=17, dynamo=False)
    Path(target).with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf8")


def grid_meta(args):
    return dict(format="ado-eyes-detector-v1", lidar=bev.LIDAR, x_range=bev.X_RANGE, y_range=bev.Y_RANGE, cell=bev.CELL,
                stride=bev.STRIDE, channels=bev.CHANNELS, past=bev.PAST, now_slices=bev.NOW_SLICES,
                past_slices=bev.PAST_SLICES, radar=not args.no_radar, width=args.width, depth=list(args.depth),
                teach_parked=args.teach_parked)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, nargs="+", required=True, help="folders holding drive folders")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--val", type=int, nargs="*", default=list(range(340, 350)), help="seeds held out for scoring")
    parser.add_argument("--seeds", type=int, nargs="+", help="use only the drives with these seeds (training and held out)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--minutes", type=float, help="stop after this long, whatever the epoch")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--depth", type=int, nargs=3, default=(2, 3, 3))
    parser.add_argument("--stride", type=int, default=2, help="train on every n-th tick (with a random offset)")
    parser.add_argument("--val-stride", type=int, default=10)
    parser.add_argument("--no-radar", action="store_true")
    parser.add_argument("--teach-parked", action="store_true",
                        help="teach the map's own parked vehicles the lidar touches as standing road users, as the "
                             "planner's free-roam reader lists them (the city course's ground truth leaves them out)")
    parser.add_argument("--log-every", type=int, default=200, help="steps between progress lines")
    parser.add_argument("--init", type=Path, metavar="CHECKPOINT",
                        help="start from the weights of another run's best.pt (a fresh schedule: use a lower --lr), "
                             "to teach a trained detector more drives")
    parser.add_argument("--limit-drives", type=int, help="use only the first n training drives (for a quick trial)")
    parser.add_argument("--x-range", type=float, nargs=2, metavar=("BEHIND", "AHEAD"),
                        help="metres of road the grid covers along the car, e.g. -100 100 (default -48 80)")
    parser.add_argument("--y-range", type=float, nargs=2, metavar=("RIGHT", "LEFT"),
                        help="metres the grid covers across the car (default -52 52)")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "train.log").open("a", encoding="utf8")
    bev.use(tuple(args.x_range) if args.x_range else None, tuple(args.y_range) if args.y_range else None)

    def note(text):
        line = time.strftime("%H:%M:%S ") + text
        print(line, flush=True)
        log.write(line + chr(10))
        log.flush()

    seen_paths, folders = set(), []
    for p in sorted((p for root in args.data for p in root.iterdir()
                     if (p / "labels.npz").is_file() and (p / "eyes.json").is_file() and p.name.split("-", 1)[0].isdigit()),
                    key=lambda p: p.name):
        key = (p.resolve(), p.name)
        if key[0] not in seen_paths:
            seen_paths.add(key[0])
            folders.append(p)
    if args.seeds:
        folders = [p for p in folders if seed_of(p) in args.seeds]
    train_folders = [p for p in folders if seed_of(p) not in args.val][:args.limit_drives]
    val_folders = [p for p in folders if seed_of(p) in args.val]
    note(f"train drives {[p.name for p in train_folders]} val drives {[p.name for p in val_folders]}")
    note(f"grid {bev.X_RANGE} x {bev.Y_RANGE} m, {bev.ROWS} x {bev.COLUMNS} cells")
    train_set = Ticks([data.Drive(p, lean=True, parked=args.teach_parked) for p in train_folders], args.stride,
                      augment=True, use_radar=not args.no_radar)
    val_set = Ticks([data.Drive(p, lean=True, parked=args.teach_parked) for p in val_folders], args.val_stride,
                    use_radar=not args.no_radar)
    note(f"{len(train_set)} training ticks an epoch, {len(val_set)} held-out ticks")
    if not len(train_set):
        raise SystemExit("No training ticks found for the selected --data / --seeds / --val.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True                   # every batch has the same shape
    loader = dict(batch_size=args.batch, num_workers=args.workers, persistent_workers=args.workers > 0,
                  pin_memory=device.type == "cuda", worker_init_fn=partial(_grid, bev.X_RANGE, bev.Y_RANGE))
    train_loader = DataLoader(train_set, shuffle=True, drop_last=len(train_set) >= args.batch, **loader)
    val_loader = DataLoader(val_set, shuffle=False, **loader) if len(val_set) else None

    detector = model.Detector(width=args.width, depth=tuple(args.depth)).to(device).to(memory_format=torch.channels_last)
    optimiser = torch.optim.AdamW(detector.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * len(train_loader)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, args.lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    first, best = 0, math.inf
    if args.init and not (args.out / "last.pt").is_file():
        detector.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=False)["model"])
        note(f"starting from the weights of {args.init}")
    if (args.out / "last.pt").is_file():
        state = torch.load(args.out / "last.pt", map_location="cpu", weights_only=False)
        detector.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        schedule.load_state_dict(state["schedule"])
        first, best = state["epoch"] + 1, state["best"]
        note(f"carrying on from epoch {first}")
    started = time.time()

    def run(batch, train):
        grid, heat, answers, centres, judged = (t.to(device, non_blocking=True) for t in batch)
        grid = grid.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out_heat, out_answers = detector(grid)
        total, parts = model.loss(out_heat.float(), out_answers.float(), heat, answers, centres, judged)
        if train:
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(total).backward()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(detector.parameters(), 10.0)
            scale_before = scaler.get_scale()
            scaler.step(optimiser)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                schedule.step()
        return float(total.detach()), parts

    out_of_time = False
    for epoch in range(first, args.epochs):
        train_set.epoch = epoch
        detector.train()
        seen, total, heat_sum, box_sum = 0, 0.0, 0.0, 0.0
        for step, batch in enumerate(train_loader):
            value, parts = run(batch, True)
            seen, total, heat_sum, box_sum = seen + 1, total + value, heat_sum + parts["heat"], box_sum + parts["boxes"]
            if step % args.log_every == 0:
                note(f"epoch {epoch} step {step}/{len(train_loader)} loss {total / seen:.4f} "
                     f"(heat {heat_sum / seen:.4f} boxes {box_sum / seen:.4f}) {(time.time() - started) / 60:.1f} min")
            if args.minutes and time.time() - started > 60 * args.minutes:
                out_of_time = True
                break
        held = None
        if val_loader is not None and not out_of_time:
            detector.eval()
            with torch.no_grad():
                values = [run(batch, False)[0] for batch in val_loader]
            held = float(np.mean(values))
        note(f"ADO_EYES_EPOCH {epoch} train {total / max(seen, 1):.4f} held-out {held} "
             f"{(time.time() - started) / 60:.1f} min")
        score = held if held is not None else total / max(seen, 1)
        state = dict(model=detector.state_dict(), optimiser=optimiser.state_dict(), schedule=schedule.state_dict(),
                     epoch=epoch, best=min(best, score),
                     args=vars(args) | dict(data=[str(p) for p in args.data], out=str(args.out),
                                            init=str(args.init) if args.init else None))
        if not out_of_time:
            torch.save(state, args.out / "last.pt")
            if score < best:
                best = score
                torch.save(state, args.out / "best.pt")
        if out_of_time:
            break
    source = args.out / "best.pt" if (args.out / "best.pt").is_file() else None
    if source is not None:
        detector.load_state_dict(torch.load(source, map_location="cpu", weights_only=False)["model"])
    export(detector, args.out / "eyes.onnx", grid_meta(args))
    note(f"ADO_EYES_DONE best {best} exported {args.out / 'eyes.onnx'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

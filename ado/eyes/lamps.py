"""Teach the lamp reader the colour of a traffic-light head from the cut-outs on recorded tapes.

    python -m ado.eyes.lamps pack --drives <folder> ... --out lamps.npz      (needs OpenCV; no PyTorch)
    python -m ado.eyes.lamps train --data lamps.npz --out <run folder>       (needs PyTorch; minutes on a CPU)
    python -m ado.eyes.lamps check --lamps lamps.onnx --data lamps.npz       (a finished reader on other cut-outs)

`pack` reads every cut-out of the given drives, scales it to the reader's
input size and stores it with the state the simulator said the light was in.
`train` fits the small network of ado.eyes.model.LampReader, holding out the
drives whose seed is listed under --val, and writes lamps.onnx with its
accuracy by distance on the held-out drives.

The answer "dark" is for a head that shows no lit lamp. The simulator's lights
are almost never off, so there are few examples of it: the reader mostly
learns red, yellow and green, and the car-side code only believes an answer
the reader is sure of.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import runtime, tape

ANSWER = {"Red": 0, "Yellow": 1, "Green": 2, "Off": 3, "Unknown": 3}       # tape state -> index into runtime.LAMPS


def pack(argv):
    import cv2
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drives", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--every", type=int, default=2, help="use every n-th tick: neighbouring ticks look the same")
    args = parser.parse_args(argv)
    pictures, answer, facts = [], [], []
    for folder in args.drives:
        recorded = tape.Tape(folder)
        seed = int(folder.name.split("-", 1)[0])
        for tick in range(0, len(recorded), args.every):
            for row, png in recorded.lamps(tick):
                crop = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
                pictures.append(cv2.resize(np.ascontiguousarray(crop), runtime.LAMP_SIZE, interpolation=cv2.INTER_AREA))
                answer.append(ANSWER[recorded.header["lamp_states"][row["state"]]])
                facts.append((seed, tick, row["light"], row["distance"], row["facing"], row["bottom"] - row["top"]))
        print(f"{folder.name}: {len(pictures)} cut-outs so far", flush=True)
    if not pictures:
        raise ValueError("No traffic-light cut-outs found in the given drives (were they recorded with --no-cameras?).")
    with args.out.open("wb") as stream:
        np.savez_compressed(stream, picture=np.stack(pictures), answer=np.array(answer, np.int8),
                            facts=np.array(facts, np.float32))
    print("ADO_EYES_LAMPS_PACKED " + json.dumps(dict(cutouts=len(pictures), by_answer=np.bincount(answer, minlength=4).tolist())))
    return 0


def train(argv):
    import torch
    from torch.nn import functional as F

    from . import model
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--val", type=int, nargs="*", default=list(range(340, 350)))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--least-facing", type=float, default=0.3,
                        help="leave out heads turned further from the car than this (1 is square on). Town10's "
                             "heads show nothing from the side: at 0.3 to 0.5 a reader is right half the time")
    parser.add_argument("--reach", type=float, default=100.0,
                        help="maximum head distance in metres included in training and trusted at runtime")
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.data) as data:
        picture, answer, facts = data["picture"], data["answer"].astype(np.int64), data["facts"]
    square = (facts[:, 4] >= args.least_facing) & (facts[:, 3] <= args.reach)
    picture, answer, facts = picture[square], answer[square], facts[square]
    held = np.isin(facts[:, 0].astype(int), args.val)
    x = torch.from_numpy(picture).permute(0, 3, 1, 2).float() / 255.0
    y = torch.from_numpy(answer)
    counts = np.bincount(answer[~held], minlength=len(runtime.LAMPS)).astype(np.float64)
    weight = torch.tensor(np.where(counts > 0, counts.sum() / np.maximum(counts, 1.0), 0.0) ** 0.5, dtype=torch.float32)
    reader = model.LampReader(len(runtime.LAMPS))
    optimiser = torch.optim.AdamW(reader.parameters(), lr=3e-3, weight_decay=0.01)
    train_index = np.flatnonzero(~held)
    steps = args.epochs * max(1, (len(train_index) + 255) // 256)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 3e-3, total_steps=steps)
    random = np.random.default_rng(0)
    started = time.time()
    best_val, best_state = float("inf"), None
    h, w = runtime.LAMP_SIZE[1], runtime.LAMP_SIZE[0]
    for epoch in range(args.epochs):
        reader.train()
        random.shuffle(train_index)
        total = 0.0
        for start in range(0, len(train_index), 256):
            pick = torch.from_numpy(train_index[start:start + 256])
            batch = x[pick]
            # The cut-out is never placed twice the same: shift without wrap-around so top/bottom lamps never swap.
            dy, dx = int(random.integers(-2, 3)), int(random.integers(-2, 3))
            padded = F.pad(batch, (2, 2, 2, 2), mode="replicate")
            batch = padded[:, :, 2 - dy:2 - dy + h, 2 - dx:2 - dx + w] * float(random.uniform(0.8, 1.2))
            loss = F.cross_entropy(reader(batch.clamp(0, 1)), y[pick], weight=weight)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            total += float(loss) * len(pick)
        val_note = ""
        if held.any():
            reader.eval()
            with torch.no_grad():
                val_logits = torch.cat([reader(x[held][i:i + 2048]) for i in range(0, int(held.sum()), 2048)])
                val_loss = float(F.cross_entropy(val_logits, y[held], weight=weight))
                val_acc = float((val_logits.argmax(1) == y[held]).float().mean())
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().clone() for k, v in reader.state_dict().items()}
            val_note = f" val_loss {val_loss:.4f} val_acc {val_acc:.4f}"
        print(f"epoch {epoch} loss {total / len(train_index):.4f}{val_note} {(time.time() - started) / 60:.1f} min", flush=True)
    if best_state is not None:
        reader.load_state_dict(best_state)
    reader.eval()
    report = dict(train_cutouts=int((~held).sum()), held_out_cutouts=int(held.sum()), by_answer=counts.tolist())
    if held.any():
        with torch.no_grad():
            odds = torch.softmax(torch.cat([reader(x[i:i + 2048]) for i in np.arange(0, len(x), 2048)]), 1).numpy()
        guess, sure = odds.argmax(1), odds.max(1)
        report["held_out_accuracy"] = round(float((guess[held] == answer[held]).mean()), 4)
        for low, high in ((0, 20), (20, 40), (40, 60), (60, 81)):
            pick = held & (facts[:, 3] >= low) & (facts[:, 3] < high)
            if pick.any():
                confident = pick & (sure >= 0.9)
                report[f"{low}-{high} m"] = dict(
                    cutouts=int(pick.sum()), accuracy=round(float((guess[pick] == answer[pick]).mean()), 4),
                    share_sure=round(float(confident.sum() / pick.sum()), 4),
                    accuracy_when_sure=round(float((guess[confident] == answer[confident]).mean()), 4) if confident.any() else None)
    torch.onnx.export(reader, torch.zeros(1, 3, runtime.LAMP_SIZE[1], runtime.LAMP_SIZE[0]), str(args.out / "lamps.onnx"),
                      input_names=["picture"], output_names=["logits"], dynamic_axes={"picture": {0: "n"}, "logits": {0: "n"}},
                      opset_version=17, dynamo=False)
    # The reader is only to be trusted on cut-outs like those it learnt from: no further away and no smaller.
    report.update(reach_m=round(float(facts[~held, 3].max()), 1), least_height_px=int(facts[~held, 5].min()),
                  least_facing=args.least_facing)
    (args.out / "lamps.json").write_text(json.dumps(dict(report, answers=list(runtime.LAMPS)), indent=1), encoding="utf8")
    print("ADO_EYES_LAMPS " + json.dumps(report), flush=True)
    return 0


def check(argv):
    """Score a finished lamp reader on packed cut-outs it was not taught: by the light's true state and by distance."""
    parser = argparse.ArgumentParser(description=check.__doc__)
    parser.add_argument("--lamps", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="*", help="only cut-outs of these drives")
    parser.add_argument("--sure", type=float, default=0.6, help="the share the car-side light memory asks for")
    args = parser.parse_args(argv)
    reader = runtime.LampReader(args.lamps)
    with np.load(args.data) as data:
        picture, answer, facts = data["picture"], data["answer"].astype(np.int64), data["facts"]
    pick = np.ones(len(answer), bool) if not args.seeds else np.isin(facts[:, 0].astype(int), args.seeds)
    trusted = pick & (facts[:, 3] <= reader.reach) & (facts[:, 5] >= reader.least_height) & (
        facts[:, 4] >= reader.least_facing)
    report = dict(lamps=str(args.lamps), cutouts=int(pick.sum()), trusted=int(trusted.sum()),
                  reach_m=reader.reach, least_height_px=reader.least_height, least_facing=reader.least_facing)
    index = np.flatnonzero(trusted)
    odds = np.concatenate([reader.read(list(picture[index[i:i + 1024]])) for i in range(0, len(index), 1024)])         if len(index) else np.zeros((0, len(runtime.LAMPS)))
    guess, sure, truth, far = odds.argmax(1), odds.max(1), answer[index], facts[index, 3]

    def row(mask):
        confident = mask & (sure >= args.sure)
        said = {runtime.LAMPS[k]: int((guess[confident] == k).sum()) for k in range(len(runtime.LAMPS))}
        return dict(cutouts=int(mask.sum()), accuracy=round(float((guess[mask] == truth[mask]).mean()), 4),
                    share_sure=round(float(confident.sum() / mask.sum()), 4),
                    accuracy_when_sure=round(float((guess[confident] == truth[confident]).mean()), 4) if confident.any() else None,
                    said_when_sure=said)
    for k, name in enumerate(runtime.LAMPS):
        if (truth == k).any():
            report[f"truly {name}"] = row(truth == k)
    for low, high in ((0, 20), (20, 40), (40, 60), (60, 101)):
        mask = (far >= low) & (far < high)
        if mask.any():
            report[f"{low}-{high} m"] = row(mask)
    if len(index):
        report["all"] = row(np.ones(len(index), bool))
    print("ADO_EYES_LAMPS_CHECK " + json.dumps(report), flush=True)
    return 0


def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["pack"]:
        return pack(argv[1:])
    if argv[:1] == ["train"]:
        return train(argv[1:])
    if argv[:1] == ["check"]:
        return check(argv[1:])
    raise SystemExit("usage: python -m ado.eyes.lamps pack|train|check ...")


if __name__ == "__main__":
    raise SystemExit(main())

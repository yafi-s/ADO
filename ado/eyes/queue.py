"""Record one drive after another, unattended: python -m ado.eyes.queue --out <folder> --seeds 300 301 ...

Each seed gets a traffic schedule and a crossing delay by rotation, so the set
varies without any choice being made per drive. One simulator runs at a time.
Before every drive the free space on the output drive is checked, and a file
named STOP in the output folder ends the queue after the drive in progress.
A finished drive is labelled (ado.eyes.label) before the next one starts.
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCHEDULES = ("continuous", "later-gap", "clear-feeder", "clear-feeder-later-gap")
DELAYS = (0.5, 0.0, 1.0, 1.5, 2.0)
SEALED = (*range(260, 280), *range(101, 111))           # the final test's seeds: never driven here


def plan(seed):
    """The folder name, schedule and crossing delay a seed is recorded with."""
    schedule, delay = SCHEDULES[seed % len(SCHEDULES)], DELAYS[seed % len(DELAYS)]
    return f"{seed}-{schedule}-d{delay}", schedule, delay


def _stop_simulator(port):
    """End the simulator this queue left on its own port after a drive was abandoned. No other simulator is touched."""
    if sys.platform != "win32":
        return
    wanted = f"-carla-rpc-port={port}"
    script = ("Get-CimInstance Win32_Process -Filter \"Name like 'CarlaUnreal%'\" | Where-Object "
              f"{{ $_.CommandLine -like '*{wanted} *' }} | ForEach-Object {{ Stop-Process -Id $_.ProcessId -Force }}")
    subprocess.run(["powershell", "-NoProfile", "-Command", script], stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=60)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--port", type=int, default=2468)
    parser.add_argument("--quality", default="Low")
    parser.add_argument("--least-free-gb", type=float, default=22.0, help="stop when the drive has less room than this")
    parser.add_argument("--limit-minutes", type=float, default=75.0, help="give up on a drive that takes longer")
    args = parser.parse_args(argv)
    if set(args.seeds) & set(SEALED):
        parser.error("these seeds are kept for the final test: " + str(sorted(set(args.seeds) & set(SEALED))))
    args.out.mkdir(parents=True, exist_ok=True)
    log = args.out / "queue.log"

    def note(text):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + text
        print(line, flush=True)
        with log.open("a", encoding="utf8") as stream:
            stream.write(line + chr(10))

    for seed in args.seeds:
        name, schedule, delay = plan(seed)
        folder = args.out / name
        if (args.out / "STOP").exists():
            note("STOP file found: ending the queue")
            break
        free = shutil.disk_usage(args.out).free / 2 ** 30
        if free < args.least_free_gb:
            note(f"only {free:.1f} GB free: ending the queue")
            break
        if (folder / "summary.json").is_file():
            note(f"{name}: already recorded")
        else:
            if folder.exists():                         # a drive that was cut short: keep it aside, never delete
                folder.rename(args.out / f"{name}.cut-{int(time.time())}")
            started = time.time()
            command = [sys.executable, "-m", "ado.eyes.record", "--out", str(folder), "--seed", str(seed),
                       "--schedule", schedule, "--crossing-delay", str(delay), "--port", str(args.port),
                       "--quality", args.quality]
            with (args.out / f"{name}.log").open("wb") as stream:
                try:
                    code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                          timeout=60 * args.limit_minutes).returncode
                except subprocess.TimeoutExpired:
                    code = "timed out"
                    _stop_simulator(args.port)
            size = sum(p.stat().st_size for p in folder.glob("*")) / 2 ** 20 if folder.exists() else 0.0
            note(f"{name}: exit {code} after {(time.time() - started) / 60:.1f} min, {size:.0f} MB, "
                 f"{shutil.disk_usage(args.out).free / 2 ** 30:.1f} GB free")
            if code != 0:
                continue
        if (folder / "eyes.json").is_file() and not (folder / "labels.npz").is_file():
            code = subprocess.run([sys.executable, "-m", "ado.eyes.label", str(folder)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
            note(f"{name}: labelled, exit {code}")
    note("queue finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

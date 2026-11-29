"""Train the detector on the rented Colab GPU that the planner's runner (ado.brain.colab) keeps.

    python -m ado.eyes.colab agent                         once: start the eyes' helper process on the VM
    python -m ado.eyes.colab push                          source -> /content/eyes-src
    python -m ado.eyes.colab send <drive folder> ...       recorded drives -> /content/eyes-data
    python -m ado.eyes.colab train --name e1 --extra "--epochs 20"
    python -m ado.eyes.colab watch --name e1
    python -m ado.eyes.colab guard --name e1               stay with the run: copy its checkpoints home until it ends
    python -m ado.eyes.colab pull --name e1                -> <private>/runs/e1

The VM is shared with the planner's training, whose keep-alive cell occupies
the session's one kernel for hours, so `colab exec` cannot be relied on. File
transfer still works while the kernel is busy. So the eyes keep a small helper
process on the VM (`agent`, the only step that needs the kernel, for a few
seconds) which does what job files dropped into /content/eyes-inbox ask:
unpack an uploaded archive, start a training run as its own process, or run a
short report command. Every other command here only uploads and downloads.

Everything of the eyes lives under /content/eyes-*; nothing else on the VM is
written or removed. Recorded drives are private research data and stay
outside the repository.
"""
import argparse
import os
import json
import shlex
import subprocess
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

from ado.brain import colab as planner_colab

REPO = Path(__file__).resolve().parents[2]
PRIVATE = Path(r"A:\ADO-Private-Research\eyes")
SRC, DATA, RUNS, INBOX = "/content/eyes-src", "/content/eyes-data", "/content/eyes-runs", "/content/eyes-inbox"
AGENT_FILE = "/content/eyes-agent.py"
KEPT = ("eyes.json", "truth.jsonl.gz", "scenes.jsonl.gz", "labels.npz")       # plus sweeps-*.npz

AGENT = r'''
import json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

INBOX = Path('/content/eyes-inbox')
INBOX.mkdir(exist_ok=True)
started = []


def inside(path):
    path = Path(path).resolve()
    if not str(path).startswith('/content/eyes-'):
        raise ValueError('outside the eyes folders: %s' % path)
    return path


def handle(job):
    kind = job['kind']
    if kind == 'unpack':
        archive, target = inside(job['archive']), inside(job['target'])
        if job.get('wipe'):
            shutil.rmtree(target, ignore_errors=True)
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as packed:
            packed.extractall(target)
        archive.unlink()
        return dict(files=sum(1 for _ in target.rglob('*')))
    if kind == 'start':
        folder = inside(job['dir'])
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / 'job.log', 'ab') as log:
            process = subprocess.Popen([sys.executable, '-u'] + job['argv'], cwd=job['cwd'],
                                       env=dict(os.environ, PYTHONUNBUFFERED='1'), stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        started.append(process)
        (folder / 'pid').write_text(str(process.pid))
        return dict(pid=process.pid)
    if kind == 'report':
        done = subprocess.run(job['command'], shell=True, capture_output=True, text=True, timeout=job.get('timeout', 300))
        return dict(code=done.returncode, out=done.stdout[-20000:], err=done.stderr[-4000:])
    raise ValueError('unknown job kind %r' % kind)


while True:
    for path in sorted(INBOX.glob('*.job')):
        try:
            job = json.loads(path.read_text())
        except ValueError:
            continue                      # still arriving
        try:
            result = dict(ok=True, **handle(job))
        except Exception as error:
            result = dict(ok=False, error=repr(error)[:2000])
        path.with_suffix('.part').write_text(json.dumps(result))
        path.with_suffix('.part').rename(path.with_suffix('.done'))
        path.unlink()
    for process in started:
        process.poll()
    time.sleep(2)
'''

LAUNCH = r'''
import os, subprocess, sys
from pathlib import Path
_pid = Path('/content/eyes-agent.pid')
_alive = False
if _pid.is_file():
    try:
        _alive = Path('/proc/%d/stat' % int(_pid.read_text())).read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except (OSError, ValueError, IndexError):
        pass
if not _alive:
    with open('/content/eyes-agent.log', 'ab') as _log:
        _proc = subprocess.Popen([sys.executable, '-u', '/content/eyes-agent.py'], cwd='/content',
                                 env=dict(os.environ, PYTHONUNBUFFERED='1'), stdin=subprocess.DEVNULL,
                                 stdout=_log, stderr=subprocess.STDOUT, start_new_session=True)
    _pid.write_text(str(_proc.pid))
print('ADO_EYES_AGENT ' + _pid.read_text(), flush=True)
'''


def session():
    if os.environ.get("ADO_EYES_COLAB_SESSION"):          # a session of the eyes' own, when the planner's is busy
        return os.environ["ADO_EYES_COLAB_SESSION"]
    state = planner_colab.load_state(planner_colab.DEFAULT_PRIVATE)
    if state is None:
        raise SystemExit("No Colab session is recorded by ado.brain.colab.")
    return state["name"]


def transfer(args, timeout):
    """One `colab upload` or `colab download`. Returns True when it worked. Output is not shown: it can hold a token."""
    try:
        done = subprocess.run(["colab", *args], capture_output=True, text=True, encoding="utf8", errors="replace",
                              stdin=subprocess.DEVNULL, timeout=timeout, env=planner_colab._child_env())
    except subprocess.TimeoutExpired:
        return False
    return done.returncode == 0


def upload(local, remote, timeout=3600, tries=3):
    for attempt in range(tries):
        if transfer(["upload", "-s", session(), str(local), remote], timeout):
            return
        time.sleep(5)
    raise SystemExit(f"Could not upload {Path(local).name} to {remote}.")


def ask(kind, wait=600, **fields):
    """Drop a job into the helper's inbox and wait for its answer."""
    name = f"{int(time.time())}-{uuid.uuid4().hex[:8]}"
    with tempfile.TemporaryDirectory() as folder:
        job = Path(folder) / "job.json"
        job.write_text(json.dumps(dict(fields, kind=kind)), encoding="utf8")
        upload(job, f"{INBOX}/{name}.job", timeout=120)
        answer = Path(folder) / "answer.json"
        deadline = time.time() + wait
        while time.time() < deadline:
            time.sleep(3)
            if transfer(["download", "-s", session(), f"{INBOX}/{name}.done", str(answer)], 120) and answer.is_file():
                try:
                    return json.loads(answer.read_text(encoding="utf8"))
                except ValueError:
                    continue
    raise SystemExit(f"The helper on the VM did not answer the {kind} job within {wait} s. Is `agent` running?")


def source_bundle(target):
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as packed:
        packed.write(REPO / "ado" / "__init__.py", "ado/__init__.py")
        for part in ("brain", "eyes"):
            for path in sorted((REPO / "ado" / part).glob("*.py")):
                packed.write(path, f"ado/{part}/{path.name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    agent = sub.add_parser("agent")
    agent.add_argument("--timeout", type=int, default=90, help="seconds to wait for the kernel")
    agent.add_argument("--script-only", type=Path, help="only write the launch script here, for another session to run")
    sub.add_parser("push")
    send = sub.add_parser("send")
    send.add_argument("folders", type=Path, nargs="+")
    train = sub.add_parser("train")
    train.add_argument("--name", required=True)
    train.add_argument("--extra", default="")
    watch = sub.add_parser("watch")
    watch.add_argument("--name", required=True)
    watch.add_argument("--lines", type=int, default=12)
    report = sub.add_parser("report")
    report.add_argument("shell_command")
    guard = sub.add_parser("guard")
    guard.add_argument("--name", required=True)
    guard.add_argument("--every", type=int, default=420, help="seconds between copies")
    guard.add_argument("--resume", action="store_true", help="first send the checkpoint kept at home back to the VM")
    pull = sub.add_parser("pull")
    pull.add_argument("--name", required=True)
    args = parser.parse_args(argv)
    name = session()
    if args.command == "agent":
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / "eyes-agent.py"
            script.write_text(AGENT, encoding="ascii", newline="\n")
            upload(script, AGENT_FILE, timeout=120)
        if args.script_only:
            args.script_only.write_text(LAUNCH, encoding="ascii", newline="\n")
            print(f"ADO_EYES_AGENT_UPLOADED launch script written to {args.script_only}", flush=True)
            return 0
        cli = planner_colab.Colab()
        cli.silence = args.timeout
        try:
            code, lines = cli.exec_script(name, LAUNCH, "eyes_agent_launch.py", args.timeout)
        except planner_colab.ColabError as error:
            print(f"ADO_EYES_COLAB_BUSY {error}", flush=True)
            return 1
        return 0 if code == 0 and any(line.startswith("ADO_EYES_AGENT") for line in lines) else 1
    if args.command == "push":
        with tempfile.TemporaryDirectory() as folder:
            bundle = Path(folder) / "eyes-src.zip"
            source_bundle(bundle)
            upload(bundle, "/content/eyes-up-src.zip", timeout=300)
        print("ADO_EYES_PUSH " + json.dumps(ask("unpack", archive="/content/eyes-up-src.zip", target=SRC, wipe=True)))
        return 0
    if args.command == "send":
        # One file at a time: a whole drive in one upload (about 400 MB) is refused, a 26 MB chunk goes through.
        for folder in args.folders:
            started = time.time()
            target = f"{DATA}/{folder.name}"
            listing = ask("report", command=f"mkdir -p {target} && cd {target} && stat -c '%s %n' * 2>/dev/null")
            there = dict((name, int(size)) for size, name in
                         (line.split(" ", 1) for line in listing.get("out", "").splitlines() if " " in line))
            files = [path for path in sorted(folder.iterdir()) if path.name in KEPT or path.name.startswith("sweeps-")]
            sent = 0
            for path in files:
                if there.get(path.name) == path.stat().st_size:
                    continue
                upload(path, f"{target}/{path.name}", timeout=900)
                sent += path.stat().st_size
            listing = ask("report", command=f"cd {target} && stat -c '%s %n' *")
            there = dict((name, int(size)) for size, name in
                         (line.split(" ", 1) for line in listing.get("out", "").splitlines() if " " in line))
            missing = [path.name for path in files if there.get(path.name) != path.stat().st_size]
            print(f"ADO_EYES_SENT {folder.name} {sent / 2 ** 20:.0f} MB in {time.time() - started:.0f} s, "
                  f"{len(files)} files" + (f", INCOMPLETE {missing}" if missing else ""), flush=True)
            if missing:
                return 1
        return 0
    if args.command == "train":
        planner_colab.validate_run_name(args.name)
        # A fresh VM has no onnx package, which the export at the end of a run needs. It is kept in a folder of
        # the eyes' own (pip install --no-deps --target /content/eyes-pylib onnx) so the shared VM's packages stay as they were.
        boot = ("import runpy, sys; sys.path.append('/content/eyes-pylib'); "
                "runpy.run_module('ado.eyes.train', run_name='__main__', alter_sys=True)")
        job = ["-c", boot, "--data", DATA, "--out", f"{RUNS}/{args.name}", *shlex.split(args.extra)]
        print("ADO_EYES_TRAIN " + json.dumps(ask("start", argv=job, cwd=SRC, dir=f"{RUNS}/{args.name}")), flush=True)
        return 0
    if args.command in ("watch", "report"):
        if args.command == "watch":
            planner_colab.validate_run_name(args.name)
            folder = f"{RUNS}/{args.name}"
            command = (f"tail -n {int(args.lines)} {folder}/job.log | cut -c1-400; "
                       f"if kill -0 $(cat {folder}/pid) 2>/dev/null; then echo ADO_EYES_STATE running; "
                       f"elif [ -f {folder}/eyes.onnx ]; then echo ADO_EYES_STATE finished; else echo ADO_EYES_STATE stopped; fi; "
                       "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader; "
                       "df -h /content | tail -1; free -g | sed -n 2p; nproc; uptime")
        else:
            command = args.shell_command
        answer = ask("report", command=command)
        print(answer.get("out", "") + answer.get("err", "") + ("" if answer.get("ok") else str(answer)), flush=True)
        return 0
    if args.command == "guard":
        # A rented session can vanish without notice, taking a run with it. The files a run can carry on from are
        # copied home as it goes; file transfer needs neither the kernel nor the helper.
        planner_colab.validate_run_name(args.name)
        folder, home = f"{RUNS}/{args.name}", PRIVATE / "runs" / args.name
        home.mkdir(parents=True, exist_ok=True)
        if args.resume and (home / "last.pt").is_file():
            ask("report", command=f"mkdir -p {folder}")
            upload(home / "last.pt", f"{folder}/last.pt", timeout=600)
            print("ADO_EYES_GUARD sent last.pt back", flush=True)
            return 0
        misses = 0
        while True:
            got = []
            for name in ("job.log", "last.pt", "best.pt", "eyes.onnx", "eyes.json"):
                part = home / (name + ".part")
                if transfer(["download", "-s", session(), f"{folder}/{name}", str(part)], 600) and part.is_file():
                    part.replace(home / name)
                    got.append(name)
            log = (home / "job.log").read_text(encoding="utf8", errors="replace") if (home / "job.log").is_file() else ""
            epochs = [line for line in log.splitlines() if "ADO_EYES_EPOCH" in line]
            print(f"ADO_EYES_GUARD {time.strftime('%H:%M:%S')} copied {got}; {epochs[-1][:90] if epochs else 'no epoch yet'}",
                  flush=True)
            if "ADO_EYES_DONE" in log and "eyes.onnx" in got:
                return 0
            misses = 0 if got else misses + 1
            if misses >= 3:
                print("ADO_EYES_GUARD nothing could be copied three times running: the session may be gone", flush=True)
                return 1
            time.sleep(args.every)
    if args.command == "pull":
        planner_colab.validate_run_name(args.name)
        folder, archive = f"{RUNS}/{args.name}", f"/content/eyes-run-{args.name}.zip"
        answer = ask("report", command=f"cd {folder} && rm -f {archive} && zip -q {archive} eyes.onnx eyes.json "
                                       "train.log job.log best.pt; ls -la " + archive)
        print(answer.get("out", "") + answer.get("err", ""), flush=True)
        target = PRIVATE / "runs" / args.name
        target.mkdir(parents=True, exist_ok=True)
        local = target / "run.zip"
        if not transfer(["download", "-s", name, archive, str(local)], 1800):
            raise SystemExit("Could not download the run.")
        with zipfile.ZipFile(local) as packed:
            packed.extractall(target)
        local.unlink()
        print(f"ADO_EYES_PULLED {target} " + json.dumps(sorted(p.name for p in target.iterdir())), flush=True)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

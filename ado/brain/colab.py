"""Lean Colab job runner for fast brain training iterations.

Keeps one named Colab session alive across runs, pushes the local working-tree
source as a zip bundle, and runs extraction/training remotely with streamed
output. Waymo-derived outputs only ever land in the private directory, which
must be outside the git repository.

    python -m ado.brain.colab start --gpu T4
    python -m ado.brain.colab push
    python -m ado.brain.colab extract --train-shards 4 --val-shards 1
    python -m ado.brain.colab train --name r1 --minutes 20
    python -m ado.brain.colab pull --name r1
    python -m ado.brain.colab stop
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
import uuid
import zipfile

from .epoch_artifacts import EPOCH_ARTIFACT, begin_generation, generations


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PRIVATE = Path(r"A:\ADO-Private-Research\brain")
GPUS = ("T4", "L4", "A100", "G4", "H100")

REMOTE_SRC = "/content/ado-src"
REMOTE_ZIP = "/content/ado-src.zip"
REMOTE_DATA = "/content/brain-data"
REMOTE_RUNS = "/content/brain-runs"
GRANT_PATH = "/content/.ado-waymo-job-grant.json"

BUCKET = "waymo_open_dataset_motion_v_1_3_1"
PREFIXES = ("uncompressed/scenario/training/", "uncompressed/scenario/validation/")
PROBE_ALLOWED = "uncompressed/scenario/training/training.tfrecord-00000-of-01000"
PROBE_DENIED = "uncompressed/scenario/testing/testing.tfrecord-00000-of-00150"
GRANT_MAX_SECONDS = 2400
GRANT_MIN_SECONDS = 300
STS_URL = "https://sts.googleapis.com/v1/token"
GCS_OBJECTS = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"

LICENSE_FILES = ("waymo_training/NOTICE.md", "waymo_training/WAYMO_DATASET_AGREEMENT.txt")
RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
HEX64 = re.compile(r"[0-9a-f]{64}")
HEARTBEAT = "ADO_HEARTBEAT"
HEARTBEAT_SECONDS = 60
LONG_IDLE_TIMEOUT = 900  # colab exec fails after this many seconds without output
SHORT_IDLE_TIMEOUT = 180


class ColabError(RuntimeError):
    """A one-line, secret-free failure shown to the user."""


# ---------------------------------------------------------------- local paths

def check_private_dir(path, repo_root=REPO_ROOT):
    """Resolve the private output dir and refuse anything inside the repository."""
    resolved = Path(path).expanduser().resolve()
    root = Path(repo_root).resolve()
    folded = Path(os.path.normcase(str(resolved)))
    if folded == Path(os.path.normcase(str(root))) or folded.is_relative_to(os.path.normcase(str(root))):
        raise ColabError(f"--private {resolved} is inside the git repo {root}; choose a directory outside it.")
    return resolved


def validate_run_name(name):
    if not isinstance(name, str) or not RUN_NAME.fullmatch(name):
        raise ColabError(f"Invalid run name {name!r}: use 1-64 of A-Z a-z 0-9 _ . - starting with a letter or digit.")
    return name


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def bundle_members(repo_root=REPO_ROOT):
    """Repo-relative POSIX paths to ship: ado/__init__.py and every ado/brain/**/*.py."""
    root = Path(repo_root)
    members = []
    init = root / "ado" / "__init__.py"
    if init.is_file():
        members.append("ado/__init__.py")
    brain = root / "ado" / "brain"
    for path in brain.rglob("*.py"):
        rel = path.relative_to(root)
        if "__pycache__" in rel.parts or not path.is_file():
            continue
        members.append(rel.as_posix())
    if not any(m.startswith("ado/brain/") for m in members):
        raise ColabError(f"No Python files found under {brain}.")
    return sorted(set(members))


def build_bundle(destination, repo_root=REPO_ROOT):
    """Write a deterministic zip of the local source; return (sha256, members)."""
    members = bundle_members(repo_root)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as packed:
        for name in members:
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            packed.writestr(info, (Path(repo_root) / name).read_bytes())
    return sha256_file(destination), members


# ------------------------------------------------------------ session state

SLOT = ""     # set by --slot: lets several sessions run side by side, each on its own GPU


def state_path(private):
    return Path(private) / (f"session-{SLOT}.json" if SLOT else "session.json")


def load_state(private):
    path = state_path(private)
    if not path.is_file():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf8"))
        if not all(isinstance(state.get(k), str) and state[k] for k in ("name", "endpoint")):
            raise ValueError
    except (ValueError, OSError):
        raise ColabError(f"Session state file {path} is unreadable; delete it after checking `colab sessions`.") from None
    return state


def save_state(private, state):
    path = state_path(private)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".json.part")
    pending.write_text(json.dumps(state, indent=2) + "\n", encoding="utf8")
    pending.replace(path)


# ------------------------------------------------------------ remote scripts

def _embed(value):
    """An ASCII Python expression that reproduces a JSON-able value without code injection."""
    return f"json.loads({json.dumps(json.dumps(value, ensure_ascii=True))})"


WRAPPER_BODY = """\
import codecs
import os
from pathlib import Path
import select
import subprocess
import sys
import time


def _ado_job(spec):
    code = 127
    try:
        env = dict(os.environ, PYTHONUNBUFFERED='1')
        try:
            proc = subprocess.Popen([sys.executable, '-u'] + spec['argv'], cwd=spec['cwd'], env=env,
                                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT)
        except OSError as exc:
            print('ADO_ERROR could not start job (%s); did you run push?' % type(exc).__name__, flush=True)
            return
        fd = proc.stdout.fileno()
        decode = codecs.getincrementaldecoder('utf-8')('replace').decode
        last = time.monotonic()
        at_line_start = True
        while True:
            ready = select.select([fd], [], [], min(5, spec['heartbeat']))[0]
            if ready:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                text = decode(chunk)
                if text:
                    sys.stdout.write(text)
                    sys.stdout.flush()
                    at_line_start = text.endswith('\\n')
                last = time.monotonic()
            elif time.monotonic() - last >= spec['heartbeat']:
                print(('' if at_line_start else '\\n') + 'ADO_HEARTBEAT', flush=True)
                at_line_start = True
                last = time.monotonic()
        code = proc.wait()
        if not at_line_start:
            print(flush=True)
    finally:
        for name in spec['cleanup']:
            path = Path(name)
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            if not path.exists():
                print('ADO_REMOVED ' + name, flush=True)
        print('ADO_EXIT %d' % code, flush=True)


_ado_job(_ADO_SPEC)
"""


def job_script(argv, cwd=REMOTE_SRC, cleanup=(), heartbeat=HEARTBEAT_SECONDS):
    """Remote wrapper running `python -u <argv>` with streamed output and an ADO_EXIT marker."""
    spec = {"argv": [str(a) for a in argv], "cwd": cwd, "cleanup": list(cleanup), "heartbeat": heartbeat}
    script = "import json\n_ADO_SPEC = " + _embed(spec) + "\n" + WRAPPER_BODY
    script.encode("ascii")
    return script


def push_script(remote_zip=REMOTE_ZIP, target=REMOTE_SRC):
    return f"""\
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

_zip = Path({_embed(remote_zip)})
_dst = Path({_embed(target)})
shutil.rmtree(_dst, ignore_errors=True)
with zipfile.ZipFile(_zip) as _packed:
    for _name in _packed.namelist():
        if _name.startswith('/') or '..' in _name.split('/'):
            raise SystemExit('ADO_PUSH_BAD_MEMBER')
    _packed.extractall(_dst)
_h = hashlib.sha256()
with _zip.open('rb') as _stream:
    for _block in iter(lambda: _stream.read(1 << 20), b''):
        _h.update(_block)
print('ADO_PUSH_OK ' + _h.hexdigest(), flush=True)
"""


def pull_script(run):
    validate_run_name(run)
    source = f"{REMOTE_RUNS}/{run}"
    archive = f"/content/brain-{run}.zip"
    return f"""\
import hashlib
import json
from pathlib import Path
import zipfile

_src = Path({_embed(source)})
_zip = Path({_embed(archive)})
if not _src.is_dir():
    print('ADO_PULL_MISSING', flush=True)
else:
    _generations = sorted(_src.glob('epoch-generation-*'))
    _part = _zip.with_name(_zip.name + '.part')
    with zipfile.ZipFile(_part, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as _packed:
        for _path in sorted(_src.rglob('*')):
            _relative = _path.relative_to(_src)
            if not _relative.parts[0].startswith('.epoch-export-') and _path.is_file() and not _path.is_symlink():
                _packed.write(_path, _relative.as_posix())
    if len(_generations) > 1 or _generations != sorted(_src.glob('epoch-generation-*')):
        _part.unlink(missing_ok=True)
        print('ADO_PULL_ROTATED', flush=True)
        raise SystemExit(1)
    _part.replace(_zip)
    _h = hashlib.sha256()
    with _zip.open('rb') as _stream:
        for _block in iter(lambda: _stream.read(1 << 20), b''):
            _h.update(_block)
    print('ADO_PULL ' + _h.hexdigest(), flush=True)
"""


def detach_script(argv, run, cwd=REMOTE_SRC):
    """Start `python -u <argv>` as its own process group, logging into the run folder, and return at once.

    A dropped connection then cannot take the job with it. `watch_script` reports on it.
    """
    validate_run_name(run)
    spec = {"argv": [str(a) for a in argv], "cwd": cwd, "dir": f"{REMOTE_RUNS}/{run}"}
    script = "import json\n_ADO_SPEC = " + _embed(spec) + """
import os
from pathlib import Path
import subprocess
import sys

_dir = Path(_ADO_SPEC['dir'])
_dir.mkdir(parents=True, exist_ok=True)
(_dir / 'metrics.json').unlink(missing_ok=True)
with open(_dir / 'train.log', 'ab') as _log:
    _proc = subprocess.Popen([sys.executable, '-u'] + _ADO_SPEC['argv'], cwd=_ADO_SPEC['cwd'],
                             env=dict(os.environ, PYTHONUNBUFFERED='1'), stdin=subprocess.DEVNULL,
                             stdout=_log, stderr=subprocess.STDOUT, start_new_session=True)
(_dir / 'pid').write_text(str(_proc.pid))
print('ADO_DETACHED %d' % _proc.pid, flush=True)
"""
    script.encode("ascii")
    return script


def watch_script(run, lines=12):
    """Print the tail of a detached run's log and one of ADO_STATE finished|running|stopped|missing."""
    validate_run_name(run)
    spec = {"dir": f"{REMOTE_RUNS}/{run}", "lines": int(lines)}
    script = "import json\n_ADO_SPEC = " + _embed(spec) + """
from pathlib import Path

_dir = Path(_ADO_SPEC['dir'])
_state = 'missing'
if (_dir / 'metrics.json').is_file():
    _state = 'finished'
elif (_dir / 'pid').is_file():
    _state = 'stopped'
    try:
        # Field 3 of /proc/<pid>/stat is the process state; Z is an exited job nobody has collected.
        _stat = Path('/proc/%d/stat' % int((_dir / 'pid').read_text())).read_text()
        if _stat.rsplit(')', 1)[1].split()[0] != 'Z':
            _state = 'running'
    except (OSError, ValueError, IndexError):
        pass
_log = _dir / 'train.log'
if _log.is_file():
    with _log.open('rb') as _stream:
        _stream.seek(max(0, _log.stat().st_size - 30000))
        _text = _stream.read().decode('utf-8', 'replace')
    for _line in _text.splitlines()[-_ADO_SPEC['lines']:]:
        print(_line[:600])
print('ADO_STATE ' + _state, flush=True)
"""
    script.encode("ascii")
    return script


def keepalive_script(runs):
    """A cell that stays busy while any of the detached runs is alive.

    Colab reclaimed a session whose jobs were detached and whose kernel sat idle.
    """
    spec = {"dirs": [f"{REMOTE_RUNS}/{validate_run_name(run) or run}" for run in runs]}
    script = "import json\n_ADO_SPEC = " + _embed(spec) + """
from pathlib import Path
import time


def _ado_alive(folder):
    try:
        stat = Path('/proc/%d/stat' % int((Path(folder) / 'pid').read_text())).read_text()
        return stat.rsplit(')', 1)[1].split()[0] != 'Z'
    except (OSError, ValueError, IndexError):
        return False


while any(_ado_alive(folder) for folder in _ADO_SPEC['dirs']):
    print('ADO_KEEPALIVE', flush=True)
    time.sleep(60)
print('ADO_KEEPALIVE_DONE', flush=True)
"""
    script.encode("ascii")
    return script


GUARD_PROGRESS = ("train.log", "progress.json", "checkpoint.pt", "checkpoint-metrics.json")
GUARD_FINAL = ("checkpoint.pt", "brain.onnx", "metrics.json")


def extract_argv(train_shards, val_shards, samples_per_scenario=None, part=None):
    argv = ["-m", "ado.brain.womd", "--out", REMOTE_DATA, "--train-shards", str(train_shards),
            "--val-shards", str(val_shards), "--grant", GRANT_PATH]
    if samples_per_scenario is not None:
        argv += ["--samples-per-scenario", str(samples_per_scenario)]
    if part is not None:
        argv += ["--part", f"{part[0]}/{part[1]}"]
    return argv


def train_argv(run, minutes=None, epochs=None, extra=""):
    validate_run_name(run)
    argv = ["-m", "ado.brain.train", "--data", REMOTE_DATA, "--out", f"{REMOTE_RUNS}/{run}"]
    if minutes is not None:
        argv += ["--minutes", repr(minutes) if isinstance(minutes, float) else str(minutes)]
    if epochs is not None:
        argv += ["--epochs", str(epochs)]
    if extra:
        try:
            argv += shlex.split(extra)
        except ValueError:
            raise ColabError("Could not parse --extra (unbalanced quotes?).") from None
    return argv


def _last_epoch(log):
    """The most recent `epoch ...` line of a copied training log, or a short placeholder."""
    try:
        lines = [line for line in log.read_text(encoding="utf8", errors="replace").splitlines() if line.startswith("epoch")]
    except OSError:
        return "no log yet"
    return " ".join(lines[-1].split()) if lines else "starting"


def find_marker(lines, prefix):
    """Value after the last full-line `<prefix> <value>` marker, or None."""
    pattern = re.compile(re.escape(prefix) + r" (\S+)")
    for line in reversed(lines):
        match = pattern.fullmatch(line.strip())
        if match:
            return match[1]
    return None


# ------------------------------------------------------------ the colab CLI

def _child_env():
    return dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", NO_COLOR="1")


class Colab:
    """Thin subprocess wrapper around Google's `colab` CLI (with a dry-run mode)."""

    silence = 300     # seconds without a line before a streamed command is treated as hung

    def __init__(self, exe="colab", dry_run=False, out=None):
        self.exe = exe
        self.dry_run = dry_run
        self.out = out or sys.stdout

    def say(self, text):
        print(text, file=self.out, flush=True)

    def show(self, args):
        self.say("$ " + subprocess.list2cmdline([self.exe, *args]))

    def run(self, args, timeout=120):
        """Run a short command and return its output; raise on failure."""
        if self.dry_run:
            self.show(args)
            return ""
        try:
            result = subprocess.run([self.exe, *args], capture_output=True, text=True, encoding="utf8",
                                    errors="replace", stdin=subprocess.DEVNULL, timeout=timeout,
                                    env=_child_env())
        except subprocess.TimeoutExpired:
            raise ColabError(f"colab {args[0]} timed out after {timeout}s.") from None
        except OSError:
            raise ColabError(f"Could not run the colab CLI ({self.exe}).") from None
        if result.returncode:
            raise ColabError(f"colab {args[0]} failed (exit {result.returncode}).")
        return result.stdout or ""

    def stream(self, args):
        """Run a command, echoing its output as it arrives; return (returncode, lines)."""
        if self.dry_run:
            self.show(args)
            return 0, []
        try:
            proc = subprocess.Popen([self.exe, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, text=True, encoding="utf8",
                                    errors="replace", bufsize=1, env=_child_env())
        except OSError:
            raise ColabError(f"Could not run the colab CLI ({self.exe}).") from None
        # The CLI has printed "Connection was lost" and then sat there for 40 minutes. Read on a
        # thread so silence can be noticed: remote jobs send a heartbeat every minute.
        arrived = queue.Queue()

        def read():
            try:
                for text in proc.stdout:
                    arrived.put(text)
            except (OSError, ValueError):
                pass
            arrived.put(None)
        threading.Thread(target=read, daemon=True).start()
        lines = []
        try:
            while True:
                try:
                    line = arrived.get(timeout=self.silence)
                except queue.Empty:
                    raise ColabError(f"colab {args[0]} went silent for {self.silence} s.") from None
                if line is None:
                    break
                line = line.rstrip("\r\n")
                lines.append(line)
                if line.strip() != HEARTBEAT:
                    self.say(line)
                if "Connection was lost" in line:
                    raise ColabError(f"colab {args[0]} lost its connection.")
            code = proc.wait()
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        finally:
            proc.stdout.close()
        return code, lines

    def exec_script(self, session, source, filename, idle_timeout, label=None):
        """Send a generated script with `colab exec -f`; return (returncode, lines)."""
        source.encode("ascii")
        if self.dry_run:
            self.say(f"--- remote script {filename}" + (f" ({label})" if label else ""))
            self.say(source.rstrip("\n"))
            self.say("--- end")
            return self.stream(["exec", "-s", session, "-f", filename, "--timeout", str(idle_timeout)])
        with tempfile.TemporaryDirectory(prefix="ado-colab-") as directory:
            path = Path(directory) / filename
            path.write_text(source, encoding="ascii", newline="\n")
            return self.stream(["exec", "-s", session, "-f", str(path), "--timeout", str(idle_timeout)])

    def endpoint(self, name):
        """The session's endpoint per `colab status`, or None if it no longer exists."""
        if self.dry_run:
            self.show(["status", "-s", name])
            return None
        missing = f"[colab] Session '{name}' not found."
        try:
            result = subprocess.run([self.exe, "status", "-s", name], capture_output=True, text=True,
                                    encoding="utf8", errors="replace", stdin=subprocess.DEVNULL,
                                    timeout=60, env=_child_env())
        except (subprocess.TimeoutExpired, OSError):
            raise ColabError("colab status failed; run `colab sessions` to check sign-in.") from None
        output = (result.stdout or "") + "\n" + (result.stderr or "")
        match = re.search(rf"^\[{re.escape(name)}\] (\S+) \| Hardware:", output, re.MULTILINE)
        if match and not result.returncode:
            return match[1]
        if missing in (line.strip() for line in output.splitlines()):
            return None
        raise ColabError("Could not confirm the Colab session identity; run `colab sessions`.")


# ------------------------------------------------------------ job grant

def _gcloud_token(gcloud):
    try:
        token = subprocess.run([gcloud, "auth", "print-access-token"], capture_output=True, text=True,
                               stdin=subprocess.DEVNULL, timeout=30, check=True).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        raise ColabError("Could not get a Google Cloud access token; check `gcloud auth login`.") from None
    if not token:
        raise ColabError("gcloud returned an empty access token.")
    return token


def _seconds_left(token):
    """Remaining lifetime of an access token, as Google reports it."""
    request = Request("https://oauth2.googleapis.com/tokeninfo", data=urlencode({"access_token": token}).encode("ascii"))
    with urlopen(request, timeout=20) as response:
        return int(json.load(response)["expires_in"])


def access_boundary_rule(bucket=BUCKET, prefixes=PREFIXES):
    resource = f"projects/_/buckets/{bucket}"
    return {
        "availableResource": "//storage.googleapis.com/" + resource,
        "availablePermissions": ["inRole:roles/storage.objectViewer"],
        "availabilityCondition": {"expression": " || ".join(
            f"resource.name.startsWith('{resource}/objects/{prefix}')" for prefix in prefixes)},
    }


def _probe(url, token):
    try:
        with urlopen(Request(url, headers={"Authorization": "Bearer " + token}), timeout=15) as response:
            return response.status
    except HTTPError as error:
        code = error.code
        error.close()
        return code
    except (URLError, OSError):
        raise ColabError("Could not verify the Waymo grant's object access (network error).") from None


def issue_job_grant(gcloud):
    """Downscope the local gcloud token to read-only on the motion dataset prefixes."""
    source = _gcloud_token(gcloud)
    form = urlencode({
        "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
        "requested_token_type": "urn:ietf:params:oauth:token-type:access_token",
        "subject_token_type": "urn:ietf:params:oauth:token-type:access_token",
        "subject_token": source,
        "options": json.dumps({"accessBoundary": {"accessBoundaryRules": [access_boundary_rule()]}}),
    }).encode("ascii")
    request = Request(STS_URL, data=form, headers={"Content-Type": "application/x-www-form-urlencoded"})
    try:
        issued = time.time()
        with urlopen(request, timeout=20) as response:
            grant = json.load(response)
        token = grant["access_token"]
        # STS omits expires_in for some user credentials. The grant then lasts as long as its source token.
        remaining = grant["expires_in"] if "expires_in" in grant else _seconds_left(source)
        lifetime = min(GRANT_MAX_SECONDS, int(remaining))
        if not isinstance(token, str) or not re.fullmatch(r"[!-~]+", token) or token == source:
            raise ValueError
    except (URLError, OSError, ValueError, TypeError, KeyError):
        raise ColabError("Google STS could not issue the restricted Waymo grant.") from None
    if lifetime < GRANT_MIN_SECONDS:
        raise ColabError("The gcloud token expires too soon; run `gcloud auth login` and retry.")
    for name, expected in ((PROBE_ALLOWED, 200), (PROBE_DENIED, 403)):
        status = _probe(f"{GCS_OBJECTS}/{quote(name, safe='')}?fields=name,size", token)
        if status != expected:
            raise ColabError(f"Waymo grant scope check failed for {name} (HTTP {status}, expected {expected}).")
    status = _probe(GCS_OBJECTS + "?maxResults=1&fields=items(name)", token)
    if status != 403:
        raise ColabError(f"Waymo grant scope check failed for bucket listing (HTTP {status}, expected 403).")
    return {"access_token": token, "expires_at": issued + lifetime, "bucket": BUCKET,
            "allowed_prefixes": list(PREFIXES)}


def write_private_json(path, payload):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf8") as stream:
        json.dump(payload, stream)


# ------------------------------------------------------------ commands

class Runner:
    retry_wait = 15

    def __init__(self, colab, private, repo_root=REPO_ROOT, gcloud=None,
                 idle_timeout=LONG_IDLE_TIMEOUT):
        self.colab = colab
        self.private = private
        self.repo_root = Path(repo_root)
        self.gcloud = gcloud
        self.idle_timeout = idle_timeout

    @property
    def dry(self):
        return self.colab.dry_run

    def say(self, text):
        self.colab.say(text)

    def session(self):
        """The recorded session, confirmed to still be at its recorded endpoint."""
        state = load_state(self.private)
        if state is None:
            if self.dry:
                return {"name": "<session>", "endpoint": "<endpoint>"}
            raise ColabError("No recorded session; run `python -m ado.brain.colab start` first.")
        if not self.dry:
            self.confirm(state)
        return state

    def confirm(self, state):
        current = self.colab.endpoint(state["name"])
        if current is None:
            raise ColabError(f"Session {state['name']} no longer exists; run `stop` then `start`.")
        if current != state["endpoint"]:
            raise ColabError(f"Session {state['name']} changed endpoint since start; refusing to continue.")

    def start(self, gpu, high_mem=False):
        state = load_state(self.private)
        if state is not None and not self.dry and self.colab.endpoint(state["name"]) is not None:
            raise ColabError(f"Session {state['name']} is still running; stop it with "
                             f"`python -m ado.brain.colab stop` (or `colab stop -s {state['name']}`).")
        name = "ado-brain-" + uuid.uuid4().hex[:8]
        if not self.dry and self.colab.endpoint(name) is not None:
            raise ColabError(f"Session name collision for {name}; retry.")
        self.colab.run(["new", "-s", name, "--gpu", gpu, *(["--high-mem"] if high_mem else [])], timeout=300)
        endpoint = self.colab.endpoint(name)
        if self.dry:
            self.say(f"(dry run) would record {state_path(self.private)}")
            return name
        if endpoint is None:
            raise ColabError(f"Colab did not confirm session {name}; check `colab sessions` and "
                             f"stop it with `colab stop -s {name}` if it exists.")
        save_state(self.private, {"name": name, "endpoint": endpoint, "gpu": gpu,
                                  "high_mem": bool(high_mem),
                                  "created": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        self.say(f"Started {gpu} session {name}.")
        return name

    def push(self):
        state = self.session()
        with tempfile.TemporaryDirectory(prefix="ado-bundle-") as directory:
            bundle = Path(directory) / "ado-src.zip"
            digest, members = build_bundle(bundle, self.repo_root)
            self.say(f"Bundle: {len(members)} files, sha256 {digest}")
            self.colab.run(["upload", "-s", state["name"], str(bundle), REMOTE_ZIP], timeout=180)
            code, lines = self.colab.exec_script(state["name"], push_script(), "ado_push.py",
                                                 SHORT_IDLE_TIMEOUT, "unpack source")
        if self.dry:
            return digest
        remote = find_marker(lines, "ADO_PUSH_OK")
        if remote is None:
            raise ColabError(f"Push did not confirm (colab exit {code}).")
        if remote != digest:
            raise ColabError("Pushed bundle failed SHA-256 verification.")
        self.say(f"Pushed source to {REMOTE_SRC}.")
        return digest

    def run_job(self, state, argv, filename, cleanup=()):
        code, lines = self.colab.exec_script(state["name"], job_script(argv, cleanup=cleanup), filename,
                                             self.idle_timeout, " ".join(argv[:2]))
        exit_code = find_marker(lines, "ADO_EXIT")
        removed = {line.strip()[len("ADO_REMOVED "):] for line in lines if line.startswith("ADO_REMOVED ")}
        return code, exit_code, removed

    def extract(self, train_shards, val_shards, samples_per_scenario=None, parts=1):
        """Extract in `parts` batches. Each batch gets its own short-lived grant, used only while it downloads."""
        if parts == 1:
            return self._extract(extract_argv(train_shards, val_shards, samples_per_scenario))
        for index in range(parts):
            self.say(f"Batch {index + 1} of {parts}.")
            argv = extract_argv(train_shards, val_shards, samples_per_scenario, (index, parts))
            # The CLI's connection sometimes drops. Extraction skips finished files, so a batch can be repeated.
            for attempt in range(3):
                try:
                    self._extract(argv)
                    break
                except ColabError as error:
                    if attempt == 2 or self.dry:
                        raise
                    self.say(f"Batch {index + 1} did not complete ({error}) Retrying.")
                    time.sleep(self.retry_wait)

    def _extract(self, argv):
        state = self.session()
        if self.dry:
            self.say("(dry run) would exchange the local gcloud token at Google STS for a read-only grant:")
            self.say(json.dumps(access_boundary_rule(), indent=2))
            self.say(f"(dry run) probes: {PROBE_ALLOWED} -> 200, {PROBE_DENIED} -> 403, listing -> 403")
            self.colab.run(["upload", "-s", state["name"], "<grant.json>", GRANT_PATH])
            self.run_job(state, argv, "ado_extract.py", cleanup=[GRANT_PATH])
            self.colab.run(["rm", "-s", state["name"], GRANT_PATH])
            return
        if not self.gcloud:
            raise ColabError("gcloud not found; install the Google Cloud CLI and run `gcloud auth login`.")
        grant = issue_job_grant(self.gcloud)
        minutes = (grant["expires_at"] - time.time()) / 60
        self.say(f"Issued read-only Waymo grant (valid ~{minutes:.0f} min).")
        uploaded = removed_ok = succeeded = False
        try:
            with tempfile.TemporaryDirectory(prefix="ado-waymo-grant-") as directory:
                path = Path(directory) / ".ado-waymo-job-grant.json"
                write_private_json(path, grant)
                del grant
                uploaded = True  # a failed upload may still leave a partial file behind
                self.colab.run(["upload", "-s", state["name"], str(path), GRANT_PATH], timeout=120)
            self.confirm(state)
            code, exit_code, removed = self.run_job(state, argv, "ado_extract.py", cleanup=[GRANT_PATH])
            removed_ok = GRANT_PATH in removed
            succeeded = exit_code == "0"
            if exit_code is None:
                raise ColabError(f"Extraction did not report an exit status (colab exit {code}).")
            if not succeeded:
                raise ColabError(f"Extraction failed (exit {exit_code}).")
        finally:
            if uploaded and not (succeeded and removed_ok):
                self.remove_grant(state["name"])
        self.say(f"Extraction finished into {REMOTE_DATA}.")

    def remove_grant(self, name):
        try:
            self.colab.run(["rm", "-s", name, GRANT_PATH], timeout=60)
        except ColabError:
            print(f"Warning: could not confirm removal of {GRANT_PATH}; run `colab rm -s {name} {GRANT_PATH}`.",
                  file=sys.stderr, flush=True)

    def train(self, run, minutes=None, epochs=None, extra="", detach=False):
        argv = train_argv(run, minutes, epochs, extra)
        state = self.session()
        if detach:
            code, lines = self.colab.exec_script(state["name"], detach_script(argv, run), "ado_detach.py",
                                                 SHORT_IDLE_TIMEOUT, "start detached training")
            if not self.dry and find_marker(lines, "ADO_DETACHED") is None:
                raise ColabError(f"Could not confirm that run {run} started (colab exit {code}); try `watch`.")
            self.say(f"Run {run} is training on Colab. Follow it with `watch --name {run}`.")
            return
        code, exit_code, _ = self.run_job(state, argv, "ado_train.py")
        if self.dry:
            return
        if exit_code is None:
            # The connection can drop while the job carries on. The trainer removes metrics.json when
            # it starts and writes it last, so finding it means this run finished.
            if not self._has_metrics(state, run):
                raise ColabError(f"Training did not report an exit status (colab exit {code}). The job may "
                                 f"still be running; check `status`, then `pull --name {run}` once it is idle.")
            self.say("The connection dropped, but the run finished on Colab.")
        elif exit_code != "0":
            raise ColabError(f"Training failed (exit {exit_code}).")
        self.say(f"Training run {run} finished in {REMOTE_RUNS}/{run}.")

    def watch(self, run, lines=12):
        """Show the tail of a detached run's log. Returns finished, running, stopped or missing."""
        state = self.session()
        code, output = self.colab.exec_script(state["name"], watch_script(run, lines), "ado_watch.py",
                                              SHORT_IDLE_TIMEOUT, "check run")
        if self.dry:
            return None
        status = find_marker(output, "ADO_STATE")
        if status is None:
            raise ColabError(f"Could not read the state of run {run} (colab exit {code}).")
        return status

    def guard(self, runs, interval=240):
        """Stay with detached runs until they finish: keep the kernel busy and copy their files home.

        Uses only `status`, `ls` and `download`, which have been reliable, plus one fire-and-forget
        keep-alive cell. If the session is lost, the latest checkpoints and scores are already local.
        """
        for run in runs:
            validate_run_name(run)
        if self.dry:
            self.say("(dry run) would poll status, copy run files and keep one cell busy until the runs finish.")
            return
        state = self.session()
        name = state["name"]
        keeper, finished, scratch = None, set(), Path(tempfile.mkdtemp(prefix="ado-keepalive-"))
        copied = {run: set() for run in runs}
        try:
            while True:
                try:
                    status = self.colab.run(["status", "-s", name], timeout=60)
                except ColabError:
                    status = ""
                if f"Session '{name}' not found." in status:
                    raise ColabError(f"Session {name} is gone. Files copied so far are under {self.private / 'runs'}.")
                busy = "Status: BUSY" in status
                notes = []
                for run in runs:
                    listing = self._run_listing(name, run)
                    target = self.private / "runs" / run
                    target.mkdir(parents=True, exist_ok=True)
                    markers = generations(listing)
                    if len(markers) > 1:
                        finished.discard(run)
                        notes.append(f"{run}: preserving earlier epochs")
                        continue
                    marker = next(iter(markers), None)
                    if marker and markers != generations(path.name for path in target.iterdir()):
                        begin_generation(target, marker)
                        copied[run].clear()
                        finished.discard(run)
                    done = self._guard_copy(name, run, target, listing, marker, copied[run])
                    if listing and not done:
                        finished.discard(run)
                    if done and run not in finished:
                        finished.add(run)
                        for licence in LICENSE_FILES:
                            shutil.copy2(self.repo_root / licence, target / Path(licence).name)
                    notes.append(f"{run}: {'finished' if done else _last_epoch(target / 'train.log')}")
                self.say(time.strftime("%H:%M:%S") + f" kernel {'busy' if busy else 'idle'} | " + " | ".join(notes))
                if finished == set(runs):
                    return
                if not busy:
                    if keeper is not None:
                        keeper.kill()
                    path = scratch / "ado_keepalive.py"
                    path.write_text(keepalive_script(runs), encoding="ascii", newline="\n")
                    keeper = subprocess.Popen([self.colab.exe, "exec", "-s", name, "-f", str(path), "--timeout", "0"],
                                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                              stderr=subprocess.DEVNULL, env=_child_env())
                time.sleep(interval)
        finally:
            if keeper is not None:
                keeper.kill()
            shutil.rmtree(scratch, ignore_errors=True)

    def _run_listing(self, name, run):
        try:
            return set(self.colab.run(["ls", "-s", name, f"{REMOTE_RUNS.lstrip('/')}/{run}"], timeout=60).split())
        except ColabError:
            return set()

    def _guard_copy(self, name, run, target, listing, marker, copied):
        """Copy a generation's artifacts and publish its completion report last."""
        if not listing:
            return False
        ended = "metrics.json" in listing
        progress = [filename for filename in GUARD_PROGRESS if filename in listing
                    and (not ended or filename not in GUARD_FINAL)]
        epochs = {filename for filename in listing if EPOCH_ARTIFACT.fullmatch(filename)}
        with tempfile.TemporaryDirectory(prefix=".guard-download-", dir=target) as directory:
            staging = Path(directory)
            remote = f"{REMOTE_RUNS}/{run}"
            fetched = []
            for filename in progress + sorted(epochs - copied):
                if self._fetch(name, f"{remote}/{filename}", staging / filename):
                    fetched.append(filename)
            if ended and epochs <= copied.union(fetched):
                for filename in GUARD_FINAL:
                    if filename in copied:
                        continue
                    if filename not in listing or not self._fetch(name, f"{remote}/{filename}", staging / filename):
                        break
                    fetched.append(filename)
            # The same aliases may appear after a restart while the files are downloading.
            if fetched and marker and generations(self._run_listing(name, run)) != {marker}:
                return False
            for filename in fetched:
                (staging / filename).replace(target / filename)
                if filename in epochs or (ended and filename in GUARD_FINAL):
                    copied.add(filename)
        # Rolling logs remain best effort. Completion requires all epoch and final artifacts.
        return ended and epochs.union(GUARD_FINAL) <= copied

    def _fetch(self, name, remote, local):
        pending = local.with_name(local.name + ".part")
        try:
            self.colab.run(["download", "-s", name, remote, str(pending)], timeout=600)
            pending.replace(local)
        except (ColabError, OSError):
            pending.unlink(missing_ok=True)       # try again at the next round
            return False
        return True

    def _has_metrics(self, state, run):
        return "metrics.json" in self._run_listing(state["name"], run)

    def pull(self, run):
        validate_run_name(run)
        state = self.session()
        target = self.private / "runs" / run
        archive = target / f"brain-{run}.zip"
        code, lines = self.colab.exec_script(state["name"], pull_script(run), "ado_pull.py",
                                             SHORT_IDLE_TIMEOUT, "package run")
        if self.dry:
            self.colab.run(["download", "-s", state["name"], f"/content/brain-{run}.zip", str(archive)])
            return archive
        if "ADO_PULL_MISSING" in (line.strip() for line in lines):
            raise ColabError(f"No remote run directory {REMOTE_RUNS}/{run}.")
        if "ADO_PULL_ROTATED" in (line.strip() for line in lines):
            raise ColabError("The run rotated its epoch files while packaging. Retry the pull.")
        remote = find_marker(lines, "ADO_PULL")
        if remote is None or not HEX64.fullmatch(remote):
            raise ColabError(f"Pull did not confirm an archive (colab exit {code}).")
        self.confirm(state)
        target.mkdir(parents=True, exist_ok=True)
        pending = archive.with_name(archive.name + ".part")
        try:
            self.colab.run(["download", "-s", state["name"], f"/content/brain-{run}.zip", str(pending)],
                           timeout=600)
            if sha256_file(pending) != remote:
                raise ColabError("Downloaded run archive failed SHA-256 verification.")
            with zipfile.ZipFile(pending) as packed:
                markers = generations(packed.namelist())
            if len(markers) > 1:
                raise ColabError("The run rotated its epoch files while packaging. Retry the pull.")
            pending.replace(archive)
        finally:
            pending.unlink(missing_ok=True)
        if markers and markers != generations(path.name for path in target.iterdir()):
            begin_generation(target, next(iter(markers)))
        safe_extract(archive, target)
        for name in LICENSE_FILES:
            shutil.copy2(self.repo_root / name, target / Path(name).name)
        self.say(f"Pulled run {run} to {target}.")
        return archive

    def status(self):
        state = load_state(self.private)
        if state is None:
            self.say(f"No recorded session in {state_path(self.private)}.")
            return
        self.say("Recorded: " + json.dumps(state))
        if self.dry:
            self.colab.show(["status", "-s", state["name"]])
            return
        current = self.colab.endpoint(state["name"])
        if current is None:
            self.say("colab status: session not found (expired or stopped).")
        elif current == state["endpoint"]:
            self.say("colab status: running at the recorded endpoint.")
        else:
            self.say("colab status: ENDPOINT CHANGED since start.")

    def stop(self):
        state = load_state(self.private)
        if state is None:
            raise ColabError("No recorded session to stop.")
        if self.dry:
            self.colab.show(["status", "-s", state["name"]])
            self.colab.run(["stop", "-s", state["name"]])
            return
        current = self.colab.endpoint(state["name"])
        if current is not None:
            if current != state["endpoint"]:
                raise ColabError(f"Session {state['name']} changed endpoint since start; not stopping it. "
                                 f"Check `colab sessions`.")
            self.colab.run(["stop", "-s", state["name"]], timeout=120)
            self.say(f"Stopped session {state['name']}.")
        else:
            self.say(f"Session {state['name']} was already gone.")
        state_path(self.private).unlink(missing_ok=True)


def safe_extract(archive, target):
    target = Path(target).resolve()
    with zipfile.ZipFile(archive) as packed:
        for info in packed.infolist():
            dest = (target / info.filename).resolve()
            if info.filename.startswith(("/", "\\")) or not dest.is_relative_to(target):
                raise ColabError(f"Run archive contains an unsafe path {info.filename!r}.")
        packed.extractall(target)


# ------------------------------------------------------------ CLI

def _positive_int(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _positive_float(text):
    value = float(text)
    if not value > 0 or value == float("inf"):
        raise argparse.ArgumentTypeError("must be a positive number")
    return value


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m ado.brain.colab", description=__doc__.splitlines()[0])
    parser.add_argument("--private", type=Path, default=DEFAULT_PRIVATE,
                        help=f"Private output directory outside the repo (default {DEFAULT_PRIVATE})")
    parser.add_argument("--dry-run", action="store_true", help="Print the commands and scripts; run nothing")
    parser.add_argument("--slot", default="", help="Name a second or third session so runs get a GPU each")
    parser.add_argument("--idle-timeout", type=int, default=LONG_IDLE_TIMEOUT,
                        help="colab exec seconds without output before failing (0 = no limit)")
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("start", help="Create and record one Colab session")
    start.add_argument("--gpu", choices=GPUS, default="T4")
    start.add_argument("--high-mem", action="store_true")
    sub.add_parser("push", help="Upload the local ado/brain source bundle")
    extract = sub.add_parser("extract", help="Extract Waymo motion data on the VM")
    extract.add_argument("--train-shards", type=_positive_int, required=True)
    extract.add_argument("--val-shards", type=_positive_int, required=True)
    extract.add_argument("--samples-per-scenario", type=_positive_int)
    extract.add_argument("--parts", type=_positive_int, default=1,
                         help="Split the files into this many batches, each with a fresh read grant")
    train = sub.add_parser("train", help="Train on the VM")
    train.add_argument("--name", required=True)
    train.add_argument("--minutes", type=_positive_float)
    train.add_argument("--epochs", type=_positive_int)
    train.add_argument("--extra", default="", help="Extra train flags, split with shlex")
    train.add_argument("--detach", action="store_true", help="Start the run and return; follow it with watch")
    guard = sub.add_parser("guard", help="Stay with detached runs: keep the session busy and copy files home")
    guard.add_argument("--names", nargs="+", required=True)
    guard.add_argument("--interval", type=_positive_int, default=240)
    watch = sub.add_parser("watch", help="Show the log tail and state of a detached run")
    watch.add_argument("--name", required=True)
    watch.add_argument("--lines", type=_positive_int, default=12)
    pull = sub.add_parser("pull", help="Download a training run into the private dir")
    pull.add_argument("--name", required=True)
    sub.add_parser("status", help="Show the recorded session and colab status")
    sub.add_parser("stop", help="Stop the recorded session")
    return parser


def main(argv=None, repo_root=REPO_ROOT):
    args = build_parser().parse_args(argv)
    global SLOT
    try:
        if args.slot and not RUN_NAME.fullmatch(args.slot):
            raise ColabError("--slot must be a short name of letters, digits, _ . or -")
        SLOT = args.slot
        private = check_private_dir(args.private, repo_root)
        if args.command in ("train", "pull"):
            validate_run_name(args.name)
        exe = shutil.which("colab")
        if not exe:
            if not args.dry_run:
                raise ColabError("colab CLI not found on PATH; install google-colab-cli.")
            exe = "colab"
        gcloud = None if args.dry_run else (shutil.which("gcloud.cmd") or shutil.which("gcloud"))
        runner = Runner(Colab(exe, dry_run=args.dry_run), private, repo_root, gcloud, args.idle_timeout)
        if args.command == "start":
            runner.start(args.gpu, args.high_mem)
        elif args.command == "push":
            runner.push()
        elif args.command == "extract":
            runner.extract(args.train_shards, args.val_shards, args.samples_per_scenario, args.parts)
        elif args.command == "train":
            minutes = args.minutes
            if minutes is not None and minutes.is_integer():
                minutes = int(minutes)
            runner.train(args.name, minutes, args.epochs, args.extra, args.detach)
        elif args.command == "guard":
            runner.guard(args.names, args.interval)
        elif args.command == "watch":
            print("state: " + str(runner.watch(args.name, args.lines)))
        elif args.command == "pull":
            runner.pull(args.name)
        elif args.command == "status":
            runner.status()
        elif args.command == "stop":
            runner.stop()
    except (ColabError, OSError, zipfile.BadZipFile) as exc:
        message = str(exc) if isinstance(exc, ColabError) else f"{type(exc).__name__}: {exc}"
        print(f"error: {message}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted; the remote job may still be running (check `colab status`).", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import ast
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
import zipfile

from ado.brain import colab as cb


SOURCE_TOKEN = "ya29.SOURCE-token-never-print"
GRANT_TOKEN = "ya29.DOWNSCOPED-token-never-print"
ENDPOINT = "gpu-t4-s-abc123"


def make_repo(root):
    files = {
        "ado/__init__.py": "'''ADO.'''\n",
        "ado/__main__.py": "print('not shipped')\n",
        "ado/brain/__init__.py": "",
        "ado/brain/womd.py": "print('womd')\n",
        "ado/brain/nets/model.py": "X = 1\n",
        "ado/brain/__pycache__/womd.py": "stale\n",
        "ado/brain/notes.txt": "not python\n",
        "ado/other.py": "not shipped\n",
        "waymo_training/NOTICE.md": "notice\n",
        "waymo_training/WAYMO_DATASET_AGREEMENT.txt": "agreement\n",
    }
    for name, text in files.items():
        path = Path(root) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf8", newline="\n")


class FakeProc:
    def __init__(self, text, code=0):
        self.stdout = io.StringIO(text)
        self.code = code

    def wait(self):
        return self.code

    def kill(self):
        pass


class FakeCLI:
    """Stands in for the colab and gcloud executables."""

    def __init__(self, endpoint=ENDPOINT):
        self.endpoint = endpoint
        self.calls = []
        self.uploads = {}
        self.scripts = []
        self.exec_output = {}
        self.fail = set()
        self.remote_files = {}
        self.listings = {}

    def _record(self, cmd):
        cmd = [str(c) for c in cmd]
        self.calls.append(cmd[1:])
        return cmd[1:]

    def run(self, cmd, **kwargs):
        args = self._record(cmd)
        if args[:2] == ["auth", "print-access-token"]:
            return subprocess.CompletedProcess(cmd, 0, SOURCE_TOKEN + "\n", "")
        sub = args[0]
        if sub in self.fail:
            return subprocess.CompletedProcess(cmd, 1, "", "boom")
        out = ""
        if sub == "status":
            name = args[2]
            out = (f"[{name}] {self.endpoint} | Hardware: T4\n" if self.endpoint
                   else f"[colab] Session '{name}' not found.\n")
        elif sub == "upload":
            self.uploads[args[4]] = Path(args[3]).read_bytes()
        elif sub == "download":
            Path(args[4]).write_bytes(self.remote_files[args[3]])
        elif sub == "ls":
            out = self.listings.get(args[3], "")
        return subprocess.CompletedProcess(cmd, 0, out, "")

    def popen(self, cmd, **kwargs):
        args = self._record(cmd)
        script = Path(args[4]).read_text(encoding="ascii")
        self.scripts.append(script)
        text = self.exec_output.get(Path(args[4]).name, "")
        if callable(text):
            text = text(script)
        return FakeProc(text)

    def subs(self):
        return [c[0] for c in self.calls]


class FakeResponse:
    def __init__(self, payload=b"", status=200):
        self.payload = payload
        self.status = status

    def read(self, *a):
        return self.payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fake_urlopen(probe_status=None, sts_requests=None, sts_reports_expiry=True, source_seconds_left=1800):
    statuses = {"allowed": 200, "denied": 403, "listing": 403}
    statuses.update(probe_status or {})

    def opener(request, timeout=None):
        url = request.full_url
        if url == cb.STS_URL:
            if sts_requests is not None:
                sts_requests.append(request)
            grant = {"access_token": GRANT_TOKEN}
            if sts_reports_expiry:
                grant["expires_in"] = 3599
            return FakeResponse(json.dumps(grant).encode())
        if "tokeninfo" in url:
            assert SOURCE_TOKEN in request.data.decode()
            return FakeResponse(json.dumps({"expires_in": source_seconds_left}).encode())
        assert request.headers["Authorization"] == "Bearer " + GRANT_TOKEN
        if "maxResults" in url:
            code = statuses["listing"]
        elif "training.tfrecord" in url:
            code = statuses["allowed"]
        else:
            code = statuses["denied"]
        if code >= 400:
            raise HTTPError(url, code, "x", {}, io.BytesIO())
        return FakeResponse(b"{}", code)
    return opener


class BrainColabTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.repo = self.base / "repo"
        make_repo(self.repo)
        self.private = self.base / "private"
        self.fake = FakeCLI()

    def main(self, *argv, urlopen=None):
        out, err = io.StringIO(), io.StringIO()
        which = lambda name: "C:/fake/" + name
        with patch.object(cb.subprocess, "run", side_effect=self.fake.run), \
                patch.object(cb.subprocess, "Popen", side_effect=self.fake.popen), \
                patch.object(cb.shutil, "which", side_effect=which), \
                patch.object(cb, "urlopen", side_effect=urlopen or fake_urlopen()), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cb.main(["--private", str(self.private), *argv], repo_root=self.repo)
        return code, out.getvalue(), err.getvalue()

    def record_session(self, endpoint=ENDPOINT):
        cb.save_state(self.private, {"name": "ado-brain-0123abcd", "endpoint": endpoint,
                                     "gpu": "T4", "created": "2026-11-26T00:00:00+00:00"})

    # ---------------------------------------------------------- bundle

    def test_bundle_contains_only_source_and_is_deterministic(self):
        self.assertIn("ado/brain/epoch_artifacts.py", cb.bundle_members())
        members = cb.bundle_members(self.repo)
        self.assertEqual(members, ["ado/__init__.py", "ado/brain/__init__.py",
                                   "ado/brain/nets/model.py", "ado/brain/womd.py"])
        first, second = self.base / "a.zip", self.base / "b.zip"
        digest, _ = cb.build_bundle(first, self.repo)
        self.assertEqual(digest, cb.build_bundle(second, self.repo)[0])
        self.assertEqual(digest, hashlib.sha256(first.read_bytes()).hexdigest())
        with zipfile.ZipFile(first) as packed:
            self.assertEqual(sorted(packed.namelist()), members)
            self.assertEqual(packed.read("ado/brain/womd.py"), b"print('womd')\n")

    def test_push_verifies_remote_hash(self):
        self.record_session()

        def remote(script):
            digest = hashlib.sha256(self.fake.uploads[cb.REMOTE_ZIP]).hexdigest()
            return f"unpacking\nADO_PUSH_OK {digest}\n"
        self.fake.exec_output["ado_push.py"] = remote
        code, out, err = self.main("push")
        self.assertEqual(code, 0, err)
        self.assertIn("Pushed source", out)
        self.assertIn("shutil.rmtree(_dst", self.fake.scripts[0])

        self.fake.exec_output["ado_push.py"] = "ADO_PUSH_OK " + "0" * 64 + "\n"
        code, _, err = self.main("push")
        self.assertEqual(code, 1)
        self.assertIn("SHA-256", err)

        self.fake.exec_output["ado_push.py"] = "Traceback\n"
        code, _, err = self.main("push")
        self.assertEqual(code, 1)
        self.assertIn("did not confirm", err)

    # ---------------------------------------------------------- names and scripts

    def test_run_name_validation(self):
        for good in ("r1", "A", "run_2026.11-26", "x" * 64):
            self.assertEqual(cb.validate_run_name(good), good)
        for bad in ("", "-r", ".r", "_r", "a b", "a/b", "..", "a\n", "x" * 65, "r'1", "é"):
            with self.assertRaises(cb.ColabError, msg=bad):
                cb.validate_run_name(bad)
        code, _, err = self.main("train", "--name", "../etc")
        self.assertEqual(code, 1)
        self.assertIn("Invalid run name", err)
        self.assertEqual(self.fake.calls, [])

    def spec_of(self, script):
        tree = ast.parse(script)
        assign = next(node for node in tree.body if isinstance(node, ast.Assign)
                      and node.targets[0].id == "_ADO_SPEC")
        call = assign.value
        self.assertEqual(ast.unparse(call.func), "json.loads")
        self.assertEqual(len(call.args), 1)
        self.assertIsInstance(call.args[0], ast.Constant)
        return json.loads(call.args[0].value)

    def test_generated_scripts_are_ascii_and_injection_safe(self):
        evil = "x'); import os; os.system('rm -rf /') #\"\\ \u00e9\u4e2d"
        argv = cb.train_argv("r1", 2.5, 3, "--tag " + shlex.quote(evil) + " --lr 0.1")
        self.assertEqual(argv[-4:], ["--tag", evil, "--lr", "0.1"])
        self.assertEqual(argv[:8], ["-m", "ado.brain.train", "--data", cb.REMOTE_DATA,
                                    "--out", cb.REMOTE_RUNS + "/r1", "--minutes", "2.5"])
        script = cb.job_script(argv, cleanup=[cb.GRANT_PATH])
        script.encode("ascii")
        compile(script, "job.py", "exec")
        spec = self.spec_of(script)
        self.assertEqual(spec["argv"], argv)
        self.assertEqual(spec["cwd"], cb.REMOTE_SRC)
        self.assertEqual(spec["cleanup"], [cb.GRANT_PATH])
        self.assertIn("ADO_EXIT", script)
        self.assertIn("[sys.executable, '-u']", script)
        self.assertIn("PYTHONUNBUFFERED='1'", script)
        for source in (cb.push_script(), cb.pull_script("r.1_x-y")):
            source.encode("ascii")
            compile(source, "s.py", "exec")
        with self.assertRaises(cb.ColabError):
            cb.pull_script("a'); import os #")
        with self.assertRaises(cb.ColabError):
            cb.train_argv("r1", extra="--tag 'unbalanced")

    def test_extract_argv(self):
        self.assertEqual(cb.extract_argv(4, 1, 8), [
            "-m", "ado.brain.womd", "--out", "/content/brain-data", "--train-shards", "4",
            "--val-shards", "1", "--grant", "/content/.ado-waymo-job-grant.json",
            "--samples-per-scenario", "8"])
        self.assertNotIn("--samples-per-scenario", cb.extract_argv(4, 1))

    def test_find_marker_uses_last_full_line(self):
        lines = ["ADO_EXIT 0 trailing", "noise ADO_EXIT 0", "ADO_EXIT 3", "tail"]
        self.assertEqual(cb.find_marker(lines, "ADO_EXIT"), "3")
        self.assertIsNone(cb.find_marker(["ADO_EXIT"], "ADO_EXIT"))

    @unittest.skipIf(os.name == "nt", "the remote wrapper uses select() on pipes (Linux VM)")
    def test_wrapper_runs_locally_on_posix(self):
        script = cb.job_script(["-c", "import sys; print('hi'); sys.exit(4)"], cwd=str(self.base))
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.stdout.splitlines()[-2:], ["hi", "ADO_EXIT 4"])

    # ---------------------------------------------------------- private dir

    def test_private_dir_inside_repo_is_refused(self):
        for inside in (self.repo, self.repo / "out", self.repo / "ado" / ".." / "x"):
            with self.assertRaises(cb.ColabError):
                cb.check_private_dir(inside, self.repo)
        if os.name == "nt":
            with self.assertRaises(cb.ColabError):
                cb.check_private_dir(str(self.repo / "out").upper(), self.repo)
        self.assertEqual(cb.check_private_dir(self.private, self.repo), self.private.resolve())
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cb.main(["--private", str(self.repo / "runs"), "--dry-run", "status"], repo_root=self.repo)
        self.assertEqual(code, 1)
        self.assertIn("inside the git repo", err.getvalue())

    # ---------------------------------------------------------- grant

    def test_grant_rule_is_read_only_on_both_prefixes(self):
        rule = cb.access_boundary_rule()
        resource = "projects/_/buckets/waymo_open_dataset_motion_v_1_3_1"
        self.assertEqual(rule["availableResource"], "//storage.googleapis.com/" + resource)
        self.assertEqual(rule["availablePermissions"], ["inRole:roles/storage.objectViewer"])
        expression = rule["availabilityCondition"]["expression"]
        self.assertEqual(expression,
                         f"resource.name.startsWith('{resource}/objects/uncompressed/scenario/training/') || "
                         f"resource.name.startsWith('{resource}/objects/uncompressed/scenario/validation/')")
        self.assertFalse(cb.PROBE_DENIED.startswith(cb.PREFIXES))
        self.assertTrue(cb.PROBE_ALLOWED.startswith(cb.PREFIXES[0]))

    def extract_ok_output(self, script):
        return "reading shards\nADO_REMOVED /content/.ado-waymo-job-grant.json\nADO_EXIT 0\n"

    def test_extract_uploads_scoped_grant_without_printing_tokens(self):
        self.record_session()
        self.fake.exec_output["ado_extract.py"] = self.extract_ok_output
        requests = []
        code, out, err = self.main("extract", "--train-shards", "2", "--val-shards", "1",
                                   urlopen=fake_urlopen(sts_requests=requests))
        self.assertEqual(code, 0, err)
        for token in (SOURCE_TOKEN, GRANT_TOKEN):
            self.assertNotIn(token, out + err)
            self.assertFalse(any(token in script for script in self.fake.scripts))
            self.assertFalse(any(token in " ".join(call) for call in self.fake.calls))
        grant = json.loads(self.fake.uploads[cb.GRANT_PATH])
        self.assertEqual(grant["access_token"], GRANT_TOKEN)
        self.assertEqual(grant["bucket"], cb.BUCKET)
        self.assertEqual(grant["allowed_prefixes"], list(cb.PREFIXES))
        self.assertNotIn(SOURCE_TOKEN, self.fake.uploads[cb.GRANT_PATH].decode())
        from urllib.parse import parse_qs
        form = parse_qs(requests[0].data.decode())
        options = json.loads(form["options"][0])
        self.assertEqual(options["accessBoundary"]["accessBoundaryRules"], [cb.access_boundary_rule()])
        self.assertNotIn("rm", self.fake.subs())
        statuses = self.fake.subs().count("status")
        self.assertGreaterEqual(statuses, 2)  # before grant and before exec
        spec = self.spec_of(self.fake.scripts[0])
        self.assertEqual(spec["argv"], cb.extract_argv(2, 1))
        self.assertEqual(spec["cleanup"], [cb.GRANT_PATH])

    def test_training_survives_a_dropped_connection_only_if_the_run_finished(self):
        self.record_session()
        self.fake.exec_output["ado_train.py"] = "epoch 1\nADO_TRAIN_OK {}\n"       # no ADO_EXIT: connection lost
        code, out, err = self.main("train", "--name", "v9")
        self.assertNotEqual(code, 0)
        self.assertIn("may still be running", out + err)
        self.fake.listings["content/brain-runs/v9"] = "brain.onnx\ncheckpoint.pt\nmetrics.json\n"
        code, out, err = self.main("train", "--name", "v9")
        self.assertEqual(code, 0, err)
        self.assertIn("finished on Colab", out + err)

    def test_detached_training_and_watch(self):
        import ast
        self.record_session()
        self.fake.exec_output["ado_detach.py"] = "ADO_DETACHED 4242\n"
        code, out, err = self.main("train", "--name", "big", "--minutes", "60", "--detach")
        self.assertEqual(code, 0, err)
        ast.parse(self.fake.scripts[-1])
        self.assertIn("start_new_session=True", self.fake.scripts[-1])
        self.assertIn("/content/brain-runs/big", self.fake.scripts[-1])
        self.fake.exec_output["ado_watch.py"] = "epoch 3\nADO_STATE running\n"
        code, out, err = self.main("watch", "--name", "big")
        self.assertEqual(code, 0, err)
        ast.parse(self.fake.scripts[-1])
        self.assertIn("state: running", out)
        code, out, err = self.main("watch", "--name", "bad name; rm -rf /")
        self.assertNotEqual(code, 0)

    def test_guard_copies_run_files_home_and_keeps_the_kernel_busy(self):
        import ast
        self.record_session()
        ast.parse(cb.keepalive_script(["a", "b"]))
        folder = "content/brain-runs/big"
        progress = "pid\ntrain.log\ncheckpoint.pt\ncheckpoint-epoch3.pt\nmetrics-epoch3.json\n"
        finished = progress + "metrics.json\nbrain.onnx\nbrain-epoch3.onnx\nbrain-epoch4.onnx.part\n"
        rounds = iter([progress] + [finished] * 5)
        real_run = self.fake.run
        retry_paths = {f"/content/brain-runs/big/{name}" for name in
                       ("brain-epoch3.onnx", "checkpoint.pt", "brain.onnx", "metrics.json")}
        failures = set()

        def run(cmd, **kwargs):
            args = [str(c) for c in cmd][1:]
            if args[0] == "ls":
                self.fake.listings[folder] = next(rounds)
            if args[0] == "download" and args[3] in retry_paths - failures and "metrics.json" in self.fake.listings[folder]:
                failures.add(args[3])
                return subprocess.CompletedProcess(cmd, 1, "", "temporary download failure")
            return real_run(cmd, **kwargs)
        self.fake.run = run
        for name, body in (("train.log", b"epoch   3  loss 1.0\n"), ("checkpoint.pt", b"weights"),
                           ("metrics.json", b"{}"), ("brain.onnx", b"onnx"),
                           ("checkpoint-epoch3.pt", b"epoch weights"), ("metrics-epoch3.json", b'{"epoch": 3}'),
                           ("brain-epoch3.onnx", b"epoch ONNX")):
            self.fake.remote_files[f"/content/brain-runs/big/{name}"] = body
        with patch.object(cb.time, "sleep", lambda seconds: None):
            code, out, err = self.main("guard", "--names", "big", "--interval", "1")
        self.assertEqual(code, 0, err)
        target = self.private / "runs" / "big"
        self.assertEqual((target / "checkpoint.pt").read_bytes(), b"weights")
        self.assertEqual((target / "brain.onnx").read_bytes(), b"onnx")
        self.assertEqual((target / "checkpoint-epoch3.pt").read_bytes(), b"epoch weights")
        self.assertEqual((target / "metrics-epoch3.json").read_bytes(), b'{"epoch": 3}')
        self.assertEqual((target / "brain-epoch3.onnx").read_bytes(), b"epoch ONNX")
        self.assertEqual(sum(call[0] == "download" and call[3].endswith("/checkpoint-epoch3.pt")
                             for call in self.fake.calls), 1)
        self.assertEqual(failures, retry_paths)
        final_downloads = [Path(call[3]).name for call in self.fake.calls
                           if call[0] == "download" and Path(call[3]).name in cb.GUARD_FINAL]
        self.assertEqual(final_downloads[-3:], ["checkpoint.pt", "brain.onnx", "metrics.json"])
        self.assertTrue((target / "NOTICE.md").is_file())
        self.assertIn("epoch 3 loss 1.0", out)
        self.assertIn("big: finished", out)
        self.assertIn("exec", self.fake.subs())                   # an idle kernel got a keep-alive cell

    def test_guard_preserves_local_epoch_files_on_a_replacement_run(self):
        self.record_session()
        folder = "content/brain-runs/big"
        old, new = [f"epoch-generation-{digit * 32}" for digit in ("1", "2")]
        old_progress = f"{old}\ncheckpoint-epoch1.pt\nbrain-epoch1.onnx\ncheckpoint-epoch2.pt\n"
        new_final = f"{new}\ncheckpoint-epoch1.pt\ncheckpoint.pt\nbrain.onnx\nmetrics.json\n"
        self.fake.remote_files.update({f"/{folder}/{name}": body for name, body in {
            "checkpoint-epoch1.pt": b"earlier epoch 1", "checkpoint-epoch2.pt": b"earlier epoch 2",
            "brain-epoch1.onnx": b"earlier ONNX", "metrics-epoch1.json": b"during rotation",
            "checkpoint.pt": b"new final weights", "brain.onnx": b"new ONNX", "metrics.json": b"new final metrics",
        }.items()})
        phase = 0
        listings = 0
        real_run = self.fake.run

        def run(cmd, **kwargs):
            nonlocal listings
            args = [str(c) for c in cmd][1:]
            if args[0] == "ls":
                listings += 1
                if phase == 0:
                    self.fake.listings[folder] = old_progress
                elif phase == 1 and listings == 1:
                    self.fake.listings[folder] = old_progress + "metrics-epoch1.json\n"
                else:
                    self.fake.listings[folder] = new_final
            return real_run(cmd, **kwargs)

        def sleep(seconds):
            nonlocal phase, listings
            phase += 1
            listings = 0
            self.assertLessEqual(phase, 2)
            if phase == 2:
                self.fake.remote_files[f"/{folder}/checkpoint-epoch1.pt"] = b"replacement epoch 1"

        self.fake.run = run
        with patch.object(cb.time, "sleep", sleep):
            code, _, err = self.main("guard", "--names", "big", "--interval", "1")
        self.assertEqual(code, 0, err)
        target = self.private / "runs" / "big"
        self.assertTrue((target / new).is_file())
        self.assertEqual((target / "checkpoint-epoch1.pt").read_bytes(), b"replacement epoch 1")
        self.assertFalse((target / "checkpoint-epoch2.pt").exists())
        self.assertFalse((target / "brain-epoch1.onnx").exists())
        archived, = (target / "previous-epochs").iterdir()
        self.assertTrue((archived / old).is_file())
        self.assertEqual((archived / "checkpoint-epoch1.pt").read_bytes(), b"earlier epoch 1")
        self.assertEqual((archived / "checkpoint-epoch2.pt").read_bytes(), b"earlier epoch 2")
        self.assertEqual((archived / "brain-epoch1.onnx").read_bytes(), b"earlier ONNX")
        self.assertFalse((archived / "metrics-epoch1.json").exists())

    def test_extract_in_parts_issues_a_grant_per_batch(self):
        self.record_session()
        self.fake.exec_output["ado_extract.py"] = self.extract_ok_output
        requests = []
        code, out, err = self.main("extract", "--train-shards", "4", "--val-shards", "2", "--parts", "3",
                                   urlopen=fake_urlopen(sts_requests=requests))
        self.assertEqual(code, 0, err)
        self.assertEqual(len(requests), 3)
        self.assertEqual([self.spec_of(s)["argv"][-1] for s in self.fake.scripts], ["0/3", "1/3", "2/3"])

    def test_a_command_that_reports_a_lost_connection_or_goes_silent_is_stopped(self):
        import threading

        class Hung:
            """A CLI process that prints once and then never ends, like the real one did."""
            def __init__(self, first):
                self.killed = threading.Event()
                outer = self

                class Stream:
                    def __iter__(self):
                        yield first
                        outer.killed.wait(5)

                    def close(self):
                        pass
                self.stdout = Stream()

            def kill(self):
                self.killed.set()

            def wait(self):
                return 1

        client = cb.Colab("colab", out=io.StringIO())
        process = Hung("RuntimeError: Connection was lost.\n")
        with patch.object(cb.subprocess, "Popen", return_value=process):
            with self.assertRaises(cb.ColabError):
                client.stream(["exec"])
        self.assertTrue(process.killed.is_set())
        client.silence = 0.2
        process = Hung("Staging 42 shards\n")
        with patch.object(cb.subprocess, "Popen", return_value=process):
            with self.assertRaisesRegex(cb.ColabError, "silent"):
                client.stream(["exec"])
        self.assertTrue(process.killed.is_set())

    def test_a_batch_whose_connection_drops_is_retried(self):
        self.record_session()
        outputs = iter(["Staging\n", self.extract_ok_output(""), self.extract_ok_output("")])   # first try: no ADO_EXIT
        self.fake.exec_output["ado_extract.py"] = lambda script: next(outputs)
        with patch.object(cb.Runner, "retry_wait", 0):
            code, out, err = self.main("extract", "--train-shards", "4", "--val-shards", "2", "--parts", "2")
        self.assertEqual(code, 0, err)
        self.assertIn("Retrying", out + err)
        self.assertEqual([self.spec_of(s)["argv"][-1] for s in self.fake.scripts], ["0/2", "0/2", "1/2"])
        self.assertIn("rm", self.fake.subs())          # the failed attempt's grant was removed

    def test_grant_lifetime_falls_back_to_the_source_token(self):
        # Google's token service omits expires_in for some user credentials.
        import time
        with patch.object(cb, "_gcloud_token", return_value=SOURCE_TOKEN), \
                patch.object(cb, "urlopen", side_effect=fake_urlopen(sts_reports_expiry=False)):
            grant = cb.issue_job_grant("gcloud")
        self.assertAlmostEqual(grant["expires_at"] - time.time(), 1800, delta=5)
        with patch.object(cb, "_gcloud_token", return_value=SOURCE_TOKEN), \
                patch.object(cb, "urlopen", side_effect=fake_urlopen(sts_reports_expiry=False,
                                                                     source_seconds_left=120)):
            with self.assertRaises(cb.ColabError):
                cb.issue_job_grant("gcloud")

    def test_grant_removed_when_extraction_fails(self):
        self.record_session()
        for output in ("ADO_REMOVED /content/.ado-waymo-job-grant.json\nADO_EXIT 1\n",
                       "Traceback (most recent call last)\n", ""):
            self.fake.calls.clear()
            self.fake.exec_output["ado_extract.py"] = output
            code, out, err = self.main("extract", "--train-shards", "1", "--val-shards", "1")
            self.assertEqual(code, 1)
            self.assertIn(["rm", "-s", "ado-brain-0123abcd", cb.GRANT_PATH], self.fake.calls)
            self.assertNotIn(GRANT_TOKEN, out + err)

    def test_grant_removed_when_upload_fails(self):
        self.record_session()
        self.fake.fail.add("upload")
        code, _, err = self.main("extract", "--train-shards", "1", "--val-shards", "1")
        self.assertEqual(code, 1)
        self.assertIn("colab upload failed", err)
        self.assertEqual(self.fake.subs()[-1], "rm")

    def test_bad_grant_scope_is_never_uploaded(self):
        self.record_session()
        code, _, err = self.main("extract", "--train-shards", "1", "--val-shards", "1",
                                 urlopen=fake_urlopen({"denied": 200}))
        self.assertEqual(code, 1)
        self.assertIn("scope check failed", err)
        self.assertNotIn("upload", self.fake.subs())
        self.assertNotIn(GRANT_TOKEN, err)

    # ---------------------------------------------------------- session identity

    def test_endpoint_change_is_detected(self):
        self.record_session(endpoint="gpu-t4-s-OLD")
        for argv in (("push",), ("train", "--name", "r1"), ("pull", "--name", "r1"),
                     ("extract", "--train-shards", "1", "--val-shards", "1")):
            self.fake.calls.clear()
            code, _, err = self.main(*argv)
            self.assertEqual(code, 1, argv)
            self.assertIn("changed endpoint", err)
            self.assertEqual(self.fake.subs(), ["status"], argv)
        code, _, err = self.main("stop")
        self.assertEqual(code, 1)
        self.assertNotIn("stop", self.fake.subs())
        self.assertTrue(cb.state_path(self.private).is_file())

    def test_start_records_session_and_refuses_second(self):
        self.fake.endpoint = None
        statuses = iter([None, ENDPOINT])

        def run(cmd, **kwargs):
            if cmd[1] == "status":
                self.fake.endpoint = next(statuses)
            return FakeCLI.run(self.fake, cmd, **kwargs)
        self.fake.run = run
        code, out, err = self.main("start", "--gpu", "L4", "--high-mem")
        self.assertEqual(code, 0, err)
        state = cb.load_state(self.private)
        self.assertRegex(state["name"], r"^ado-brain-[0-9a-f]{8}$")
        self.assertEqual((state["endpoint"], state["gpu"]), (ENDPOINT, "L4"))
        self.assertIn(["new", "-s", state["name"], "--gpu", "L4", "--high-mem"], self.fake.calls)
        self.fake.run = FakeCLI.run.__get__(self.fake)
        self.fake.calls.clear()
        code, _, err = self.main("start")
        self.assertEqual(code, 1)
        self.assertIn(state["name"], err)
        self.assertNotIn("new", self.fake.subs())

    def test_stop_deletes_state(self):
        self.record_session()
        code, out, err = self.main("stop")
        self.assertEqual(code, 0, err)
        self.assertIn(["stop", "-s", "ado-brain-0123abcd"], self.fake.calls)
        self.assertFalse(cb.state_path(self.private).exists())

    # ---------------------------------------------------------- train and pull

    def test_train_streams_and_checks_exit_marker(self):
        self.record_session()
        self.fake.exec_output["ado_train.py"] = "epoch 1 loss 0.5\nADO_HEARTBEAT\nADO_EXIT 0\n"
        code, out, err = self.main("train", "--name", "r1", "--minutes", "5", "--extra", "--lr 0.01")
        self.assertEqual(code, 0, err)
        self.assertIn("epoch 1 loss 0.5", out)
        self.assertNotIn("ADO_HEARTBEAT", out)
        spec = self.spec_of(self.fake.scripts[0])
        self.assertEqual(spec["argv"][-4:], ["--minutes", "5", "--lr", "0.01"])
        self.fake.exec_output["ado_train.py"] = "ADO_EXIT 2\n"
        self.assertEqual(self.main("train", "--name", "r1")[0], 1)
        self.fake.exec_output["ado_train.py"] = "epoch 1\n"
        self.assertEqual(self.main("train", "--name", "r1")[0], 1)

    def test_pull_verifies_and_extracts_with_license_files(self):
        self.record_session()
        remote_runs = self.base / "remote"
        run = remote_runs / "r1"
        (run / "logs").mkdir(parents=True)
        (run / ".epoch-export-pending").mkdir()
        (run / "logs/curve.json").write_bytes(b"{}")
        (run / "model.pt").write_bytes(b"weights")
        (run / "checkpoint-epoch1.pt").write_bytes(b"epoch weights")
        (run / "metrics-epoch1.json").write_bytes(b'{"epoch": 1}')
        (run / "brain-epoch1.onnx").write_bytes(b"epoch ONNX")
        (run / ".epoch-export-pending/brain-epoch2.onnx").write_bytes(b"incomplete")
        old, new = [f"epoch-generation-{digit * 32}" for digit in ("1", "2")]
        (run / new).touch()
        target = self.private / "runs" / "r1"
        target.mkdir(parents=True)
        (target / old).touch()
        (target / "checkpoint-epoch2.pt").write_bytes(b"earlier epoch weights")
        (target / "metrics.json").write_bytes(b"earlier final metrics")
        archive = self.base / "remote.zip"
        marker = io.StringIO()
        with patch.object(cb, "REMOTE_RUNS", str(remote_runs)), contextlib.redirect_stdout(marker):
            script = cb.pull_script("r1").replace(cb._embed("/content/brain-r1.zip"), cb._embed(str(archive)))
            exec(script, {})
        payload = archive.read_bytes()
        self.fake.remote_files["/content/brain-r1.zip"] = payload
        self.fake.exec_output["ado_pull.py"] = marker.getvalue()
        code, out, err = self.main("pull", "--name", "r1")
        self.assertEqual(code, 0, err)
        for name in ("brain-r1.zip", "model.pt", "logs/curve.json", new, "checkpoint-epoch1.pt",
                     "metrics-epoch1.json", "brain-epoch1.onnx", "NOTICE.md",
                     "WAYMO_DATASET_AGREEMENT.txt"):
            self.assertTrue((target / name).is_file(), name)
        self.assertFalse((target / ".epoch-export-pending").exists())
        self.assertFalse((target / "checkpoint-epoch2.pt").exists())
        archived, = (target / "previous-epochs").iterdir()
        self.assertTrue((archived / old).is_file())
        self.assertEqual((archived / "checkpoint-epoch2.pt").read_bytes(), b"earlier epoch weights")
        self.assertEqual((archived / "metrics.json").read_bytes(), b"earlier final metrics")
        shutil.rmtree(target)
        self.fake.exec_output["ado_pull.py"] = "ADO_PULL " + "f" * 64 + "\n"
        code, _, err = self.main("pull", "--name", "r1")
        self.assertEqual(code, 1)
        self.assertIn("SHA-256", err)
        self.assertFalse((target / "brain-r1.zip").exists())
        self.assertFalse((target / "brain-r1.zip.part").exists())

    # ---------------------------------------------------------- dry run

    def test_dry_run_makes_no_subprocess_or_network_calls(self):
        commands = (("start", "--gpu", "A100"), ("push",), ("status",), ("stop",),
                    ("extract", "--train-shards", "2", "--val-shards", "1", "--samples-per-scenario", "4"),
                    ("train", "--name", "r1", "--epochs", "2", "--extra", "--lr 0.1"),
                    ("pull", "--name", "r1"))
        for recorded in (False, True):
            if recorded:
                self.record_session()
            for argv in commands:
                out, err = io.StringIO(), io.StringIO()
                with patch.object(cb.subprocess, "run") as run, patch.object(cb.subprocess, "Popen") as popen, \
                        patch.object(cb, "urlopen") as opener, \
                        contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    code = cb.main(["--private", str(self.private), "--dry-run", *argv], repo_root=self.repo)
                if argv == ("stop",) and not recorded:
                    self.assertEqual(code, 1)
                else:
                    self.assertEqual(code, 0, (argv, err.getvalue()))
                run.assert_not_called()
                popen.assert_not_called()
                opener.assert_not_called()
        self.assertTrue(cb.state_path(self.private).is_file())
        self.assertFalse((self.private / "runs").exists())

    def test_dry_run_prints_commands_and_scripts(self):
        self.record_session()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cb.main(["--private", str(self.private), "--dry-run", "extract", "--train-shards", "3",
                     "--val-shards", "1"], repo_root=self.repo)
        text = out.getvalue()
        self.assertRegex(text, r"\$ \S*colab\S* upload -s ado-brain-0123abcd")
        self.assertIn("ado.brain.womd", text)
        self.assertIn("inRole:roles/storage.objectViewer", text)
        self.assertIn("ADO_EXIT", text)


if __name__ == "__main__":
    unittest.main()

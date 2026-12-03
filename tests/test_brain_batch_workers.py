"""Exercise worker training with synthetic roads and actual spawned processes."""
import json
import multiprocessing
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

try:
    import torch
except ImportError:
    torch = None
else:
    from ado.brain import scene, train
    from tests.test_brain_pass_probes import road

requires_export = unittest.skipUnless(find_spec("onnx") and find_spec("onnxruntime"), "requires ONNX export")


def delay_second_worker(marker):
    # Process.start returns before a Windows child unpickles the target's pipe.
    # Hold child 1 inside the import of this module until the trainer cancels it.
    start = multiprocessing.process.BaseProcess.start

    def launch(process):
        if process.name != "planner-batch-1":
            return start(process)
        with patch.dict(os.environ, ADO_TEST_WORKER_IMPORT=str(marker)):
            start(process)
        deadline = time.monotonic() + 20
        while not marker.exists():
            if time.monotonic() >= deadline or not process.is_alive():
                raise AssertionError("The second worker did not reach its startup gate")
            time.sleep(.01)

    return patch.object(multiprocessing.process.BaseProcess, "start", launch)


def write_roads(folder):
    inputs, future = road(12)
    arrays = {name: value.numpy().astype(scene.ARRAYS[name][1]) for name, value in inputs.items()}
    arrays["future"] = future.numpy()
    np.savez(folder / "train-0.npz", **arrays)
    np.savez(folder / "val-0.npz", **{name: value[:4] for name, value in arrays.items()})


def train_until_budget(argv):
    from ado.brain import batch_workers
    from torch.optim.optimizer import register_optimizer_step_post_hook

    # Advance the trainer clock only when the first real optimizer step finishes.
    # This exercises a partially consumed queue regardless of Windows startup latency.
    clock = SimpleNamespace(now=0.0, perf_counter=time.perf_counter)
    clock.time = lambda: clock.now
    clock.monotonic = lambda: time.monotonic() + clock.now
    hook = register_optimizer_step_post_hook(lambda *unused: setattr(clock, "now", 61.0))
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(train, "time", clock))
            stack.enter_context(patch.object(batch_workers, "time", clock))
            if os.name == "nt":
                marker = Path(argv[argv.index("--out") + 1]) / "worker-importing"
                stack.enter_context(delay_second_worker(marker))
            train.main(argv)
            if os.name == "nt" and marker.read_text() != "waiting":
                raise AssertionError("Deadline shutdown waited for the second worker to finish bootstrapping")
    finally:
        hook.remove()
    if multiprocessing.active_children() or any(t.name.startswith("batch-transfer") for t in threading.enumerate()):
        raise AssertionError("Prefetch survived the time-budget exit")


def train_until_error(argv):
    with patch.object(train, "planning_loss", side_effect=RuntimeError("optimizer input failed")):
        with unittest.TestCase().assertRaisesRegex(RuntimeError, "optimizer input failed"):
            train.main(argv)
    if multiprocessing.active_children() or any(t.name.startswith("batch-transfer") for t in threading.enumerate()):
        raise AssertionError("Prefetch survived an error in the training process")


class CountingOrder:
    """Track how far ahead the pipeline has read the epoch order."""

    def __init__(self, index):
        self.index = index
        self.device = index.device
        self.reads = 0

    def __len__(self):
        return len(self.index)

    def __getitem__(self, item):
        self.reads += 1
        return self.index[item]


class GatedRecipe(SimpleNamespace):
    """Hold the real batch builder while the parent is waiting for its reply."""

    @property
    def pass_v2(self):
        if not self.resume.is_set():
            self.waiting.set()
            if not self.resume.wait(20):
                raise TimeoutError("Worker outlived the pipeline deadline")
        return True


def check_pipeline(scenario):
    from ado.brain.batch_workers import BatchWorkers

    inputs, future = road(13)
    inputs["ego"][:, 0] += torch.arange(13) * .05
    data = dict(inputs, future=future)
    original = {key: value.clone() for key, value in data.items()}
    args = train.training_parser().parse_args([
        "--data", ".", "--out", ".", "--seed", "123", "--workers", "2",
        "--pass-v2", "--passes", ".5", "--stalls", ".2", "--route-offsets", ".2",
    ])
    main_count = 8
    clear = torch.arange(13) % 3 != 0
    index = torch.tensor([7, 1, 9, 0, 1, 11, 2, 5, 4, 8, 6, 2, 12])
    checks = unittest.TestCase()
    rng = [torch.Generator().manual_seed(args.seed + worker).get_state() for worker in range(2)]
    if scenario == "deadline":
        context = multiprocessing.get_context("spawn")
        options = vars(args).copy()
        del options["pass_v2"]
        args = GatedRecipe(**options, resume=context.Event(), waiting=context.Event())
        args.resume.set()
        with BatchWorkers(data, args, main_count, clear) as pool:
            list(pool.batches(index[:6], 3))  # Both processes are ready before the deadline starts.
            args.resume.clear()
            order = CountingOrder(index)
            start = time.monotonic()
            checks.assertEqual(list(pool.batches(order, 3, deadline=start + 1)), [])
            checks.assertTrue(args.waiting.is_set())
            checks.assertEqual(order.reads, 2)
            checks.assertLess(time.monotonic() - start, 10)
            checks.assertEqual(multiprocessing.active_children(), [])
    elif scenario == "error":
        index[3] = 1000
        with checks.assertRaisesRegex((RuntimeError, IndexError), r"(?i)(out of (bounds|range)|indexerror)"):
            with BatchWorkers(data, args, main_count, clear) as pool:
                list(pool.batches(index, 3))
    else:
        with BatchWorkers(data, args, main_count, clear) as pool:
            if os.name == "nt":
                checks.assertTrue(all(value.is_shared() for value in data.values()))
            for indices in (index, index.flip((0,))):
                order = CountingOrder(indices)
                seen = 0
                for batch, result in enumerate(pool.batches(order, 3)):
                    checks.assertLessEqual(order.reads, batch + 1 + args.workers)
                    selected = indices[batch * 3:(batch + 1) * 3]
                    worker = batch % args.workers
                    torch.set_rng_state(rng[worker])
                    expected = train.build_training_batch(data, selected, args, main_count, clear)
                    rng[worker] = torch.get_rng_state()
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)
                    seen += len(result[1])
                checks.assertEqual(seen, len(indices))
            if os.name == "nt":
                # Both interpreters are already spawned. A temporary change between
                # epochs distinguishes shared storage from two pickled dataset copies.
                data["ego"][0, 1:] = torch.tensor([17.25, 1.])
                try:
                    for sample, _, _, _ in pool.batches(torch.tensor([0, 0]), 1):
                        checks.assertEqual(sample["ego"][0, 1].item(), 17.25)
                finally:
                    data["ego"][0].copy_(original["ego"][0])
    checks.assertEqual(multiprocessing.active_children(), [])
    checks.assertFalse(any(t.name.startswith("batch-transfer") for t in threading.enumerate()))
    torch.testing.assert_close(data, original, rtol=0, atol=0)


def windows_process_job(child):
    """Keep the venv launcher, real interpreter and workers in one cancellable job."""
    import ctypes
    from ctypes.wintypes import HANDLE

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = HANDLE
    handle = kernel.CreateJobObjectW(None, None)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    job = HANDLE(handle)
    if not kernel.AssignProcessToJobObject(job, HANDLE(int(child._handle))):
        error = ctypes.get_last_error()
        kernel.CloseHandle(job)
        raise ctypes.WinError(error)
    return kernel, job


@unittest.skipIf(torch is None, "requires PyTorch")
class BatchWorkers(unittest.TestCase):
    def run_command(self, args, folder):
        env = os.environ.copy()
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env[name] = "1"
        # File output lets a broken worker retain its inherited handle without
        # stranding the test in a pipe read when the deadline expires.
        with (folder / "run.log").open("w+", encoding="utf8") as log:
            executable = sys.executable
            if os.name == "nt" and sys.executable != sys._base_executable:
                # Match multiprocessing.spawn: get a handle to the real interpreter.
                env["__PYVENV_LAUNCHER__"] = executable
                executable = sys._base_executable
            child = subprocess.Popen([executable, "-m", *args], env=env, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=os.name != "nt")
            job = None
            try:
                if os.name == "nt":
                    kernel, job = windows_process_job(child)
                try:
                    status = child.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    if job is not None:
                        if not kernel.TerminateJobObject(job, 1):
                            import ctypes
                            raise ctypes.WinError(ctypes.get_last_error())
                    else:
                        os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=5)
                    log.seek(0)
                    self.fail("Worker training did not finish within 120 seconds\n" + log.read())
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=5)
                if job is not None:
                    kernel.CloseHandle(job)
            log.seek(0)
            output = log.read()
        self.assertEqual(status, 0, output)
        return output

    def train_run(self, folder, name, *, timed=False):
        out = folder / name
        module = ["tests.test_brain_batch_workers", "budget"] if timed else ["ado.brain.train"]
        args = ["--data", str(folder), "--out", str(out), "--workers", "2", "--seed", "42",
                "--device", "cpu", "--batch", "4", "--dim", "8", "--heads", "2", "--layers", "1",
                "--decoder-layers", "1", "--epochs", "1", "--pass-v2", "--passes", "1",
                "--passes-occupied", "0", "--route-offsets", "0", "--collision-weight", ".25",
                "--offroad-weight", ".25"]
        if timed:
            args.extend(["--minutes", "1"])
        self.assertIn("ADO_TRAIN_OK", self.run_command([*module, *args], folder))
        report = json.loads((out / "metrics.json").read_text(encoding="utf8"))
        self.assertEqual(report["arguments"]["workers"], 2)
        self.assertEqual(report["epochs"], 1)
        return report

    def test_pipeline_orders_and_bounds_work_and_propagates_worker_errors(self):
        with tempfile.TemporaryDirectory() as temp:
            for scenario in ("ordered", "error"):
                with self.subTest(scenario=scenario):
                    self.run_command(["tests.test_brain_batch_workers", scenario], Path(temp))

    def test_deadline_interrupts_pending_worker_reply(self):
        with tempfile.TemporaryDirectory() as temp:
            self.run_command(["tests.test_brain_batch_workers", "deadline"], Path(temp))

    @requires_export
    def test_same_seed_reproduces_checkpoint_and_target_counts(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            write_roads(folder)
            reports = [self.train_run(folder, name) for name in ("first", "second")]
            for report in reports:
                self.assertEqual(report["steps"], 3)
                self.assertEqual(report["history"][0]["samples"], 12)
                self.assertGreater(report["history"][0]["pass_targets"]["passes"], 0)
            first, second = reports
            for key in ("loss", "pass_targets", "pass_probe", "collision_loss", "offroad_loss"):
                self.assertEqual(first["history"][0][key], second["history"][0][key], key)
            states = [torch.load(folder / name / "checkpoint.pt", map_location="cpu")["state"]
                      for name in ("first", "second")]
            torch.testing.assert_close(states[0], states[1], rtol=0, atol=0)

    @requires_export
    def test_minutes_expires_after_one_update_with_prefetched_work(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            write_roads(folder)
            report = self.train_run(folder, "partial", timed=True)
            self.assertEqual(report["steps"], 1)
            self.assertEqual(report["history"][0]["samples"], 4)
            epoch = torch.load(folder / "partial/checkpoint-epoch1.pt", map_location="cpu", weights_only=True)
            self.assertEqual(epoch["metrics"]["samples"], 4)
            self.assertFalse((folder / "partial/checkpoint-epoch2.pt").exists())

    def test_parent_training_error_stops_prefetch(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            write_roads(folder)
            self.run_command(["tests.test_brain_batch_workers", "trainer-error", "--data", str(folder),
                              "--out", str(folder / "failed"), "--workers", "2", "--device", "cpu",
                              "--epochs", "1", "--batch", "4", "--dim", "8", "--heads", "2", "--layers", "1"], folder)


if __name__ == "__mp_main__" and "ADO_TEST_WORKER_IMPORT" in os.environ:
    marker = Path(os.environ["ADO_TEST_WORKER_IMPORT"])
    marker.write_text("waiting")
    time.sleep(30)
    marker.write_text("resumed")
elif __name__ == "__main__":
    import faulthandler
    faulthandler.dump_traceback_later(90)
    if sys.argv[1:2] == ["budget"]:
        train_until_budget(sys.argv[2:])
    elif sys.argv[1:2] == ["trainer-error"]:
        train_until_error(sys.argv[2:])
    elif sys.argv[1:2] in (["ordered"], ["error"], ["deadline"]):
        check_pipeline(sys.argv[1])
    else:
        unittest.main()

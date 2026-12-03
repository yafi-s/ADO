"""Ordered CPU batch preparation with one outstanding request per worker."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import multiprocessing as mp
import random
import sys
import time
import traceback

import numpy as np
import torch


class _WindowsChildPipe:
    """Transfer the pipe endpoint during spawn, so the child owns it even before unpickling."""

    def __init__(self, connection):
        self.connection = connection

    def __reduce__(self):
        from multiprocessing.connection import PipeConnection
        from multiprocessing.context import get_spawning_popen

        # The default reducer leaves a duplicate in the parent for the child to
        # claim during unpickling. Cancelling during startup would keep that end
        # open indefinitely and strand the parent's outstanding read or write.
        handle = get_spawning_popen().duplicate_for_child(self.connection.fileno())
        return PipeConnection, (handle,)


def _map_leaves(value, convert):
    if isinstance(value, dict):
        return {key: _map_leaves(item, convert) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_map_leaves(item, convert) for item in value)
    return convert(value)


def _worker(connection, data, args, main_count, clear_to_go, worker_id, inherited_peers):
    try:
        # On fork, copies of parent endpoints would otherwise keep the pipes
        # open in orphan workers if the trainer exited unexpectedly.
        for peer in inherited_peers:
            peer.close()
        from .train import build_training_batch

        torch.set_num_threads(1)
        seed = (args.seed + worker_id) % (2 ** 64)
        torch.default_generator.manual_seed(seed)
        np.random.seed(seed % (2 ** 32))
        random.seed(seed)
        with torch.no_grad():
            while True:
                try:
                    index = connection.recv()
                except EOFError:
                    return
                if index is None:
                    return
                batch = build_training_batch(data, torch.from_numpy(index), args, main_count, clear_to_go)
                # One ordinary message avoids a shared-memory handle for every feature/mask.
                connection.send((True, _map_leaves(batch, lambda x: x.numpy() if torch.is_tensor(x) else x)))
    except BaseException:
        try:
            connection.send((False, traceback.format_exc()))
        except OSError:
            pass  # The parent cancelled the job and closed its pipe.
    finally:
        connection.close()


def to_device(batch, device):
    if device.type == "cpu":
        return batch
    return _map_leaves(batch, lambda x: x.to(device, non_blocking=True) if torch.is_tensor(x) else x)


class BatchWorkers:
    """Persistent workers read an immutable CPU dataset. The parent owns sampling and optimization."""

    def __init__(self, data, args, main_count, clear_to_go=None):
        if args.workers < 1:
            raise ValueError("BatchWorkers requires at least one worker")
        if any(t.device.type != "cpu" for t in data.values()) or (
                clear_to_go is not None and clear_to_go.device.type != "cpu"):
            raise ValueError("batch workers require CPU training tensors")
        self.data, self.args, self.main_count, self.clear_to_go = data, args, main_count, clear_to_go
        self.processes, self.connections, self.jobs = [], [], []
        self.transfers = None
        self.closed = False

    def __enter__(self):
        if self.closed or self.processes:
            raise RuntimeError("batch workers have already been started")
        # Fork before initializing the trainer's CUDA model on Linux. Read-only storage is
        # inherited copy-on-write there. Spawned workers receive shared CPU storage handles.
        context = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
        if context.get_start_method() == "spawn":
            for tensor in self.data.values():
                tensor.share_memory_()
            if self.clear_to_go is not None:
                self.clear_to_go.share_memory_()
        threads = torch.get_num_threads()
        prepare_fork = context.get_start_method() == "fork" and threads != 1
        if prepare_fork:
            # CPU preprocessing may have started an OpenMP pool. Fork with the
            # parent's tensor operations single-threaded, before GPU training starts.
            torch.set_num_threads(1)
        try:
            for worker_id in range(self.args.workers):
                parent, child = context.Pipe()
                peers = (*self.connections, parent) if context.get_start_method() == "fork" else ()
                endpoint = _WindowsChildPipe(child) if sys.platform == "win32" else child
                process = context.Process(target=_worker, name=f"planner-batch-{worker_id}", daemon=True,
                                          args=(endpoint, self.data, self.args, self.main_count,
                                                self.clear_to_go, worker_id, peers))
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self.processes.append(process)
                self.connections.append(parent)
                self.jobs.append(None)
            # Start I/O threads only after all forks. A pipe read can block on a
            # partial payload; the trainer can cancel even during that transfer.
            self.transfers = ThreadPoolExecutor(max_workers=self.args.workers, thread_name_prefix="batch-transfer")
        except BaseException:
            self.close()
            raise
        finally:
            if prepare_fork:
                torch.set_num_threads(threads)
        return self

    def _exchange(self, worker_id, index, pin_device):
        connection = self.connections[worker_id]
        try:
            connection.send(index)
            ok, payload = connection.recv()
        except (EOFError, OSError) as exc:
            raise RuntimeError(f"{self.processes[worker_id].name} disconnected") from exc
        if not ok:
            raise RuntimeError(f"{self.processes[worker_id].name} failed\n{payload}")
        batch = _map_leaves(payload, lambda x: torch.from_numpy(x) if isinstance(x, np.ndarray) else x)
        if pin_device is not None:
            # Page-lock in a parent I/O thread, before the training loop requests the CUDA copy.
            with torch.cuda.device(pin_device):
                batch = _map_leaves(batch, lambda x: x.pin_memory() if torch.is_tensor(x) else x)
        return batch

    def _submit(self, worker_id, order, start, batch_size, pin_device):
        index = order[start:start + batch_size].numpy()
        self.jobs[worker_id] = self.transfers.submit(self._exchange, worker_id, index, pin_device)

    def _next(self, worker_id, deadline):
        expected = self.jobs[worker_id]
        pending = {job for job in self.jobs if job is not None}
        while pending:
            remaining = None if deadline is None else max(0., deadline - time.monotonic())
            ready, pending = wait(pending, timeout=remaining, return_when=FIRST_COMPLETED)
            if not ready:
                return None
            for job in ready:
                job.result()  # surface a worker failure even if another slot is due first
            if expected in ready:
                self.jobs[worker_id] = None
                return expected.result()

    def batches(self, order, batch_size, *, deadline=None, pin_device=None):
        """Yield in sampler order. Batch k always uses worker k modulo N, regardless of finish times."""
        if self.closed or self.transfers is None or any(self.jobs):
            raise RuntimeError("batch workers are closed or already serving an epoch")
        n = len(self.processes)
        complete = False
        try:
            for i, start in enumerate(range(0, min(len(order), n * batch_size), batch_size)):
                if deadline is not None and time.monotonic() >= deadline:
                    return
                self._submit(i, order, start, batch_size, pin_device)
            for k, start in enumerate(range(0, len(order), batch_size)):
                i = k % n
                batch = self._next(i, deadline)
                if batch is None or (deadline is not None and time.monotonic() >= deadline):
                    return
                next_start = start + n * batch_size
                if next_start < len(order):
                    self._submit(i, order, next_start, batch_size, pin_device)
                complete = start + batch_size >= len(order)
                yield batch
            complete = True
        finally:
            if not complete:
                self.close()

    def close(self):
        if self.closed:
            return
        self.closed = True
        for process, channel, job in zip(self.processes, self.connections, self.jobs):
            if process.is_alive():
                if job is not None and not job.done():
                    process.terminate()
                else:
                    try:
                        channel.send(None)
                    except (BrokenPipeError, EOFError, OSError):
                        pass
        for process in self.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
        if self.transfers is not None:
            self.transfers.shutdown(wait=True, cancel_futures=True)
        for channel, process in zip(self.connections, self.processes):
            channel.close()
            process.close()
        self.jobs.clear()

    def __exit__(self, *exc_info):
        self.close()

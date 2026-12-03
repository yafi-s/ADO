"""Finite-schedule reports use requested occurrence order, independent of completion order."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace
import unittest

import numpy as np

from ado.brain.replay.reports import resolve_starts, run_starts


class _Capture:
    def __init__(self, name):
        self.path = Path(name)

    def __len__(self):
        return 50


class _FakeEnv:
    pass_v2 = True
    details = False

    def __init__(self, size=2, warmup=2):
        self.size = size
        self.warmup_ticks = warmup
        self.bank = SimpleNamespace(scenarios=[_Capture("a.npz"), _Capture("b.npz"), _Capture("train.npz")])
        self.starts = self
        self.sampler = None
        self.calls = 0
        self.scenario_ids = np.zeros(size, int)
        self.start_ticks = self.scenario_ids.copy()
        self.warmup_remaining = self.scenario_ids.copy()
        self.ticks = self.scenario_ids.copy()
        self.ego = np.zeros((size, 5))
        self.nearest_gap_m = np.zeros(size)
        self.release_events = {}

    def validate(self, pairs, count):
        values = np.asarray(pairs)
        if np.any(values[:, 0] > 1):
            raise ValueError("outside split")
        if np.any(values[:, 1] < 5) or np.any(values[:, 1] > 44):
            raise ValueError("invalid start")
        return values

    def _install(self, slots):
        pairs = self.sampler(self, len(slots), None)
        self.scenario_ids[slots], self.start_ticks[slots] = pairs.T
        self.ticks[slots] = self.start_ticks[slots] - self.warmup_ticks
        self.warmup_remaining[slots] = self.warmup_ticks
        self.ego[slots, 0] = self.ticks[slots]
        self.nearest_gap_m[slots] = np.where(self.scenario_ids[slots] == 1, np.inf, .25)

    def reset(self, *, sampler):
        self.sampler = sampler
        self._install(np.arange(self.size))
        return self.observe()

    def observe(self):
        return dict(tick=self.ticks.copy())

    def step(self, paths, *, details):
        assert details
        np.testing.assert_array_equal(paths, self.ticks)
        self.calls += 1
        warm = self.warmup_remaining > 0
        self.warmup_remaining -= warm
        self.ticks += 1
        self.ego[:, 0] = self.ticks
        length = np.where(self.scenario_ids == 0, 3, 1)
        reason = np.where(self.scenario_ids == 0, "horizon", "out_of_recording")
        done = self.ticks == self.start_ticks + length
        signal = (self.ticks == self.start_ticks + 1) & (self.scenario_ids == 0)
        sparse = {slot: [dict(type="contact", tick=int(self.ticks[slot]), scored=False,
                              reason="ambiguous")] for slot in np.flatnonzero(signal)}
        gap = np.where(self.scenario_ids == 0, np.where(self.ticks == self.start_ticks, .25, 2.), np.inf)
        result = SimpleNamespace(warmup=warm, events=sparse, nearest_gap_m=gap, ticks=self.ticks.copy(),
                                 done=done, reason=reason, ego=self.ego.copy(), controls=np.zeros((self.size, 3)),
                                 terms=dict(red_lights=signal.astype(int) * 2, offroad=signal,
                                            oncoming=np.zeros(self.size, bool), progress_m=(~warm).astype(float)))
        if np.any(done):
            self._install(np.flatnonzero(done))
        return result


class _Policy:
    pass_v2 = True

    def select(self, observation):
        return observation["tick"], observation["tick"] % 3

    def act(self, observation):
        return self.select(observation)[0]


def _start(name, tick):
    return {"scenario": name, "tick": tick}


class ReportTests(unittest.TestCase):
    def test_uneven_early_finishes_duplicates_and_partial_batch(self):
        starts = [_start("a.npz", 15), _start("b.npz", 7), _start("b.npz", 7),
                  _start("a.npz", 10), _start("a.npz", 15)]
        records, trace = run_starts(_FakeEnv(), _Policy(), starts, trace_index=4)
        self.assertEqual([r["request_index"] for r in records], list(range(5)))
        self.assertEqual([r["scenario"] for r in records], [s["scenario"] for s in starts])
        self.assertEqual([r["start_tick"] for r in records], [s["tick"] for s in starts])
        self.assertEqual([r["ticks"] for r in records], [3, 1, 1, 3, 3])
        self.assertEqual([r["reason"] for r in records], ["horizon", "out_of_recording", "out_of_recording",
                                                          "horizon", "horizon"])
        for r in records:
            t = r["start_tick"] + 1
            self.assertEqual(r["progress_m"], r["ticks"])
            self.assertEqual(r["warmup_start_tick"] + 2, r["start_tick"])
            self.assertEqual(r["end_tick"], r["start_tick"] + r["ticks"])
            self.assertEqual(r["minimum_gap_m"], .25 if r["scenario_id"] == 0 else None)
            self.assertEqual(r["offroad_ticks"], [t] if r["scenario_id"] == 0 else [])
            self.assertEqual(r["red_crossing_ticks"], [t, t] if r["scenario_id"] == 0 else [])
            self.assertEqual(r["oncoming_ticks"], [])
            self.assertEqual(r["events"], [dict(type="contact", tick=t, scored=False, reason="ambiguous")]
                             if r["scenario_id"] == 0 else [])
        self.assertEqual([r["action_tick"] for r in trace], list(range(13, 18)))
        self.assertEqual([r["warmup"] for r in trace], [True, True, False, False, False])
        for row in trace:
            self.assertEqual(row["chosen_index"], row["action_tick"] % 3)
            self.assertEqual(row["action_pose"]["x_m"], row["action_tick"])
            self.assertEqual(row["endpoint_pose"]["x_m"], row["endpoint_tick"])
            self.assertEqual(row["endpoint_tick"], row["action_tick"] + 1)

    def test_single_release_without_warmup_in_oversized_vector(self):
        records, trace = run_starts(_FakeEnv(size=4, warmup=0), _Policy(), [_start("a.npz", 11)])
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["minimum_gap_m"], .25)
        self.assertEqual(trace, [])

    def test_jsonl_cli_and_trace_on_synthetic_archives(self):
        from ado.brain import scene
        from ado.brain.replay.data import Scenario
        from ado.brain.replay.runner import main
        from ado.brain.replay.synthetic import write_synthetic

        class Policy:
            weights = "synthetic"
            pass_v2 = True

            def select(self, observation):
                path = np.zeros((len(observation["ego"]), scene.FUTURE_STEPS, 2), np.float32)
                path[:, :, 0] = np.arange(1, 1 + scene.FUTURE_STEPS) * 3.
                return path, np.ones(len(path), dtype=int)

            def act(self, observation):
                return self.select(observation)[0]

        root = Path(".local/replay-round2")
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as folder:
            folder = Path(folder)
            paths, map_file = write_synthetic(folder, seeds=(1, 2), ticks=100)
            releases = [int(Scenario.load(p).valid_starts(3, 20)[0]) for p in paths]
            schedule = [_start(paths[i].name, releases[i]) for i in (1, 0, 1)]
            starts = folder / "starts.json"
            output, trace = folder / "episodes.jsonl", folder / "trace.jsonl"
            starts.write_text(json.dumps(schedule), encoding="utf-8")
            args = [*map(str, paths), "--map", str(map_file), "--policy", "synthetic-policy",
                    "--starts", str(starts), "--episode-ticks", "3", "--batch-size", "2",
                    "--trace", str(trace), "--trace-index", "2"]
            with patch("ado.brain.replay.runner.BatchedPolicy", return_value=Policy()), redirect_stdout(StringIO()):
                self.assertEqual(main([*args, "--output", str(output)]), 0)
            records = [json.loads(row) for row in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["request_index"] for row in records], [0, 1, 2])
            self.assertEqual([row["scenario"] for row in records], [s["scenario"] for s in schedule])
            self.assertEqual([row["ticks"] for row in records], [3] * 3)
            self.assertEqual(records[0]["terms"], records[2]["terms"])
            self.assertEqual(records[0]["events"], records[2]["events"])
            traced = [json.loads(row) for row in trace.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["action_tick"] for row in traced], list(range(releases[1] - 20, releases[1] + 3)))
            self.assertEqual([row["warmup"] for row in traced], [True] * 20 + [False] * 3)
            self.assertEqual([row["chosen_index"] for row in traced], [1] * 23)
            endpoint_gaps = [row["endpoint_nearest_gap_m"] for row in traced[19:]]
            finite = [gap for gap in endpoint_gaps if gap is not None]
            self.assertEqual(records[2]["minimum_gap_m"], min(finite) if finite else None)

    def test_all_requests_validate_before_any_drive(self):
        env = _FakeEnv()
        for invalid in (_start("train.npz", 10), _start("a.npz", 1), _start("a.npz", True),
                        _start("a.npz", -3), _start("sub/a.npz", 10), {"scenario": "a.npz"}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                run_starts(env, _Policy(), [_start("b.npz", 10), invalid])
            self.assertIsNone(env.sampler)
            self.assertEqual(env.calls, 0)
        env.bank.scenarios.append(_Capture("sub/a.npz"))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            resolve_starts(env, [_start("a.npz", 9)])


if __name__ == "__main__":
    unittest.main()

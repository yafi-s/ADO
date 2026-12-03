"""Standing-hazard selection and fixed-start outcomes on synthetic replay."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from ado.brain.rl.obstacles import obstacle_starts, obstacle_summary
from ado.brain.rl.reward import CONTACT_KINDS, RewardConfig

try:
    from ado.brain.rl.rollout import evaluate
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    evaluate = None


def hazard(kind="cones", station=105., **overrides):
    return dict(dict(kind=kind, placed=True, station_m=station), **overrides)


def scenario(hazards):
    return SimpleNamespace(hazards=hazards, station=np.full(20, 100.), path=Path("synthetic.npz"))


class Policy:
    def __init__(self):
        self.rows = 0

    def greedy(self, obs):
        size = len(obs["ego"])
        self.rows += size
        return np.zeros((size, 8, 2), np.float32)


class EpisodeFixture:
    """One warm action and two scored actions; terminal state immediately resets."""
    batch_size = 4
    episode_ticks = 2

    def __init__(self):
        self.bank = SimpleNamespace(scenarios=[scenario([hazard()]) for _ in range(10)])
        self.bank.scenarios[8] = scenario([])

    def reset(self, pairs, *, observe=True):
        self.sid, self.release = pairs.T
        self.age = np.zeros(len(pairs), int)
        return self.observe() if observe else None

    def observe(self, *, slots=None):
        return {"ego": self.age if slots is None else self.age[slots]}

    def step(self, paths):
        sid, age = self.sid, self.age
        warm = age == 0
        # Warmup and the coverage-cut endpoint carry misleading signals on purpose.
        cut = (age == 2) & np.isin(sid, [5, 9])
        contact = warm | cut | ((age == 1) & np.isin(sid, [1, 2])) | ((age == 2) & (sid == 7))
        red = (age == 1) & (sid == 6)
        progress = np.where(warm | cut, 99., np.where((age == 1) & np.isin(sid, [1, 7, 9]), 11., 0.))
        progress[(age == 2) & (sid == 0)] = 11.
        ego = np.zeros((len(age), 5))
        ego[:, 4] = np.where(sid == 3, .29, .3)
        done = (age == 2)
        zero = np.zeros(len(age), int)
        terms = {f"{kind}_contacts": zero for kind in CONTACT_KINDS}
        terms.update(contacts=contact, object_contacts=contact, red_lights=red, unseen_red=zero,
                     offroad=zero, oncoming=zero, progress_m=progress, out_of_recording=cut)
        result = SimpleNamespace(ticks=self.release + age, ego=ego, terms=terms, warmup=warm, done=done)
        self.age = np.where(done, 0, age + 1)
        return result


class ObstacleTests(unittest.TestCase):
    def test_eligibility_uses_release_station_and_tow_horizon_and_archive_order(self):
        scenarios = [
            scenario([hazard("slow-lead"), hazard(placed=False), hazard(station=104.99), hazard(station=160.01),
                      hazard(tow_tick=2), hazard(tow_tick=13), hazard("door", 160., tow_tick=14, towed=True),
                      hazard("stalled", 105.)]),
            scenario([hazard("breakdown", 105., tow_tick=-1)]),
            scenario([hazard("double-parked", 110., tow_tick=None)]),
            scenario([hazard(towed=True)]),
        ]
        pairs = np.array([(0, 10), (1, 10), (2, 10), (3, 10), (1, 10)])
        rows = obstacle_starts(SimpleNamespace(scenarios=scenarios), pairs, 3)
        self.assertEqual(list(rows), [0, 1, 2, 4])
        self.assertEqual([row["gap_m"] for row in rows.values()], [60., 5., 10., 5.])
        self.assertEqual(rows[0]["kind"], "door")

    @unittest.skipIf(evaluate is None, "requires torch")
    def test_first_pass_contact_cut_red_stop_and_motion_on_the_measured_trajectory(self):
        ids = [7, 0, 6, 2, 5, 4, 9, 1, 3, 8, 0]
        pairs = [(sid, 10) for sid in ids]
        reports = []
        for compact in (False, True):
            policy = Policy()
            report = evaluate(EpisodeFixture(), policy, pairs, RewardConfig.load(), compact=compact)
            self.assertEqual(policy.rows, report["physical_ticks" if compact else "executed_slot_ticks"])
            reports.append(report)
        self.assertEqual(reports[0], reports[1])

        obstacles = reports[0]["obstacles"]
        rows = obstacles["starts"]
        self.assertEqual([r["start_index"] for r in rows], [i for i, sid in enumerate(ids) if sid != 8])
        self.assertEqual([r["scenario_index"] for r in rows], [sid for sid in ids if sid != 8])
        self.assertEqual([r["outcome"] for r in rows], [
            "passed_with_contact", "passed_cleanly", "cut", "contact_before_pass", "cut", "approaching",
            "passed_cleanly", "passed_with_contact", "stopped_behind", "passed_cleanly"])
        self.assertEqual([(r["pass_tick"], r["end_tick"]) for r in (rows[0], rows[3], rows[7])],
                         [(11, 12), (None, 11), (11, 11)])
        self.assertEqual([r["end_reason"] for r in rows[2:5]], ["red_light", "contact", "out_of_recording"])
        self.assertEqual((obstacles["eligible_starts"], obstacles["passed_cleanly"], obstacles["cut"]), (10, 3, 2))
        self.assertEqual(sum(v for k, v in obstacles.items() if k not in ("eligible_starts", "starts")), 10)
        self.assertEqual(reports[0]["contacts"], 3)
        json.dumps(obstacles, allow_nan=False)

    @unittest.skipIf(evaluate is None, "requires torch")
    def test_listed_hazards_can_yield_an_empty_cohort(self):
        env = EpisodeFixture()
        env.bank.scenarios[0] = scenario([hazard(tow_tick=11)])
        report = evaluate(env, Policy(), [(0, 10)], RewardConfig.load())
        self.assertEqual(report["obstacles"], obstacle_summary([]))

    @unittest.skipIf(evaluate is None, "requires torch")
    def test_sharded_replay_reads_same_static_cohort_and_keeps_legacy_empty_report(self):
        from ado.brain.replay import MapPack, ReplayEnv, Scenario, ScenarioBank
        from ado.brain.replay.synthetic import write_synthetic
        from ado.brain.rl.workers import WorkerReplayEnv

        with TemporaryDirectory() as tmp:
            paths, map_path = write_synthetic(tmp, seeds=(13,), ticks=60)
            options = dict(episode_ticks=3, warmup_ticks=2)
            pairs = [(0, 30), (0, 31), (0, 30)]
            reward = RewardConfig.load()
            town = MapPack.load(map_path)
            bank = ScenarioBank([Scenario.load(paths[0])])
            env = ReplayEnv(bank, town, 2, **options)
            legacy = evaluate(env, Policy(), pairs, reward, compact=True)
            self.assertNotIn("obstacles", legacy)
            self.assertEqual(obstacle_summary([])["eligible_starts"], 0)
            with np.load(paths[0]) as archive:
                arrays = dict(archive)
            station = float(arrays["station"][30]) + 15.
            np.savez_compressed(paths[0], **dict(arrays, hazards=json.dumps([hazard(station=station)])))
            bank = ScenarioBank([Scenario.load(paths[0])])
            env = ReplayEnv(bank, town, 2, **options)
            local = evaluate(env, Policy(), pairs, reward, compact=True)
            with WorkerReplayEnv(paths, map_path, 2, workers=1, **options) as workers:
                sharded = evaluate(workers, Policy(), pairs, reward, compact=True)
            self.assertEqual(local, sharded)
            self.assertEqual(local.pop("obstacles")["eligible_starts"], 3)
            self.assertEqual(local, legacy)

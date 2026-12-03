"""Replay quota and metadata checks using synthetic rows."""
import random
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from ado.brain import scene
    from ado.brain.rollout_buffer import RolloutReplayBuffer


def _row(marker):
    obs = {name: np.full(shape, marker, dtype=np.bool_ if dtype == np.bool_ else np.float32)
           for name, (shape, dtype) in scene.ARRAYS.items()}
    return obs, np.full(scene.FUTURE[0], marker, dtype=np.float32)


def _batch(size):
    obs, future = _row(0.)
    inputs = {name: torch.from_numpy(np.repeat(arr[None], size, axis=0)) for name, arr in obs.items()}
    keep = torch.ones(size, dtype=torch.bool)
    outcomes = {"pass": keep, "recovery": keep, "stationary_stop": keep, "perturbed": keep,
                "perturb_pose": torch.ones(size, 2), "stop_slot": torch.full((size,), 4, dtype=torch.long),
                "rollout_targets": torch.ones(size, scene.AGENTS, dtype=torch.bool),
                "recovery_counts": dict(eligible=size, requested=size, selected=size, checked=size)}
    return inputs, torch.from_numpy(np.repeat(future[None], size, axis=0)), keep, outcomes


@unittest.skipIf(torch is None, "requires PyTorch")
class RolloutBuffer(unittest.TestCase):
    def test_fifo_copies_inputs_and_retains_geometry_precision(self):
        buffer = RolloutReplayBuffer(capacity=2, seed=7)
        for marker, kind, source, cohort, pre_contact in (
                (1., "pass", "train_random", "cone_bend", False),
                (2.0003, "brake", "train_augmented", "walker", True),
                (3., "stand", "train_random", "stopped_queue", False)):
            obs, future = _row(marker)
            buffer.add(obs, torch.from_numpy(future), kind=kind, source=source, cohort=cohort,
                       pre_contact=pre_contact)
            obs["lanes"].fill(999.)
            future.fill(999.)

        summary = buffer.summary()
        self.assertEqual((summary["size"], summary["capacity"], summary["added"]), (2, 2, 3))
        self.assertEqual(summary["by_kind"], {"brake": 1, "stand": 1})
        self.assertEqual(summary["by_source"], {"train_random": 1, "train_augmented": 1})
        self.assertEqual(summary["by_cohort"], {"walker": 1, "stopped_queue": 1})
        self.assertEqual((summary["pre_contact"], summary["ordinary_replay"]), (1, 1))
        (inputs, future, _, outcomes), log = buffer.mix(_batch(2), 1.)
        self.assertTrue(torch.equal(future[:, 0, 0].sort().values, torch.tensor([2.0003, 3.])))
        self.assertTrue(torch.equal(inputs["lanes"][:, 0, 0, 0], future[:, 0, 0]))
        self.assertTrue(torch.equal(outcomes["rollout_pre_contact"], future[:, 0, 0] < 3.))
        self.assertEqual(log["by_cohort"], summary["by_cohort"])
        self.assertLess(RolloutReplayBuffer().summary()["storage_bytes"], 23 * 1024 ** 2)

    def test_mix_clears_replaced_metadata_and_preserves_raw_batch(self):
        buffer = RolloutReplayBuffer(seed=11)
        buffer.add(*_row(7.), kind="wait", source="train_augmented", cohort="red_line", pre_contact=True)
        raw = _batch(7)
        (inputs, future, pass_rows, outcomes), log = buffer.mix(raw, .5)
        chosen = outcomes["rollout_replay"]
        self.assertEqual(log, dict(batch_rows=7, requested=3, replaced=3, pre_contact=3, ordinary_replay=0,
                                   by_kind={"wait": 3}, by_source={"train_augmented": 3}, by_cohort={"red_line": 3}))
        self.assertEqual(int(chosen.sum()), 3)
        self.assertTrue(torch.equal(outcomes["rollout_pre_contact"], chosen))
        self.assertTrue(torch.equal(pass_rows, ~chosen))
        for key in ("pass", "recovery", "perturbed", "stationary_stop"):
            self.assertTrue(torch.equal(outcomes[key], ~chosen))
            self.assertTrue(raw[3][key].all())
        self.assertTrue(torch.equal(outcomes["rollout_targets"], (~chosen)[:, None].expand(-1, scene.AGENTS)))
        self.assertEqual(outcomes["stop_slot"][chosen].tolist(), [-1] * 3)
        self.assertEqual(outcomes["stop_slot"][~chosen].tolist(), [4] * 4)
        self.assertFalse(outcomes["perturb_pose"][chosen].any())
        self.assertTrue(outcomes["perturb_pose"][~chosen].all())
        self.assertEqual(outcomes["recovery_counts"], dict(eligible=7, requested=7, selected=4, checked=7))
        self.assertTrue(raw[3]["rollout_targets"].all())
        self.assertEqual(raw[3]["recovery_counts"]["selected"], 7)
        self.assertNotIn("rollout_replay", raw[3])
        self.assertFalse(raw[1].any())
        self.assertTrue(raw[2].all())
        for key, value in inputs.items():
            self.assertFalse(raw[0][key].any())
            self.assertTrue((value[chosen] == (True if value.dtype == torch.bool else 7.)).all())
            self.assertFalse(value[~chosen].any())
        self.assertTrue((future[chosen] == 7.).all())
        self.assertFalse(future[~chosen].any())

    def test_empty_and_fractional_quotas(self):
        buffer = RolloutReplayBuffer(capacity=1)
        raw = _batch(20)
        mixed, log = buffer.mix(raw, .15)
        self.assertIs(mixed[0], raw[0])
        self.assertIs(mixed[1], raw[1])
        self.assertEqual((log["requested"], log["replaced"], log["by_kind"]), (3, 0, {}))
        self.assertFalse(mixed[3]["rollout_replay"].any())
        buffer.add(*_row(4.), kind="cruise", source="train_random")
        one = (*_batch(1)[:3], None)
        counts = []
        for _ in range(100):
            mixed, log = buffer.mix(one, .15)
            self.assertIsNone(mixed[3])
            counts.append(log["replaced"])
        self.assertEqual(counts[:7], [0] * 6 + [1])
        self.assertEqual(sum(counts), 15)

    def test_sampling_is_deterministic_and_leaves_global_rng_alone(self):
        torch_before = torch.random.get_rng_state()
        numpy_before = np.random.get_state()
        random_before = random.getstate()
        buffers = [RolloutReplayBuffer(capacity=10, seed=16) for _ in range(2)]
        for buffer in buffers:
            for marker in range(1, 11):
                buffer.add(*_row(marker), kind="cruise", source="train_random")
        raw = _batch(40)
        seen = set()
        for _ in range(4):
            (left, left_log), (right, right_log) = [buffer.mix(raw, .2) for buffer in buffers]
            self.assertEqual(left_log, right_log)
            self.assertTrue(torch.equal(left[1], right[1]))
            chosen = left[3]["rollout_replay"]
            self.assertEqual(len(left[1][chosen, 0, 0].unique()), 8)
            seen.add(tuple(chosen.nonzero().flatten().tolist()))
        self.assertGreater(len(seen), 1)
        self.assertTrue(torch.equal(torch_before, torch.random.get_rng_state()))
        np.testing.assert_equal(numpy_before, np.random.get_state())
        self.assertEqual(random_before, random.getstate())

    def test_rejects_invalid_rows_before_eviction(self):
        buffer = RolloutReplayBuffer(capacity=1)
        buffer.add(*_row(1.), kind="cruise", source="train_random")
        obs, future = _row(2.)
        with self.assertRaisesRegex(ValueError, "future must have shape"):
            buffer.add(obs, future[None], kind="pass", source="train_random")
        future[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "future must be finite"):
            buffer.add(obs, future, kind="pass", source="train_random")
        self.assertEqual(buffer.summary()["added"], 1)
        (inputs, _, _, _), _ = buffer.mix(_batch(1), 1.)
        self.assertEqual(inputs["ego"][0, 0].item(), 1.)

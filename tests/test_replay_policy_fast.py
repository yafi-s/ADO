"""CPU checks for the replay planner's device buffer layout and selection."""

import unittest

import numpy as np

from ado.brain import scene
from ado.brain.replay.runner import BatchedPolicy, _inputs, _packed_inputs

try:
    import torch
    from ado.brain.model import Brain
except ImportError:
    torch = None


def observation(batch):
    rng = np.random.default_rng(493)
    return {name: (rng.random((batch, *shape)) < 0.4 if dtype == np.bool_
                   else rng.normal(size=(batch, *shape)).astype(dtype))
            for name, (shape, dtype) in scene.ARRAYS.items()}


@unittest.skipIf(torch is None, "PyTorch is needed for packed planner tests")
class PackedPlannerTests(unittest.TestCase):
    def test_inputs_are_contiguous_typed_views_of_one_buffer(self):
        for batch in (1, 3, 4):
            with self.subTest(batch=batch):
                obs = observation(batch)
                obs["agents"] = obs["agents"][:, ::-1]  # Negative stride in recorded half precision.
                obs["lane_mask"] = obs["lane_mask"].astype(np.int8)
                clean = _inputs(obs, 3)
                tensors = _packed_inputs(clean, torch.device("cpu"))
                self.assertEqual(len({x.untyped_storage().data_ptr() for x in tensors.values()}), 1)
                for name, value in tensors.items():
                    self.assertEqual(value.dtype, torch.bool if name.endswith("mask") else torch.float32)
                    self.assertTrue(value.is_contiguous())
                    np.testing.assert_array_equal(value.numpy(), obs[name])

    def test_cpu_selection_matches_reference_on_mixed_sparse_inputs(self):
        model = Brain(dim=16, heads=2, layers=1, decoder_layers=1).eval()
        policy = BatchedPolicy(model, device=torch.device("cpu"))
        obs = observation(5)
        feed = _inputs(obs, 3)
        with torch.inference_mode():
            paths, logits = model(**{name: torch.from_numpy(value) for name, value in feed.items()})
        modes = logits.numpy().argmax(axis=1)
        selected, indices = policy.select(obs)
        self.assertEqual(indices.dtype, np.int64)
        self.assertEqual(selected.dtype, np.float32)
        np.testing.assert_array_equal(indices, modes)
        np.testing.assert_array_equal(selected, paths.numpy()[np.arange(len(modes)), modes])

    def test_wrong_device_amp_mask_and_input_names_are_reported(self):
        model = Brain(dim=8, heads=2, layers=1, decoder_layers=1)
        with self.assertRaisesRegex(ValueError, "Invalid torch device"):
            BatchedPolicy(model, device="cudaa")
        with self.assertRaisesRegex(ValueError, "CUDA"):
            BatchedPolicy(model, amp=True)
        obs = observation(2)
        obs["lane_mask"] = obs["lane_mask"].astype(np.float32)
        obs["lane_mask"][1, -1] = np.nan
        policy = BatchedPolicy(model)
        with self.assertRaisesRegex(ValueError, "lane_mask.*boolean"):
            policy.act(obs)
        obs["lane_maks"] = obs.pop("lane_mask")
        with self.assertRaisesRegex(ValueError, "missing planner input 'lane_mask'"):
            policy.act(obs)

    def test_nonfinite_unchosen_mode_is_rejected(self):
        class BadPath(Brain):
            def forward(self, **feed):
                batch = len(feed["ego"])
                paths = torch.zeros(batch, 2, scene.FUTURE_STEPS, 2)
                paths[-1, 1, 0, 1] = float("inf")
                return paths, torch.zeros(batch, 2)

        with self.assertRaisesRegex(ValueError, "nonfinite"):
            BatchedPolicy(BadPath(dim=8, heads=2, layers=1, decoder_layers=1)).act(observation(3))

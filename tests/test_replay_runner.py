"""Synthetic checks for planner inference and closed-loop episode accounting."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ado.brain import scene
from ado.brain.replay.data import MapPack, Scenario, ScenarioBank
from ado.brain.replay.observation import ObservationBuilder
from ado.brain.replay.runner import BatchedPolicy, run_episodes
from ado.brain.replay.synthetic import write_synthetic
from ado.brain.runtime import INPUTS, Planner

try:
    import torch
    from ado.brain.model import Brain
except ImportError:
    torch = None

try:
    import onnx
    import onnxruntime
except ImportError:
    onnx = None


def _tmpdir():
    work = Path(".local/replay-core")
    work.mkdir(parents=True, exist_ok=True)
    return TemporaryDirectory(dir=work)


def _zeros(size):
    return {name: np.zeros((size, *shape), np.bool_ if name.endswith("mask") else np.float32)
            for name, (shape, _) in scene.ARRAYS.items()}


class _ResettingEnv:
    """Different terminal ticks and outcomes, with visible autoreset mutations."""

    pass_v2 = True

    def __init__(self):
        self.ticks = np.array([10, 20, 30, 40])
        self.scenario_ids = np.array([7, 8, 9, 10])
        self.elapsed_ticks = np.zeros(4, dtype=int)
        self.observed = []
        self.calls = 0

    def observe(self):
        self.observed.append(self.ticks.tolist())
        obs = _zeros(len(self.ticks))
        obs["ego"][:, 0] = self.ticks
        return obs

    def step(self, paths):
        np.testing.assert_array_equal(paths[:, 0, 0], self.ticks)
        self.calls += 1
        if self.calls == 1:
            progress = [1.5, 10.25, -3.0, 7.0]
            contacts = [1, 0, 0, 0]
            done = np.array([True, False, False, False])
            reason = ["contact", "", "", ""]
        elif self.calls == 2:
            progress = [-0.25, 12.25, 2.0, 1.5]
            contacts = [0, 2, 0, 0]
            done = np.array([True, True, True, False])
            reason = ["out_of_recording", "contact", "horizon", ""]
        else:
            raise AssertionError("Runner advanced past the requested completions")
        # When the capture ends, the recording pointer can stay at the last valid pose.
        self.ticks += np.not_equal(reason, "out_of_recording")
        self.elapsed_ticks += 1
        result = SimpleNamespace(terms={"progress_m": np.array(progress), "contacts": np.array(contacts)},
                                 done=done, reason=np.array(reason), ticks=self.ticks.copy(),
                                 scenario_ids=self.scenario_ids.copy())
        self.scenario_ids[done] += 100
        self.ticks[done] += 1000
        self.elapsed_ticks[done] = 0
        return result


class ReplayEpisodeTests(unittest.TestCase):
    def test_autoresets_preserve_episode_boundaries_and_terminal_terms(self):
        batches = []

        class Policy:
            def act(self, obs):
                batches.append(len(obs["ego"]))
                out = np.zeros((len(obs["ego"]), scene.FUTURE_STEPS, 2), np.float32)
                out[:, 0, 0] = obs["ego"][:, 0]
                return out

        env = _ResettingEnv()
        report = run_episodes(env, Policy(), 3)
        self.assertEqual(batches, [4, 4])
        self.assertEqual(env.observed, [[10, 20, 30, 40], [1011, 21, 31, 41]])
        self.assertEqual(report["episodes"], [
            dict(slot=0, scenario_id=7, start_tick=10, end_tick=11, ticks=1, reason="contact",
                 terms=dict(progress_m=1.5, contacts=1)),
            dict(slot=0, scenario_id=107, start_tick=1011, end_tick=1011, ticks=1, reason="out_of_recording",
                 terms=dict(progress_m=-0.25, contacts=0)),
            dict(slot=1, scenario_id=8, start_tick=20, end_tick=22, ticks=2, reason="contact",
                 terms=dict(progress_m=22.5, contacts=2)),
        ])
        self.assertEqual(report["finished_episodes"], 4)
        self.assertEqual(report["omitted_finished_episodes"], 1)
        self.assertEqual(report["omitted_finished_transitions"], 2)
        self.assertEqual(report["unfinished_slots"], 1)
        self.assertEqual(report["unfinished_transitions"], 2)
        self.assertEqual(report["env_ticks"], 8)
        self.assertEqual(report["vector_steps"], 2)
        with self.assertRaisesRegex(ValueError, "fresh replay slots"):
            run_episodes(env, Policy(), 1)

    def test_lane_mismatch_fails_before_context_changes(self):
        env = _ResettingEnv()
        with self.assertRaisesRegex(ValueError, "lane metadata"):
            run_episodes(env, SimpleNamespace(pass_v2=False), 1)
        self.assertEqual(env.calls, 0)
        self.assertEqual(env.observed, [])


@unittest.skipIf(torch is None, "PyTorch is needed for model tests")
class BatchedPlannerTests(unittest.TestCase):
    def setUp(self):
        self.saved_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.generator = torch.random.fork_rng(devices=[])
        self.generator.__enter__()
        self.addCleanup(torch.set_num_threads, self.saved_threads)
        self.addCleanup(self.generator.__exit__, None, None, None)
        torch.manual_seed(47)

    def test_one_model_call_selects_each_row_and_checks_outputs(self):
        class TestBrain(Brain):
            def __init__(self):
                super().__init__(dim=8, heads=2, layers=1, decoder_layers=1, modes=3)
                self.calls = []
                self.invalid = None

            def forward(self, **feed):
                self.calls.append((len(feed["ego"]), self.training, torch.is_inference_mode_enabled()))
                paths = torch.arange(9, dtype=torch.float32).reshape(3, 3, 1, 1).expand(-1, -1, 8, 2)
                logits = torch.tensor([[2., 2., 1.], [0., 4., 4.], [-1., 0., 1.]])
                if self.invalid == "nonfinite":
                    logits[1, 0] = float("nan")
                if self.invalid == "shape":
                    return paths[:2], logits[:2]
                return paths, logits

        model = TestBrain()
        policy = BatchedPolicy(model)
        obs = _zeros(3)
        paths, modes = policy.select(obs)
        np.testing.assert_array_equal(modes, [0, 1, 2])
        np.testing.assert_array_equal(paths[:, 0, 0], [0, 4, 8])
        self.assertEqual(model.calls, [(3, False, True)])
        self.assertIsNone(policy.pass_v2)
        obs["route"][2, 0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "route.*nonfinite"):
            policy.act(obs)
        self.assertEqual(len(model.calls), 1)
        obs["route"][2, 0, 0] = 0.0
        model.invalid = "nonfinite"
        with self.assertRaisesRegex(ValueError, "nonfinite.*logit"):
            policy.act(obs)
        model.invalid = "shape"
        with self.assertRaisesRegex(ValueError, "Expected planner paths"):
            policy.act(obs)

    def test_checkpoint_uses_evaluated_weights_and_validates_versions(self):
        raw = Brain(dim=8, heads=2, layers=1, decoder_layers=1, modes=3)
        ema = deepcopy(raw)
        with torch.no_grad():
            ema.steps[-1].bias.add_(0.25)
        obs = _zeros(2)
        with _tmpdir() as folder:
            path = Path(folder) / "checkpoint.pt"
            checkpoint = dict(config=dict(raw.config, scene=scene.LEGACY_VERSION), state=raw.state_dict(),
                              ema_state=ema.state_dict(), metrics={"evaluated_weights": "ema"})
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "no lane version"):
                BatchedPolicy(path)
            policy = BatchedPolicy(path, pass_v2=True)
            self.assertEqual(policy.weights, "ema")
            np.testing.assert_array_equal(policy.act(obs), BatchedPolicy(ema).act(obs))
            checkpoint["metrics"]["evaluated_weights"] = "raw"
            checkpoint["config"]["pass_v2"] = False
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "lane metadata"):
                BatchedPolicy(path, pass_v2=True)
            policy = BatchedPolicy(path)
            self.assertEqual(policy.weights, "raw")
            np.testing.assert_array_equal(policy.act(obs), BatchedPolicy(raw).act(obs))
            checkpoint["metrics"]["evaluated_weights"] = "ema"
            checkpoint.pop("ema_state")
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "missing 'ema_state'"):
                BatchedPolicy(path)
            checkpoint["config"]["scene"] = "unsupported"
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "Unsupported planner scene"):
                BatchedPolicy(path)

    @unittest.skipIf(onnx is None, "ONNX and ONNX Runtime are needed for export parity")
    def test_exported_onnx_matches_torch_on_synthetic_observations(self):
        from ado.brain.replay.env import ReplayEnv
        from ado.brain.replay.runner import main

        with _tmpdir() as folder:
            paths, map_file = write_synthetic(folder, seeds=(1, 2), ticks=96)
            pack = MapPack.load(map_file)
            bank = ScenarioBank(Scenario.load(path) for path in paths)
            ids = np.array([0, 1, 0], dtype=np.intp)
            ticks = np.array([21, 27, 32], dtype=np.intp)
            frames = bank.gather(ids, ticks)
            obs = ObservationBuilder(bank, pack, pass_v2=True).pack(ids, ticks, frames.ego, frames.station)
            model = Brain(dim=8, heads=2, layers=1, decoder_layers=1, modes=3).eval()
            path = Path(folder) / "planner.onnx"
            example = tuple(torch.from_numpy(obs[name][:2]) for name in INPUTS)
            torch.onnx.export(model, example, str(path), dynamo=False, opset_version=17,
                              input_names=list(INPUTS), output_names=["paths", "logits"],
                              dynamic_axes={name: {0: "batch"} for name in (*INPUTS, "paths", "logits")})
            graph = onnx.load(str(path))
            onnx.helper.set_model_props(graph, {"scene": scene.VERSION, "pass_v2": "1"})
            onnx.save(graph, str(path))
            torch_policy = BatchedPolicy(model, pass_v2=True)
            expected_paths, expected_modes = torch_policy.select(obs)
            planner = Planner(path, threads=1)
            with patch.object(planner.session, "run", wraps=planner.session.run) as forward:
                policy = BatchedPolicy(planner)
                actual_paths, actual_modes = policy.select(obs)
                self.assertEqual(forward.call_count, 1)
                self.assertEqual(forward.call_args.args[1]["ego"].shape, (3, 3))
            self.assertTrue(policy.pass_v2)
            np.testing.assert_array_equal(actual_modes, expected_modes)
            np.testing.assert_allclose(actual_paths, expected_paths, rtol=2e-5, atol=2e-5)
            with self.assertRaisesRegex(ValueError, "lane metadata"):
                BatchedPolicy(planner, pass_v2=False)

            response = Path(folder) / "response.json"
            response.write_text(json.dumps(dict(version=1, actuator_lag_s=[.25, .4, .1])), encoding="utf-8")
            args = [*(str(scenario) for scenario in paths), "--map", str(map_file), "--policy", str(path),
                    "--seed", "5", "--episodes", "3", "--episode-ticks", "2", "--batch-size", "2"]
            console = StringIO()
            with redirect_stdout(console), patch("ado.brain.replay.env.ReplayEnv", wraps=ReplayEnv) as make_env:
                self.assertEqual(main([*args, "--response", str(response), "--contact-margin", ".125"]), 0)
                self.assertEqual(make_env.call_args.kwargs["response"], str(response))
                self.assertEqual(make_env.call_args.kwargs["margin"], .125)
            summary = json.loads(console.getvalue())
            self.assertEqual(summary["response"], str(response))
            self.assertEqual(summary["contact_margin_m"], .125)
            self.assertEqual(summary["weights"], "onnx")
            self.assertEqual(summary["split"], "eval")
            self.assertTrue(summary["pass_v2"])
            self.assertEqual(len(summary["episodes"]), 3)
            self.assertEqual(summary["finished_episodes"], 4)
            self.assertEqual(summary["env_ticks"], 88)
            self.assertTrue(all(row["ticks"] == 2 for row in summary["episodes"]))
            for row in summary["episodes"]:
                scenario = bank.scenarios[row["scenario_id"]]
                self.assertEqual(row["scenario_seed"], scenario.seed)
                self.assertEqual(row["scenario_source"], "synthetic")
                self.assertEqual(row["scenario_path"], str(scenario.path))

            console = StringIO()
            with redirect_stdout(console):
                self.assertEqual(main(args), 0)
            baseline = json.loads(console.getvalue())
            self.assertEqual(baseline["response"], "ado-ego-response-1")
            self.assertEqual(baseline["contact_margin_m"], 0.0)
            self.assertNotEqual([row["terms"]["progress_m"] for row in summary["episodes"]],
                                [row["terms"]["progress_m"] for row in baseline["episodes"]])


if __name__ == "__main__":
    unittest.main()

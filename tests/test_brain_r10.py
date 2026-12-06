"""Unit tests for the R10-v2 geometric world-model planner and decision-time search (ado.brain.r10).

Uses purely synthetic scenes so no private dataset or pretrained weights are required.
Skipped when PyTorch is not installed (such as in the simulator-only environment).
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    torch = None

try:
    import onnx  # noqa: F401
    import onnxruntime  # noqa: F401
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False


def _synthetic_scene(n=2, seed=0):
    from ado.brain.r10 import model as M

    g = torch.Generator().manual_seed(seed)
    agents = torch.randn(n, M.AGENTS, 11, generator=g) * 10.0
    heading = torch.rand(n, M.AGENTS, generator=g) * 6.283185
    agents[..., 2], agents[..., 3] = torch.cos(heading), torch.sin(heading)
    agents[..., 6:8] = agents[..., 6:8].abs().clamp(0.5, 5.0)
    agents[..., 8:] = 0.0
    agents[..., 8] = 1.0
    route = torch.cumsum(torch.full((n, M.ROUTE_POINTS, 2), 0.0) + torch.tensor([3.0, 0.05]), 1)
    lanes = torch.zeros(n, M.LANES, M.LANE_POINTS, 2)
    for piece in range(4):
        lanes[:, piece, :, 0] = -4.0 + piece * 18.0 + torch.arange(M.LANE_POINTS) * 2.0
    return dict(
        ego=torch.stack([torch.rand(n, generator=g) * 8.0 + 2.0, torch.full((n,), 13.9), torch.ones(n)], 1),
        agents=agents,
        agent_mask=torch.rand(n, M.AGENTS, generator=g) > 0.3,
        lanes=lanes,
        lane_mask=(torch.arange(M.LANES)[None] < 4).expand(n, -1).clone(),
        controls=torch.randn(n, M.CONTROLS, 7, generator=g),
        control_mask=torch.rand(n, M.CONTROLS, generator=g) > 0.5,
        route=route,
    )


def _tiny_config():
    from ado.brain.r10.model import R10v2Config

    return R10v2Config(
        dim=32,
        heads=4,
        layers=2,
        decoder_layers=2,
        judge_layers=1,
        ff_ratio=2,
        pair_dim=16,
    )


@unittest.skipIf(torch is None, "requires PyTorch")
class BrainR10Tests(unittest.TestCase):
    def test_preset_parameter_counts(self):
        from ado.brain.r10.model import R10v2Brain, preset

        expected = {
            "control": 2_027_309,
            "S": 42_021_613,
            "M": 116_506_525,
        }
        for name, want in expected.items():
            with self.subTest(preset=name):
                with torch.device("meta"):
                    brain = R10v2Brain(preset(name))
                total = sum(p.numel() for p in brain.parameters())
                self.assertEqual(total, want)

    def test_judge_path_independence(self):
        from ado.brain.r10.model import INPUTS, R10v2Brain

        torch.manual_seed(0)
        brain = R10v2Brain(_tiny_config()).eval()
        scene = _synthetic_scene(n=2, seed=1)
        args = [scene[k] for k in INPUTS]
        with torch.no_grad():
            memory, pad, pose, kind = brain.scene(*args)
            proposals, _ = brain.propose_scored(memory, pad, scene["ego"][:, 0], pose=pose, kind=kind)
            af = brain.agent_futures(memory, scene["agents"])
            cand_batch = torch.cat([proposals, proposals * 0.5, torch.zeros_like(proposals)], dim=1)
            j_all = brain.judge_paths(memory, pad, pose, kind, cand_batch, agent_future=af)
            j_one = brain.judge_paths(memory, pad, pose, kind, cand_batch[:, 3:4], agent_future=af)
        diff_val = (j_all["value20"][:, 3:4] - j_one["value20"]).abs().max().item()
        diff_ev = (j_all["events"][:, 3:4] - j_one["events"]).abs().max().item()
        self.assertLess(diff_val, 1e-5)
        self.assertLess(diff_ev, 1e-5)

    def test_defensive_split_decay_and_event_temp(self):
        from ado.brain.r10.model import INPUTS, R10v2Brain, ScoreWeights, composite_score
        from ado.brain.r10.search import InCarJudge, InCarPrior, InCarSearch, expand_candidates

        torch.manual_seed(2)
        brain = R10v2Brain(_tiny_config()).eval()
        scene = _synthetic_scene(n=2, seed=3)
        args = [scene[k] for k in INPUTS]
        with torch.no_grad():
            memory, pad, pose, kind = brain.scene(*args)
            proposals, logits = brain.propose_scored(memory, pad, scene["ego"][:, 0], pose=pose, kind=kind)
            af = brain.agent_futures(memory, scene["agents"])
            cands, cand_logp = expand_candidates(
                proposals, logits, scene["ego"][:, 0], scene["route"], variants="full", parents=2, brake=True,
                dec_def=0.0, dec_shift=0.40, dec_aggro=0.80,
            )
            self.assertEqual(cands.shape[0], 2)
            self.assertEqual(cands.shape[2:], (8, 2))
            self.assertGreaterEqual(cands.shape[1], 24)
            self.assertEqual(cand_logp.shape, cands.shape[:2])

            judged = brain.judge_paths(memory, pad, pose, kind, cands, agent_future=af)
            s_t1 = brain.composite_score(cand_logp, judged, ScoreWeights(event_temp=1.0))
            s_t2 = brain.composite_score(cand_logp, judged, ScoreWeights(event_temp=2.5))
            self.assertTrue(torch.isfinite(s_t1).all() and torch.isfinite(s_t2).all())
            self.assertFalse(torch.allclose(s_t1, s_t2))

            args = [scene[k] for k in ("ego", "agents", "agent_mask", "lanes", "lane_mask", "controls", "control_mask", "route")]
            for wrapper in (
                InCarPrior(brain),
                InCarJudge(brain, ScoreWeights(event_temp=2.6)),
                InCarSearch(brain, ScoreWeights(event_temp=2.6), variants="full", brake=True),
            ):
                paths, scores = wrapper(*args)
                self.assertEqual(tuple(paths.shape), (2, 6, 8, 2))
                self.assertEqual(tuple(scores.shape), (2, 6))
                self.assertTrue(torch.isfinite(paths).all() and torch.isfinite(scores).all())

    def test_forward_backward_imitation_and_sim_losses(self):
        from ado.brain.r10.losses import LossConfig, imitation_losses, sim_losses
        from ado.brain.r10.model import INPUTS, R10v2Brain, ScoreWeights
        from ado.brain.r10.practice import PracticeConfig, apply_practice

        torch.manual_seed(4)
        cfg = _tiny_config()
        brain = R10v2Brain(cfg).train()
        lc = LossConfig()
        sw = ScoreWeights()

        scene = _synthetic_scene(n=4, seed=5)
        scene["future"] = torch.cumsum(torch.full((4, 8, 2), 0.0) + torch.tensor([3.0, 0.05]), 1)
        scene["agent_future"] = scene["agents"][..., None, :2] + torch.randn(4, 32, 8, 2) * 0.2
        scene["ego_hist"] = torch.cumsum(torch.full((4, 5, 2), -0.8), 1)
        scene["agent_hist"] = scene["agents"][..., None, :2] - torch.arange(5, 0, -1).view(1, 1, 5, 1) * 0.5
        scene["tags"] = torch.zeros(4, dtype=torch.int32)
        scene["is_sdc"] = torch.ones(4, dtype=torch.bool)
        scene["is_oracle"] = torch.zeros(4, dtype=torch.bool)

        practiced = apply_practice(scene, torch.Generator().manual_seed(7), PracticeConfig(share=0.5))
        self.assertTrue(torch.isfinite(practiced["future"]).all())

        mem_im, pad_im, pose_im, kind_im = brain.scene(*[practiced[k] for k in INPUTS])
        layers_im, logits_im = brain.propose_scored(
            mem_im, pad_im, practiced["ego"][:, 0], pose=pose_im, kind=kind_im, all_layers=True,
        )
        af_im = brain.agent_futures(mem_im, practiced["agents"])
        out_im = dict(layers=layers_im, paths=layers_im[-1], prior=logits_im, agent_future=af_im)
        im_loss, _ = imitation_losses(out_im, practiced, lc)

        sim = _synthetic_scene(n=4, seed=9)
        P = 8
        sim["paths"] = torch.cumsum(torch.rand(4, P, 8, 2) * 2.0, 2)
        ret20 = torch.randn(4, P)
        sim.update(
            ret20=ret20,
            ret40=ret20 * 1.5,
            kind20=(torch.rand(4, P) < 0.2).to(torch.uint8),
            red20=torch.rand(4, P) < 0.1,
            valid20=torch.ones(4, P, dtype=torch.bool),
            valid40=torch.ones(4, P, dtype=torch.bool),
            path_mask=torch.ones(4, P, dtype=torch.bool),
            kind40=torch.zeros(4, P, dtype=torch.uint8),
            red40=torch.zeros(4, P, dtype=torch.bool),
            offroad20=torch.zeros(4, P, dtype=torch.bool),
            offroad40=torch.zeros(4, P, dtype=torch.bool),
            side20=torch.zeros(4, P, dtype=torch.bool),
            q_ticks20=torch.zeros(4, P),
            rear_end20=torch.zeros(4, P),
            progress20=torch.rand(4, P) * 10.0,
            progress40=torch.rand(4, P) * 20.0,
            min_clear20=torch.rand(4, P) * 5.0 + 0.5,
            over_mps20=torch.zeros(4, P),
            free_stand20=torch.zeros(4, P),
            variant=torch.arange(P)[None].expand(4, P).clone(),
            is_oracle=torch.zeros(4, dtype=torch.bool),
        )
        mem_s, pad_s, pose_s, kind_s = brain.scene(*[sim[k] for k in INPUTS])
        prop_s, logits_s = brain.propose_scored(mem_s, pad_s, sim["ego"][:, 0], pose=pose_s, kind=kind_s)
        af_s = brain.agent_futures(mem_s, sim["agents"])
        judged_s = brain.judge_paths(mem_s, pad_s, pose_s, kind_s, sim["paths"], agent_future=af_s)
        out_sim = dict(paths=prop_s, proposals=prop_s, prior=logits_s, judged=judged_s)
        s_loss, _ = sim_losses(out_sim, sim, lc, cfg, sw)

        total = im_loss + s_loss
        self.assertTrue(torch.isfinite(total).item())
        total.backward()
        missing = [name for name, p in brain.named_parameters() if p.requires_grad and p.grad is None]
        self.assertEqual(missing, [])

    @unittest.skipUnless(HAS_ONNX, "requires onnx and onnxruntime")
    def test_onnx_export_and_runtime_planner_contract(self):
        from ado.brain.r10.export import export_onnx
        from ado.brain.r10.model import R10v2Brain, ScoreWeights
        from ado.brain.runtime import Planner

        torch.manual_seed(11)
        cfg = _tiny_config()
        brain = R10v2Brain(cfg).eval()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "search.onnx"
            report = export_onnx(
                brain, cfg.to_dict(), out, mode="search", variants="compact", brake=True,
                weights=ScoreWeights(event_temp=2.6), pass_v2="1", threads=1,
            )
            self.assertTrue(report["parity_ok"])
            planner = Planner(out, threads=1)
            self.assertTrue(planner.pass_v2)
            scene = _synthetic_scene(n=1, seed=12)
            sample = {k: v[0].numpy() for k, v in scene.items()}
            paths, probs = planner.plan(sample)
            self.assertEqual(paths.shape, (6, 8, 2))
            self.assertEqual(probs.shape, (6,))
            self.assertTrue(np.isfinite(paths).all() and np.isfinite(probs).all())
            self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()

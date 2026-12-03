"""Known action sequences, terminal endpoints and worker parity for kept-path examples."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

try:
    import torch
    from ado.brain import scene
    from ado.brain.model import Brain, INPUTS
    from ado.brain.replay import MapPack, ReplayEnv, Scenario, ScenarioBank
    from ado.brain.replay.synthetic import write_synthetic
    from ado.brain.rl.critic_collect import (Window, collect_chunk, _draw_starts, _merge_npz, _prepare_starts,
                                            _reward_at_endpoint, _save_npz)
    from ado.brain.rl.inputs import load_selection
    from ado.brain.rl.reward import RewardConfig
    from ado.brain.rl.workers import WorkerReplayEnv
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None


class ZeroDraws:
    def integers(self, high, size):
        return np.zeros(size, dtype=np.intp)


class ScriptedDriver:
    critic = True

    def forward_with_critic(self, ego, *rest):
        # Paths move with action time even when the same mode is held. Plain top is 0,
        # the combined top at tau=1 is 1, and its unscaled return is 10*t + 3.
        tick = ego[:, 0]
        modes = torch.arange(2).expand(len(ego), 2)
        first = torch.stack((tick[:, None].expand_as(modes), modes), -1).float()
        paths = first[:, :, None, :].expand(-1, -1, 8, -1)
        scores = torch.tensor([[1., 0.]]).expand(len(ego), -1)
        values = torch.zeros(len(ego), 2, 3)
        values[:, :, 0] = 10 * tick[:, None] + 3 * modes
        return paths, scores, values


class ScriptedReplay:
    def __init__(self, endings, warmup, horizon):
        self.endings, self.warmup, self.horizon = endings, warmup, horizon
        self.actions = []

    def reset(self, pairs):
        self.tick = -self.warmup
        self.released = np.ones(len(pairs), bool)
        return self.observe()

    def _obs(self, ticks):
        obs = {k: np.zeros((len(ticks), *scene.ARRAYS[k][0]), bool if k.endswith("_mask") else "f4")
               for k in INPUTS}
        obs["ego"][:, 0] = ticks
        return obs

    def observe(self):
        # New episodes have a conspicuously different observation.
        return self._obs(np.where(self.released, self.tick, 91))

    def terminal_observation(self, result):
        return self._obs(np.full(int(result.done.sum()), self.tick))

    def step(self, paths):
        t = self.tick
        modes = paths[:, 0, 1]
        self.actions.append(paths[:, 0, :].copy())
        n = len(paths)
        event = np.array([kind if t == at else "" for at, kind in self.endings])
        cut = event == "cut"
        done = cut | (t == self.horizon - 1)
        reason = np.where(cut, "out_of_recording", np.where(done, "horizon", ""))
        terms = {key: np.zeros(n) for key in ("offroad", "oncoming", "vehicle_contacts", "cyclist_contacts",
                                              "pedestrian_contacts", "object_contacts")}
        terms.update(progress_m=np.where(cut, 0., t + 1 + 10 * modes), contacts=(event == "contact"),
                     vehicle_contacts=(event == "contact").astype(int), red_lights=(event == "red"),
                     out_of_recording=cut)
        self.released &= ~done
        self.tick += 1
        return SimpleNamespace(terms=terms, warmup=np.full(n, t < 0), done=done, reason=reason,
                               scenario_ids=np.zeros(n, int), ticks=np.full(n, t + 1), ego=np.zeros((n, 5)))


@unittest.skipIf(torch is None, "requires torch")
class AnswerTests(unittest.TestCase):
    def script(self, spec, endings=((-1, ""),), horizon=6, warmup=1, tau=1):
        env = ScriptedReplay(endings, warmup, horizon)
        n = len(endings)
        reward = replace(RewardConfig.load(), episode_ticks=horizon, discount=.5, progress_max_m=100.,
                         vehicle_contact=-10., red_light=-20.)
        arrays, stats = collect_chunk(env, ScriptedDriver(), "cpu", np.zeros((n, 2), int), np.ones(n, bool),
                                      np.array([14]), [np.full(50, np.nan)], reward, spec, ZeroDraws(),
                                      warmup_ticks=warmup, tau=tau)
        self.assertEqual(stats["marked"], stats["kept"] + stats["past_horizon"] + stats["past_cut"])
        return arrays, stats, np.array(env.actions)

    def test_short_uses_current_candidate_and_ignores_warmup(self):
        a, stats, actions = self.script(Window("short", 2, 3, 1, 0, 1, 2), horizon=5)
        np.testing.assert_array_equal(actions[:, 0, :], [[-1, 1], [0, 0], [1, 0], [2, 0], [3, 1], [4, 0]])
        np.testing.assert_array_equal(a["tick"], [0, 1])
        np.testing.assert_array_equal(a["ret"], [1 + .5 * 2, 2 + .5 * 3])
        np.testing.assert_array_equal(a["target"], a["ret"])
        np.testing.assert_array_equal(a["boot"], 0.)
        np.testing.assert_array_equal(a["obs_ego"][:, 0], a["tick"])
        self.assertEqual((stats["focus_past_horizon"], stats["scored_ticks"], stats["replay_slot_ticks"]), (1, 5, 6))

    def test_bootstrap_own_mode_exact_state_and_pre_reset_endpoint(self):
        spec = Window("bootstrap", 2, 5, 1, 0, 1, 2)
        a, _, actions = self.script(spec, horizon=3)
        # At t+2=2 the next executed action is forced to 0; the greedy policy chooses 1.
        np.testing.assert_array_equal(actions[:, 0, 1], [1, 0, 0, 0])
        np.testing.assert_array_equal(a["own_top"], 0)
        np.testing.assert_array_equal(a["driver_top"], 1)
        np.testing.assert_array_equal(a["logit"], [[1., 0.], [1., 0.]])
        np.testing.assert_array_equal(a["boot"], [23., 33.])
        np.testing.assert_array_equal(a["target"], [2 + .25 * 23, 3.5 + .25 * 33])
        # At tau=4 the plain score wins. No tau division is applied to the stored continuation.
        b, _, _ = self.script(spec, horizon=3, tau=4)
        np.testing.assert_array_equal(b["own_top"], 0)
        np.testing.assert_array_equal(b["boot"], [20., 30.])

    def test_fatal_truncation_includes_cost_and_does_not_bootstrap(self):
        spec = Window("bootstrap", 3, 5, 1, 0, 1, 3)
        a, _, _ = self.script(spec, endings=((1, "contact"), (2, "red"), (-1, "")), horizon=4)
        for slot, ret, duration, contact, red in ((0, 1 + .5 * (2-10), 2, True, False),
                                                 (1, 1 + .5 * 2 + .25 * (3-20), 3, False, True)):
            ix = (a["slot"] == slot) & (a["tick"] == 0)
            self.assertEqual(int(ix.sum()), 1)
            self.assertEqual((a["target"][ix].item(), a["duration"][ix].item(), a["boot"][ix].item(),
                              a["contact"][ix].item(), a["red"][ix].item()), (ret, duration, 0., contact, red))
            self.assertTrue(np.all(a["terminal"][a["slot"] == slot]))
            self.assertTrue(np.all(a["tick"][a["slot"] == slot] < duration))

    def test_window_crosses_cut_and_bootstrap_cannot_use_cut_endpoint(self):
        args = dict(endings=((1, "cut"), (-1, "")), horizon=5)
        a, stats, _ = self.script(Window("short", 2, 5, 1, 0, 1, 2), **args)
        # The step that flags loss of coverage gets neutral reward by replay convention.
        np.testing.assert_array_equal(a["ret"][a["slot"] == 0], [1.])
        self.assertEqual(stats["past_cut"], 1)
        b, stats, _ = self.script(Window("bootstrap", 2, 5, 1, 0, 1, 2), **args)
        self.assertFalse(np.any(b["slot"] == 0))
        self.assertEqual(stats["focus_past_cut"], 2)

    def test_empty_horizon_chunk_retains_input_shapes_and_drop_counts(self):
        a, stats, _ = self.script(Window("long", 7, 3, 0, 0, 1, 1), horizon=2)
        self.assertEqual((stats["marked"], stats["kept"], stats["past_horizon"]), (2, 0, 2))
        for name in INPUTS:
            self.assertEqual(a["obs_" + name].shape, (0, *scene.ARRAYS[name][0]))
        self.assertEqual(a["logit"].shape, (0, 2))

    def test_long_handoff_and_fatal_on_late_mark(self):
        a, stats, actions = self.script(Window("long", 5, 3, 0, 0, 1, 1),
                                        endings=((-1, ""), (4, "red")), horizon=6)
        np.testing.assert_array_equal(actions[:, 0, 1], [1, 0, 0, 0, 1, 1, 1])
        np.testing.assert_array_equal(a["tick"][a["slot"] == 0], [0, 1])
        first = (a["slot"] == 0) & (a["tick"] == 0)
        self.assertEqual(a["target"][first].item(), 1 + .5*2 + .25*3 + .125*14 + .0625*15)
        late = (a["slot"] == 1) & (a["tick"] == 2)
        self.assertEqual(a["target"][late].item(), 3 + .5*14 + .25*(15-20))
        self.assertEqual(stats["past_horizon"], 1)

    def test_known_limit_at_reward_endpoint(self):
        env = ScriptedReplay([(-1, "")] * 4, 0, 5)
        env.reset(np.zeros((4, 2)))
        result = env.step(np.zeros((4, 8, 2)))
        result.ego[:, 3] = 10
        result.scenario_ids[:] = np.arange(4)
        result.terms["out_of_recording"][3] = True
        limits = [np.array([100., v]) for v in [18., 36., np.nan, 18.]]
        gain = _reward_at_endpoint(RewardConfig.load(), result, limits, 2.)
        np.testing.assert_array_equal(gain, [1.-2.*4.5, 1., 1., 0.])

    def test_focus_releases_withholding_and_repeatable_mixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, map_path = write_synthetic(tmp, ticks=64)
            first = Scenario.load(paths[0]).valid_starts(5, 2)[0].item()
            second = Scenario.load(paths[1]).valid_starts(5, 2)[0].item()
            starts = Path(tmp) / "starts.json"
            starts.write_text(json.dumps([dict(scenario=paths[1].name, tick=second)]))
            selection = load_selection(tmp, map_path, starts)
            with self.assertRaisesRegex(ValueError, "withheld"):
                selection.load_focus(starts, 1., episode_ticks=5, warmup_ticks=2)
            starts.write_text(json.dumps([dict(scenario=paths[0].name, tick=0)]))
            with self.assertRaisesRegex(ValueError, "legal start"):
                selection.load_focus(starts, 1., episode_ticks=5, warmup_ticks=2)
            starts.write_text(json.dumps([dict(scenario=paths[0].name, tick=first)]))
            focus = selection.load_focus(starts, 1., episode_ticks=5, warmup_ticks=2)
            pool, seeds, _ = _prepare_starts(selection, None, 5, 2)
            np.testing.assert_array_equal(seeds, [13])
            a, focused = _draw_starts(pool, focus, .5, 24, np.random.default_rng(31))
            b, again = _draw_starts(pool, focus, .5, 24, np.random.default_rng(31))
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(focused, again)
            self.assertTrue(focused.any() and (~focused).any())
            np.testing.assert_array_equal(a[focused, 1], first)

    def test_workers_match_local_and_shards_merge(self):
        torch.manual_seed(31)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            paths, map_path = write_synthetic(tmp, ticks=64)
            bank = ScenarioBank(Scenario.load(p) for p in paths)
            reward = replace(RewardConfig.load(), episode_ticks=5)
            options = dict(episode_ticks=5, warmup_ticks=2, pass_v2=True)
            local = ReplayEnv(bank, MapPack.load(map_path), 2, **options)
            brain = Brain(dim=8, heads=2, layers=1, decoder_layers=1, modes=3).eval()
            pairs = np.array([[sid, bank.scenarios[sid].valid_starts(5, 2)[0]] for sid in (0, 1)])
            limits = [s.limit_kmh for s in bank.scenarios]
            def collect(env):
                return collect_chunk(env, brain, "cpu", pairs, np.array([True, False]), np.array([13, 14]),
                                     limits, reward, Window("short", 2, 3, 1, 1, 1, 2), np.random.default_rng(88),
                                     warmup_ticks=2, tau=None)
            a, counts = collect(local)
            with WorkerReplayEnv(paths, map_path, 2, workers=2, **options) as worker:
                b, worker_counts = collect(worker)
            self.assertEqual(counts, worker_counts)
            self.assertGreater(counts["kept"], 0)
            pieces = []
            for i, arrays in enumerate([a, b]):
                p = Path(tmp) / f"chunk-{i}.npz"
                _save_npz(p, arrays, {"chunk": i}, compress=False)
                pieces.append(p)
            merged = Path(tmp) / "merged.npz"
            _merge_npz(merged, pieces, 2 * counts["kept"], {"total": 2 * counts["kept"]})
            with np.load(merged, allow_pickle=False) as combined:
                for k in a:
                    np.testing.assert_array_equal(a[k], b[k], err_msg=k)
                    np.testing.assert_array_equal(combined[k], np.concatenate([a[k], a[k]]), err_msg=k)


if __name__ == "__main__":
    unittest.main()

"""Run the exported planner with onnxruntime. No PyTorch needed where the car drives."""
import os
import numpy as np

from . import scene

INPUTS = ("ego", "agents", "agent_mask", "lanes", "lane_mask", "controls", "control_mask", "route")


class Planner:
    def __init__(self, path, threads=2, providers=None, continuity=None):
        import onnxruntime
        options = onnxruntime.SessionOptions()
        env_threads = os.environ.get("ADO_BRAIN_THREADS")
        options.intra_op_num_threads = int(env_threads) if env_threads else threads
        options.inter_op_num_threads = 1
        if providers is None:
            providers = ["CPUExecutionProvider"]
        elif isinstance(providers, str):
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if providers.lower() == "cuda" else [providers]
        self.session = onnxruntime.InferenceSession(str(path), options, providers=providers)
        ego = next(value for value in self.session.get_inputs() if value.name == "ego")
        self.ego_width = ego.shape[-1]
        if self.ego_width not in (1, scene.ARRAYS["ego"][0][0]):
            raise ValueError(f"planner ego input has unsupported width {self.ego_width!r}")
        metadata = self.session.get_modelmeta().custom_metadata_map
        version = metadata.get("scene")
        if version not in (None, scene.LEGACY_VERSION, scene.VERSION):
            raise ValueError(f"planner was exported for unsupported scene format {version!r}")
        self.pass_v2 = metadata.get("pass_v2") == "1"
        if continuity is None:
            continuity = float(metadata.get("continuity", "0.0") or 0.0)
        self.continuity = float(continuity)
        self._prev_world_plan = None
        self._prev_origin = None

    def reset(self):
        """Clear kinematic temporal continuity memory between independent episodes."""
        self._prev_world_plan = None
        self._prev_origin = None

    def _apply_continuity(self, paths, logits, frame, speed=None):
        """Purely kinematic lateral-only, brake-exempt trajectory continuity (zero inspection of road users).

        Penalizes sudden 100 ms sideways jumps (`|dy|`) from the previous tick's ego-shifted trajectory
        ONLY on candidates that are not braking shorter than the previous plan. Scaled down at low speed
        so green-light and standstill obstacle-pass launches never hesitate.
        """
        if self.continuity <= 0.0 or frame is None:
            return logits
        prev = self._prev_world_plan
        if prev is not None and self._prev_origin is not None:
            # Reset memory if ego jumped discontinuously (new episode / teleport).
            if float(np.hypot(*(frame.origin - self._prev_origin))) > 5.0:
                prev = None
        if prev is not None:
            # Shift previous plan forward by dt=0.1 s (0.2 of a 0.5 s waypoint interval) into current ego frame.
            local = frame.points(prev)                                       # (9, 2): origin + 8 waypoints
            shifted = 0.8 * local[1:5] + 0.2 * local[2:6]                    # (4, 2) covering 0.5..2.0 s ahead
            lat_jump = np.abs(paths[:, :4, 1] - shifted[None, :, 1]).mean(axis=-1)
            lon_jump = np.abs(paths[:, :4, 0] - shifted[None, :, 0]).mean(axis=-1)
            cand_len = np.hypot(paths[:, 3, 0], paths[:, 3, 1])
            prev_len = float(np.hypot(shifted[3, 0], shifted[3, 1]))
            not_braking = (cand_len >= prev_len - 1.5).astype(np.float64)
            speed_scale = 1.0 if speed is None else float(np.clip(speed / 1.5, 0.10, 1.0))
            jump = np.minimum(lat_jump, 1.5) + 0.30 * np.minimum(lon_jump, 2.5)
            logits = logits - (self.continuity * speed_scale) * jump * not_braking
        best = int(np.argmax(logits))
        chosen_local = np.vstack([[0.0, 0.0], paths[best]])
        self._prev_world_plan = frame.world(chosen_local)
        self._prev_origin = frame.origin.copy()
        return logits

    def plan(self, sample):
        """sample: one scene.make_sample() dict. Returns paths (modes, steps, 2) and probabilities (modes,)."""
        feed = {}
        for name in INPUTS:
            value = np.asarray(sample[name])
            if name == "ego":
                value = value[:1] if self.ego_width == 1 else scene.upgrade_ego(value)
            feed[name] = value[None].astype(np.bool_ if name.endswith("mask") else np.float32)
        paths, logits = self.session.run(["paths", "logits"], feed)
        ego_spd = float(np.asarray(sample["ego"])[0]) if "ego" in sample else None
        logits = self._apply_continuity(paths[0], logits[0].astype(np.float64), sample.get("frame"), speed=ego_spd)
        logits = logits - logits.max()
        weights = np.exp(logits)
        return paths[0], weights / weights.sum()

"""Run the exported planner with onnxruntime. No PyTorch needed where the car drives."""
import numpy as np

from . import scene

INPUTS = ("ego", "agents", "agent_mask", "lanes", "lane_mask", "controls", "control_mask", "route")


class Planner:
    def __init__(self, path, threads=2):
        import onnxruntime
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        ego = next(value for value in self.session.get_inputs() if value.name == "ego")
        self.ego_width = ego.shape[-1]
        if self.ego_width not in (1, scene.ARRAYS["ego"][0][0]):
            raise ValueError(f"planner ego input has unsupported width {self.ego_width!r}")
        metadata = self.session.get_modelmeta().custom_metadata_map
        version = metadata.get("scene")
        if version not in (None, scene.LEGACY_VERSION, scene.VERSION):
            raise ValueError(f"planner was exported for unsupported scene format {version!r}")
        self.pass_v2 = metadata.get("pass_v2") == "1"

    def plan(self, sample):
        """sample: one scene.make_sample() dict. Returns paths (modes, steps, 2) and probabilities (modes,)."""
        feed = {}
        for name in INPUTS:
            value = np.asarray(sample[name])
            if name == "ego":
                value = value[:1] if self.ego_width == 1 else scene.upgrade_ego(value)
            feed[name] = value[None].astype(np.bool_ if name.endswith("mask") else np.float32)
        paths, logits = self.session.run(["paths", "logits"], feed)
        logits = logits[0] - logits[0].max()
        weights = np.exp(logits)
        return paths[0], weights / weights.sum()

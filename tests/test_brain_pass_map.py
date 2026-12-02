"""CARLA pass-v2 map preparation and CLI wiring without a running simulator."""
import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from ado.brain import city, scene, sim
from ado.brain.runtime import Planner


def lane(stations, y=0.0, lane_id=-1):
    waypoints = [SimpleNamespace(road_id=1, section_id=0, lane_id=lane_id, lane_type="Driving", s=s,
                                 transform=SimpleNamespace(location=SimpleNamespace(x=s, y=y))) for s in stations]
    for current, next_point in zip(waypoints, waypoints[1:]):
        current.next = Mock(return_value=[next_point])
    waypoints[-1].next = Mock(return_value=[])
    return waypoints


def duplicate_map():
    paths = [lane(range(0, 41, 2), y, index) for index, y in enumerate((0.0, 0.0, 3.5), 1)]
    return SimpleNamespace(name="/Maps/Test", get_topology=lambda: [(path[0], path[-1]) for path in paths])


class PassMap(unittest.TestCase):
    def test_topology_walk_stops_at_endpoint_in_either_direction(self):
        for stations in ((0, 2, 4, 6, 8), (8, 6, 4, 2, 0)):
            with self.subTest(stations=stations):
                points = lane(stations)
                road_map = SimpleNamespace(get_topology=lambda: [(points[0], points[2])])
                legacy = sim.lanes_from_map(road_map)[0][0][:, 0]
                repaired = sim.lanes_from_map(road_map, pass_v2=True)[0][0][:, 0]
                np.testing.assert_array_equal(legacy, [*stations, stations[3], stations[2]])
                np.testing.assert_array_equal(repaired, stations[:3])

    def test_live_reader_and_recording_use_opted_in_map(self):
        road_map = duplicate_map()
        world = SimpleNamespace(get_map=lambda: road_map, get_actors=lambda: SimpleNamespace(filter=lambda name: []))
        ego = SimpleNamespace(bounding_box=SimpleNamespace(location=SimpleNamespace(x=0.0, y=0.0),
                                                          extent=SimpleNamespace(x=2.4)))
        route = [SimpleNamespace(x=0.0, y=0.0), SimpleNamespace(x=90.0, y=0.0)]
        default = sim.SceneReader(world, ego, route)
        repaired = sim.SceneReader(world, ego, route, pass_v2=True)
        legacy_count = len(default.pieces)
        self.assertEqual(legacy_count, 3 * len(scene.lane_pieces({0: sim.lanes_from_map(road_map)[0]})))
        self.assertEqual(len(repaired.pieces), legacy_count // 3 * 2)
        self.assertEqual(set(repaired.pieces[:, 0, 1]), {0.0, -3.5})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scenes.jsonl.gz"
            sim.Recorder(None, default).save(path)
            self.assertNotIn("pass_v2", sim.load_recording(path)[0])
            sim.Recorder(None, repaired).save(path)
            self.assertIs(sim.load_recording(path)[0]["pass_v2"], True)

    def test_city_pack_only_deduplicates_with_pass_v2(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            run = folder / "runs" / "drive"
            run.mkdir(parents=True)
            (run / "grade.json").write_text('{"passed": true}', encoding="utf8")
            header = dict(dt=0.1, offset=[0.0, 0.0], route=[[0.0, 0.0], [90.0, 0.0]], seed=9)
            rows = [dict(ego=[0.5 * i, 0.0, 0.0, 5.0, 0.0], actors=[], lights=[]) for i in range(80)]
            trace = [dict(progress_m=0.5 * i) for i in range(len(rows))]
            for name, items in (("scenes", [header, *rows]), ("trace", trace)):
                with gzip.open(run / f"{name}.jsonl.gz", "wt", encoding="utf8") as stream:
                    stream.writelines(json.dumps(item) + "\n" for item in items)
            xodr = folder / "map.xodr"
            xodr.touch()
            outputs = []
            with patch.dict(sys.modules, carla=SimpleNamespace(Map=Mock(return_value=duplicate_map()))):
                for name, flags in (("legacy", []), ("pass", ["--pass-v2"])):
                    out = folder / name
                    city.pack(["--runs", str(run.parent), "--out", str(out), "--map", str(xodr), *flags])
                    with np.load(out / "train-carla-drive.npz", allow_pickle=False) as data:
                        outputs.append(dict(data))
            legacy, repaired = outputs
            self.assertEqual(legacy.keys(), repaired.keys())
            self.assertTrue((legacy["lane_mask"].sum(axis=1) > repaired["lane_mask"].sum(axis=1)).all())
            for key in legacy.keys() - {"lanes", "lane_mask"}:
                np.testing.assert_array_equal(legacy[key], repaired[key], err_msg=key)

    def test_onnx_metadata_selects_map_packing(self):
        session = Mock()
        session.get_inputs.return_value = [SimpleNamespace(name="ego", shape=["batch", 3])]
        ort = SimpleNamespace(SessionOptions=SimpleNamespace, InferenceSession=Mock(return_value=session))
        with patch.dict(sys.modules, onnxruntime=ort):
            for marker, enabled in (({}, False), ({"pass_v2": "1"}, True)):
                session.get_modelmeta.return_value = SimpleNamespace(custom_metadata_map={"scene": scene.VERSION, **marker})
                self.assertIs(Planner("brain.onnx").pass_v2, enabled)

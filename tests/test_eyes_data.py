"""Recorded drives as training examples: the memory-light way of holding them, and the map's parked vehicles."""
import gzip
import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ado.eyes import bev, data, label, tape


def make_tape(folder, ticks=12):
    """A car standing at the origin; the map holds a parked car 10 m ahead, 3 m to the right (listed twice, as some
    maps do), a parked bicycle behind that no return touches, and a sliver that is no vehicle."""
    random = np.random.default_rng(0)
    static = [["Car", "a", 10.0, 3.0, 0.8, 2.3, 1.0, 0.75, 0.0], ["Car", "a2", 10.2, 3.0, 0.8, 2.3, 1.0, 0.75, 0.0],
              ["Bicycle", "b", -12.0, -4.0, 0.5, 0.9, 0.3, 0.5, 90.0], ["Car", "sliver", 30.0, 0.0, 0.5, 0.2, 0.1, 0.2, 0.0],
              ["Train", "t", 0.0, 40.0, 1.5, 10.0, 1.5, 1.5, 0.0]]
    header = dict(lidars=dict(top=dict(x=0.0, y=0.0, z=2.3, yaw=0.0)), radars=dict(radar=[2.0, 0.0, 0.9, 0.0]), cameras={}, map="Test", dt=0.1,
                  ego=dict(offset=[0.0, 0.0, 0.76], extent=[2.4, 0.9, 0.76]), lights=[], static=static,
                  lamp_states=list(tape.LAMP_STATES))
    writer = tape.Writer(folder, header)
    for tick in range(ticks):
        ground = np.column_stack([random.uniform(-40, 40, 400), random.uniform(-20, 20, 400), np.full(400, -2.3)])
        on_car = np.column_stack([random.uniform(8.5, 11.5, 40), random.uniform(2.4, 3.6, 40), random.uniform(-2.0, -1.2, 40)])
        writer.add(dict(frame=tick, ego=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], actors=[], lights=[]),
                   dict(top=np.vstack([ground, on_car])), dict(radar=np.zeros((0, 4), np.float32)))
    writer.close()
    with gzip.open(Path(folder) / "scenes.jsonl.gz", "wt", encoding="utf8") as stream:
        for row in (dict(map="Test", dt=0.1, offset=[0.0, 0.0], route=[[0.0, 0.0], [50.0, 0.0]]),
                    *(dict(ego=[0.0, 0.0, 0.0, 0.0, 0.0], actors=[], lights=[]) for _ in range(ticks))):
            stream.write(json.dumps(row) + "\n")
    label.label(folder)


class Drives(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kept = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.kept.name) / "900-test"
        cls.folder.mkdir()
        make_tape(cls.folder)

    @classmethod
    def tearDownClass(cls):
        cls.kept.cleanup()

    def test_a_lean_drive_gives_the_same_examples_and_is_cheap_to_hand_on(self):
        full, lean = data.Drive(self.folder), data.Drive(self.folder, lean=True)
        self.assertTrue((self.folder / "cache-top-distance.npy").is_file())
        again = pickle.loads(pickle.dumps(lean))
        self.assertLess(len(pickle.dumps(lean)), len(pickle.dumps(full)) / 3)
        self.assertEqual(list(lean.rows[0]), ["ego"])
        for tick in (0, 5, 11):
            for a, b in zip(data.example(full, tick), data.example(again, tick)):
                np.testing.assert_array_equal(a, b)
        del lean, again                                          # the mapped files must be let go before the folder is

    def test_parked_vehicles_are_listed_as_the_planners_city_reader_lists_them(self):
        drive = data.Drive(self.folder)
        self.assertEqual(len(drive.static), 5)                   # every vehicle-shaped thing of the map, unjudged as before
        self.assertEqual(drive.parked[:, 5].astype(int).tolist(), [0, 2])     # one car (not its twin, not the sliver), one bicycle

    def test_a_touched_parked_car_is_taught_and_an_untouched_bicycle_is_not(self):
        plain, city = data.Drive(self.folder), data.Drive(self.folder, parked=True)
        now, _, _ = city.points(5)
        boxes, care, ids = city.boxes(5, now)
        before = len(plain.boxes(5)[0])
        standing, taught = boxes[before:], care[before:]
        self.assertEqual(len(standing), 2)
        car = standing[standing[:, 7] == 0][0]
        np.testing.assert_allclose(car[:2], [10.0, -3.0], atol=1e-6)          # 3 m to the right is -3 in the planner's frame
        self.assertEqual(taught.tolist(), [True, False])
        self.assertTrue((ids[before:] == -1).all())
        heat = data.example(city, 5)[1]
        row, column, _, _ = bev.cell_of(10.0, -3.0)
        self.assertEqual(heat[0, row, column], 1.0)
        self.assertEqual(data.example(plain, 5)[1].max(), 0.0)   # the same tick teaches nothing when they are left unjudged


if __name__ == "__main__":
    unittest.main()

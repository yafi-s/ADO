"""The drop-in reader of ado.eyes.live, without a simulator: what it returns and that a tick is only seen once."""
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from ado.brain import sim
from ado.eyes import live


class FakeEyes:
    def __init__(self):
        self.calls = 0
        self.detector = SimpleNamespace(lidar="top")
        self.layout = dict(radars={"radar": (2.0, 0.0, 0.9, 0.0)})

    def see(self, ego, pose, sweep, radar=None, pictures=None, reach=100.0):
        self.calls += 1
        self.got = dict(ego=ego, pose=pose, sweep=sweep, radar=radar, pictures=pictures, reach=reach)
        return dict(ego=list(ego), actors=[["vehicle", 1.0, 2.0, 0.0, 0.0, 0.0, 2.4, 1.0, 0.0, 0.0]],
                    lights=[["red", 5.0, 6.0]])


def reader(frame, readings):
    made = object.__new__(live.Reader)
    made.world = SimpleNamespace(get_snapshot=lambda: SimpleNamespace(frame=frame[0]))
    place = SimpleNamespace(location=SimpleNamespace(x=1.0, y=2.0, z=0.1), rotation=SimpleNamespace(pitch=0.0, yaw=90.0, roll=0.0))
    made.ego = SimpleNamespace(get_transform=lambda: place)
    made.rig = SimpleNamespace(read=lambda number: dict(readings, frame=number), collisions=lambda: [(3, "vehicle.x")],
                               close=mock.Mock())
    made.eyes, made.tap = FakeEyes(), None
    made.truth = made.last = made.readings = made._frame = None
    made._own_rig = True
    return made


TRUTH = dict(ego=[1.0, 2.0, 90.0, 3.0, 0.0], actors=[["pedestrian", 9.0, 9.0, 0.0, 0.0, 0.0, 0.2, 0.2, 0.0, 0.0]],
             lights=[["green", 5.0, 6.0]], limit_kmh=30.0)


class LiveReader(unittest.TestCase):
    def test_merged_keeps_what_the_eyes_do_not_report(self):
        row = live.merged(TRUTH, dict(ego=[0], actors=["a"], lights=["l"]))
        self.assertEqual(row, dict(ego=TRUTH["ego"], actors=["a"], lights=["l"], limit_kmh=30.0))
        self.assertEqual(TRUTH["actors"][0][0], "pedestrian")           # the simulator's row is left as it was

    def test_row_is_the_simulators_with_the_eyes_road_users_and_lights(self):
        frame = [7]
        readings = dict(top=np.zeros((5, 4), np.float32), radar=np.zeros((2, 4), np.float32), front=np.zeros((2, 2, 3)))
        made = reader(frame, readings)
        with mock.patch.object(sim.SceneReader, "raw", return_value=dict(TRUTH)):
            row = made.raw()
        self.assertEqual(row["lights"], [["red", 5.0, 6.0]])
        self.assertEqual(row["actors"][0][0], "vehicle")
        self.assertEqual(row["limit_kmh"], 30.0)
        self.assertEqual(made.truth["lights"], [["green", 5.0, 6.0]])
        self.assertEqual(made.eyes.got["pose"], (1.0, 2.0, 0.1, 0.0, 90.0, 0.0))
        self.assertEqual(list(made.eyes.got["radar"]), ["radar"])
        self.assertIsNotNone(made.eyes.got["pictures"])
        self.assertEqual(made.readings["frame"], 7)
        self.assertEqual(made.collisions(), [(3, "vehicle.x")])

    def test_a_tick_is_seen_once_however_often_it_is_asked_for(self):
        frame = [7]
        made = reader(frame, dict(top=np.zeros((5, 4), np.float32), radar=np.zeros((2, 4), np.float32)))
        with mock.patch.object(sim.SceneReader, "raw", return_value=dict(TRUTH)):
            first = made.raw()
            self.assertIs(made.raw(), first)
            self.assertEqual(made.eyes.calls, 1)
            self.assertIsNone(made.eyes.got["pictures"])                # no cameras on the car: no light is looked for
            frame[0] = 8
            made.raw()
        self.assertEqual(made.eyes.calls, 2)

    def test_lights_can_be_taken_from_the_simulator(self):
        made = reader([1], dict(top=np.zeros((5, 4), np.float32), radar=np.zeros((2, 4), np.float32)))
        made.lights_from_truth = True
        with mock.patch.object(sim.SceneReader, "raw", return_value=dict(TRUTH)):
            self.assertEqual(made.raw()["lights"], [["green", 5.0, 6.0]])

    def test_close_takes_only_its_own_sensors_off(self):
        made = reader([1], {})
        made.close()
        made.rig.close.assert_called_once()
        made = reader([1], {})
        made._own_rig = False
        made.close()
        made.rig.close.assert_not_called()


if __name__ == "__main__":
    unittest.main()

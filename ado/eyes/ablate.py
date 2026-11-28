"""Drive the planner on ground truth with one thing taken away that eyes could never give it.

    python -m ado.eyes.ablate --model brain.onnx --seed 341 --out <folder> --port 2488

This is `python -m ado.brain.city student` (camera-free, simulator ground
truth) with the traffic lights cut down to those a camera on the car could
read at that moment: a head within 80 m, turned towards the car and inside a
camera's view (ado.eyes.lights.in_view). The simulator's full list also holds
the state of every other light within 100 m, whichever way it faces.

It separates two questions that a drive on the real eyes mixes: what the eyes
get wrong, and what the planner cannot do without knowledge no sensor has.
Every other argument is passed on to ado.brain.city unchanged.
"""
import argparse
import sys

from ado.brain import city, sim

from . import lights, record


class ReadableLights(sim.SceneReader):
    def __init__(self, world, ego, route, road_map=None, readable=False):
        super().__init__(world, ego, route, road_map)       # the cut is made here, in raw(), whatever `readable` says
        self.table, self.cameras = record.light_table(world), record.rig_layout()["cameras"]

    def raw(self):
        row = super().raw()
        seen = lights.in_view(self.table, row["ego"][0], row["ego"][1], row["ego"][2], self.cameras)
        keep = {(round(x, 3), round(y, 3)) for stops in seen.values() for x, y in stops}
        row["lights"] = [light for light in row["lights"] if (round(light[1], 3), round(light[2], 3)) in keep]
        return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=2488)
    args, rest = parser.parse_known_args(sys.argv[1:] if argv is None else list(argv))
    city.sim.SceneReader = ReadableLights
    return city.main(["student", "--port", str(args.port), *rest])


if __name__ == "__main__":
    raise SystemExit(main())

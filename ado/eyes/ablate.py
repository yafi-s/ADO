"""Drive the planner on ground truth with one thing taken away that eyes could never give it.

    python -m ado.eyes.ablate --model brain.onnx --seed 341 --out <folder> --port 2488

This is `python -m ado.brain.city student --readable-lights` (camera-free,
simulator ground truth) on a port of the eyes' own: the traffic lights are cut
down to those a camera on the car could read at that moment, a head turned
towards the car and inside a camera's view (ado.eyes.lights.in_view). The
simulator's full list also holds the state of every other light within 100 m,
whichever way it faces.

It separates two questions that a drive on the real eyes mixes: what the eyes
get wrong, and what the planner cannot do without knowledge no sensor has.
Every other argument is passed on to ado.brain.city unchanged; add
`--light-hold 2` to keep a light for 2 s after it was last readable, as the
eyes' own light memory does.

The cut used to be made here, in a reader of this module's own. The planner
side now makes the same cut itself with the same function, so this only
passes the request on and cannot fall out of step with the reader again.
"""
import argparse
import sys

from ado.brain import city


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=2488)
    args, rest = parser.parse_known_args(sys.argv[1:] if argv is None else list(argv))
    return city.main(["student", "--readable-lights", "--port", str(args.port), *rest])


if __name__ == "__main__":
    raise SystemExit(main())

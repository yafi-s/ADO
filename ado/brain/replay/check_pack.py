"""Check replay observations against the scalar simulator packer at recorded poses.

This check uses the ego origin's recorded ground-distance anchor for each
tick and the actor and light lists available in the file. World actors are
filtered to detector reach. Both light scopes use their recorded states.
The result covers the recorded pose and that capture scope only. Visibility,
light hold, hidden actors and displaced-pose route tracking are outside it.
"""

import argparse
import sys
from dataclasses import dataclass, field
from numbers import Integral

import numpy as np

from .. import scene, sim
from ..roam import _RouteProgress
from .data import MapPack, Scenario, ScenarioBank
from .observation import ObservationBuilder


TOLERANCE = 1e-4
CHUNK = 32
_KINDS = (None, "vehicle", "pedestrian", "cyclist", "object")
_LIGHTS = (None, "red", "yellow", "green")
_MASKS = frozenset(("agent_mask", "lane_mask", "control_mask"))
_VARIANTS = {"both": ("v1", "v2"), "v1": ("v1",), "v2": ("v2",)}


@dataclass
class PackReport:
    compared: int = 0
    invalid: int = 0
    max_abs: dict = field(default_factory=lambda: dict.fromkeys(scene.ARRAYS, 0.0))
    first_invalid_tick: int | None = None
    first_mismatch_tick: int | None = None

    @property
    def passed(self):
        return self.compared > 0 and self.invalid == 0 and self.first_mismatch_tick is None


def _selected_ticks(tick_ok, every):
    """Sample by usable-tick rank, keeping the first tick and every Nth thereafter."""
    seen = 0
    for start in range(0, len(tick_ok), 4096):
        usable = np.flatnonzero(tick_ok[start:start + 4096])
        selected = usable[(-seen % every)::every] + start
        seen += len(usable)
        for begin in range(0, len(selected), CHUNK):
            yield selected[begin:begin + CHUNK]


def _reference(scenario, tick, progress, mirrored, offset, pieces):
    ego = scenario.ego[tick].tolist()
    kinds = scenario.actor_kind[tick]
    actors = [(_KINDS[kind], *row) for kind, row in zip(
        kinds[kinds > 0], scenario.actors[tick, kinds > 0].tolist())]
    if scenario.scope_actors == "world":
        actors = sim.within_reach(actors, ego)
    states = scenario.light_state[tick]
    lights = [(_LIGHTS[state], *row) for state, row in zip(
        states[states > 0], scenario.lights[tick, states > 0].tolist())]
    raw = dict(ego=ego, actors=actors, lights=lights, posted_limit_kmh=float(scenario.limit_kmh[tick]))
    # Each tick carries an origin anchor. Do not integrate progress across skipped ticks.
    progress.station = float(scenario.station[tick])
    path, origin, centre = progress.planner_path(mirrored, *ego[:3], offset)
    return sim.pack(raw, offset, pieces, path, route_station=max(0.0, centre - origin))


def _validate_batch(batch, size):
    for name, (shape, _) in scene.ARRAYS.items():
        values = batch.get(name)
        dtype = np.bool_ if name in _MASKS else np.floating
        if (not isinstance(values, np.ndarray) or values.shape != (size, *shape)
                or not np.issubdtype(values.dtype, dtype)):
            raise ValueError(f"replay returned an invalid {name} array for {size} ticks")


def _compare_tick(report, expected, actual, tick):
    finite = expected is not None and actual is not None and all(
        np.isfinite(actual[name]).all() and np.isfinite(expected[name]).all()
        for name in scene.ARRAYS
    )
    if not finite:
        report.invalid += 1
        if report.first_invalid_tick is None:
            report.first_invalid_tick = int(tick)
        return
    report.compared += 1
    for name in scene.ARRAYS:
        if name in _MASKS:
            difference = float(not np.array_equal(actual[name], expected[name]))
            mismatch = difference > 0
        else:
            difference = float(np.abs(actual[name].astype(np.float64) - expected[name]).max())
            mismatch = difference > TOLERANCE
        report.max_abs[name] = max(report.max_abs[name], difference)
        if mismatch and report.first_mismatch_tick is None:
            report.first_mismatch_tick = int(tick)


def _packed_rows(builder, scenario, ticks):
    def pack(selected):
        ids = np.zeros(len(selected), dtype=np.intp)
        return builder.pack(ids, selected, scenario.ego[selected], scenario.station[selected])

    try:
        batch = pack(ticks)
    except ValueError:
        # A degenerate path can invalidate a whole batch. Isolate those ticks
        # so the other positions still contribute to the comparison.
        for i in range(len(ticks)):
            try:
                one = pack(ticks[i:i + 1])
            except ValueError:
                yield None
            else:
                _validate_batch(one, 1)
                yield {key: one[key][0] for key in scene.ARRAYS}
    else:
        _validate_batch(batch, len(ticks))
        for row in range(len(ticks)):
            yield {key: batch[key][row] for key in scene.ARRAYS}


def check_pack(scenario, map_pack, *, every=1, variant="both"):
    """Compare fixed-size batches to independent scalar samples, returning reports by lane variant."""
    if isinstance(every, (bool, np.bool_)) or not isinstance(every, Integral) or every < 1:
        raise ValueError("every must be a positive integer")
    if variant not in _VARIANTS:
        raise ValueError("variant must be v1, v2 or both")
    bank = ScenarioBank((scenario,))
    progress = _RouteProgress(scenario.route_xy)
    mirrored = sim.mirror(progress.route.points)
    offset = scenario.ego_offset.tolist()
    reports = {}
    for name in _VARIANTS[variant]:
        pieces = getattr(map_pack, f"pieces_{name}")
        builder = ObservationBuilder(bank, map_pack, pass_v2=name == "v2")
        report = PackReport()
        for ticks in _selected_ticks(scenario.tick_ok, int(every)):
            for tick, actual in zip(ticks, _packed_rows(builder, scenario, ticks)):
                try:
                    expected = _reference(scenario, tick, progress, mirrored, offset, pieces)
                except (IndexError, ValueError):
                    expected = None
                _compare_tick(report, expected, actual, tick)
        reports[name] = report
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenario", help="recorded scenario NPZ")
    parser.add_argument("map", help="matching map NPZ")
    parser.add_argument("--every", type=int, default=1, metavar="N",
                        help="compare every Nth usable tick, starting at the first (default: 1)")
    parser.add_argument("--variant", choices=_VARIANTS, default="both", help="lane piece variant (default: both)")
    args = parser.parse_args(argv)
    if args.every < 1:
        parser.error("--every must be a positive integer")
    try:
        scenario = Scenario.load(args.scenario)
        map_pack = MapPack.load(args.map)
        reports = check_pack(scenario, map_pack, every=args.every, variant=args.variant)
    except (OSError, ValueError) as error:
        print(f"check_pack: {error}", file=sys.stderr)
        return 1

    usable = int(np.count_nonzero(scenario.tick_ok))
    print(f"Recorded ticks={len(scenario)} usable={usable} marked_invalid={len(scenario) - usable} every={args.every}")
    print(f"Actor scope={scenario.scope_actors} light scope={scenario.scope_lights} tolerance={TOLERANCE:g}")
    for name, report in reports.items():
        status = "PASS" if report.passed else "FAIL"
        print(f"{name} {status} compared={report.compared} invalid={report.invalid}")
        if not report.compared:
            print("  No comparable ticks")
        if report.first_invalid_tick is not None:
            print(f"  First invalid tick={report.first_invalid_tick}")
        if report.first_mismatch_tick is not None:
            print(f"  First mismatch tick={report.first_mismatch_tick}")
        for field_name, difference in report.max_abs.items():
            value = f"{difference:.9g}" if report.compared else "n/a"
            exact = " exact" if field_name in _MASKS and report.compared and difference == 0 else ""
            print(f"  {field_name} max_abs={value}{exact}")
    return int(not all(report.passed for report in reports.values()))


if __name__ == "__main__":
    raise SystemExit(main())

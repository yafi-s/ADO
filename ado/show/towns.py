"""Export what the in-car display needs to draw a town: its lanes and buildings, and its signals, lane paint and crossings.

    python -m ado.show towns Town10HD_Opt Eixample [--port 2688]

For each town this starts the simulator without rendering (no camera, no GPU work), loads the town and writes

  web/media/towns/<town>.json            lane centre lines and building boxes   (crosswalk.city_map)
  web/media/map-features/<town>.json     lane directions and paint, signal posts, marked crossings   (crosswalk.map_features)

Both come from the simulator's own road description of the town. Town03's lane file is the one the
published recording carries. `town_file(map)` is where a build finds the lane file of a drive's town.
"""
import argparse
import json

from .paths import ROOT

TOWNS = ROOT / "web/media/towns"
FEATURES = ROOT / "web/media/map-features"
TOWN03_LEGACY = ROOT / "web/media/learned-drive-348/town.json"


def town_file(map_name):
    """The lane file the display draws `map_name` from."""
    path = TOWNS / f"{map_name}.json"
    if path.is_file():
        return path
    if map_name == "Town03_Opt" and TOWN03_LEGACY.is_file():
        return TOWN03_LEGACY
    raise FileNotFoundError(f"No lane file for {map_name}. Make one with: python -m ado.show towns {map_name}")


def export(map_name, port):
    from crosswalk import city_map, map_features
    from crosswalk.runtime import simulator
    with simulator(port, physics_only=True, map_name=map_name) as world:
        geometry = city_map.geometry(world)
        xodr = world.get_map().to_opendrive()
    described = map_features.features(map_name, xodr)
    TOWNS.mkdir(parents=True, exist_ok=True)
    for path, data in ((TOWNS / f"{map_name}.json", geometry), (FEATURES / f"{map_name}.json", described)):
        path.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf8")
    print(f"ADO_SHOW_TOWN {map_name}: {len(geometry['roads'])} lanes, {len(geometry['buildings'])} buildings, "
          f"{len(described['signals'])} signal posts, {len(described['crosswalks'])} crossings", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("towns", nargs="+")
    parser.add_argument("--port", type=int, default=2688)
    args = parser.parse_args(argv)
    for name in args.towns:
        export(name, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

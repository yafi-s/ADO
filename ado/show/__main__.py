"""The learned driver on the in-car display.

    python -m ado.show build <drive folder>     make a finished drive playable
    python -m ado.show serve                    open the display on what has been built
    python -m ado.show capture ...              drive the course again, keeping cameras and lidar (needs the simulator)
    python -m ado.show film <recording>         make a 1080p film of a built recording (Playwright and FFmpeg)
    python -m ado.show roam ...                 a free drive through a town with traffic and hazards, kept the same way
    python -m ado.show towns <town> ...         export a town's roads and signals for the display (simulator without rendering)
"""
import sys
from importlib import import_module

COMMANDS = ("build", "serve", "capture", "roam", "towns", "film")


def main():
    args = sys.argv[1:]
    if not args or args[0] not in COMMANDS:
        print(__doc__)
        return 0 if args and args[0] in ("-h", "--help") else 2
    return import_module(f"ado.show.{args[0]}").main(args[1:])


if __name__ == "__main__":
    raise SystemExit(main())

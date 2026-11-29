"""Make a film a person can just open from a built learned-driver recording.

    py -3.12 -m ado.show film <recording folder> [--out film.mp4] [--fps 30] [--first 0] [--ticks N] [--software]

The film is 1920 x 1080: on top the in-car display's 3D view of the drive (what the networks listed and planned,
on the given map), below it the car's left, front and right cameras as they were recorded. It is drawn from the
recording tick by tick with the display's own scene code (web/film.html), not grabbed from a screen, so it does
not depend on how fast this computer plays the page. Between two ticks the scene is moved smoothly; the cameras
show the picture of the tick.

Needs Playwright with Chromium and FFmpeg. A recording without camera films gets the 3D view alone (1920 x 720).
"""
import argparse
import base64
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path

from . import serve
from .paths import DEFAULT_OUT

STRIP = ("left", "front", "right")
TICKS_PER_SECOND = 10


def ffmpeg_command(folder, target, fps, first, count, cameras):
    """Scene pictures arrive on stdin. The camera films are cut to the same ticks and laid side by side below."""
    command = ["ffmpeg", "-hide_banner", "-v", "error", "-y", "-threads", "4",
               "-f", "image2pipe", "-c:v", "mjpeg", "-framerate", str(fps), "-i", "-"]
    start, length = first / TICKS_PER_SECOND, count / TICKS_PER_SECOND
    for camera in cameras:
        command += ["-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(folder / f"{camera}.mp4")]
    if cameras:
        width = 1920 // len(cameras)
        scaled = "".join(f"[{number + 1}:v]scale={width}:360:flags=lanczos,setsar=1,fps={fps}[c{number}];"
                         for number in range(len(cameras)))
        row = "".join(f"[c{number}]" for number in range(len(cameras)))
        stack = f"{row}hstack=inputs={len(cameras)}[strip];" if len(cameras) > 1 else f"{row}copy[strip];"
        command += ["-filter_complex", f"{scaled}{stack}[0:v][strip]vstack=inputs=2:shortest=1[v]", "-map", "[v]"]
    return command + ["-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                      "-r", str(fps), "-movflags", "+faststart", str(target)]


def film(folder, target, fps=30, first=0, ticks=None, software=False, port=8791, report=print):
    from playwright.sync_api import sync_playwright
    folder = Path(folder)
    if not (folder / "replay.json.gz").is_file():
        raise FileNotFoundError(f"{folder} is not a built recording (no replay.json.gz).")
    if fps % TICKS_PER_SECOND:
        raise ValueError("The film's rate must be a multiple of the recording's 10 ticks a second.")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg is needed to make the film.")
    cameras = [camera for camera in STRIP if (folder / f"{camera}.mp4").is_file()]
    cameras = cameras if len(cameras) == len(STRIP) else [camera for camera in ("front",) if camera in cameras]
    found = serve.recordings([folder])
    server = serve.Server(("127.0.0.1", port), serve.handler(found, [folder]))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    flags = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] if software else \
        ["--use-angle=d3d11", "--enable-gpu", "--ignore-gpu-blocklist"]
    began = time.time()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(args=flags)
            page = browser.new_page(viewport=dict(width=1920, height=720))
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"http://127.0.0.1:{port}/film.html?run={folder.name}")
            try:
                page.wait_for_function("document.title === 'ADO film ready'", timeout=120000)
            except Exception:
                raise RuntimeError(f"The film page did not start: {errors or 'no error reported'}")
            total = page.evaluate("window.film.ticks")
            count = min(ticks or total, total - first)
            if count <= 0:
                raise ValueError(f"The recording has {total} ticks; nothing to film from tick {first}.")
            target = Path(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            encoder = subprocess.Popen(ffmpeg_command(folder, target, fps, first, count, cameras), stdin=subprocess.PIPE)
            steps = fps // TICKS_PER_SECOND
            try:
                for tick in range(first, first + count):
                    # One round trip per tick: all of its in-between pictures at once.
                    shots = page.evaluate("([tick, steps]) => Array.from({length: steps}, (_, step) => "
                                          "window.film.shot(tick, step / steps))", [tick, steps])
                    for shot in shots:
                        encoder.stdin.write(base64.b64decode(shot.split(",", 1)[1]))
                    done = tick - first + 1
                    if done % 500 == 0 or done == count:
                        report(f"ADO_SHOW_FILM {done} of {count} ticks, {time.time() - began:.0f} s", flush=True)
            finally:
                encoder.stdin.close()
                code = encoder.wait()
                browser.close()
            if code or errors:
                raise RuntimeError(f"The film was not finished: ffmpeg exit {code}, page errors {errors}")
    finally:
        server.shutdown()
        server.server_close()
    return dict(film=str(target), ticks=count, fps=fps, cameras=cameras, seconds=round(time.time() - began, 1),
                bytes=target.stat().st_size)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path, help=f"a built recording, e.g. {DEFAULT_OUT}\\<name>")
    parser.add_argument("--out", type=Path, help="default: <recording>\\film.mp4")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--first", type=int, default=0, help="first tick to film")
    parser.add_argument("--ticks", type=int, help="how many ticks to film; default: to the end")
    parser.add_argument("--software", action="store_true", help="draw without the graphics card (slower)")
    parser.add_argument("--port", type=int, default=8791)
    args = parser.parse_args(argv)
    result = film(args.recording, args.out or args.recording / "film.mp4", args.fps, args.first, args.ticks,
                  args.software, args.port)
    print("ADO_SHOW_FILM " + json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

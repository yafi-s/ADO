"""Open the in-car display on recordings of the learned driver.

    python -m ado.show serve [<recording folder> ...] [--port 8760] [--no-browser]

The display's pages come from the repository's `web` folder as they are. The
recordings stay where ado.show.build put them (A:\\ADO-Private-Research\\show
by default): this server lists them first in the display's catalogue and
answers `/media/<name>/...` from their folders. Nothing is copied into the
repository and nothing is reachable from another computer (127.0.0.1 only).
"""
import argparse
import json
import mimetypes
import re
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .paths import DEFAULT_OUT, ROOT

WEB = ROOT / "web"
CATALOGUE = "media/viewer-catalog.json"
VEHICLE = {"meridian.glb": "robotaxi/vehicle/meridian.glb", "meridian-studio.png": "robotaxi/vehicle/meridian-studio.png",
           "waymo-ipace.glb": "waymo-ipace/waymo-ipace.glb", "ipace-studio.png": "waymo-ipace/studio.png"}
TYPES = {".glb": "model/gltf-binary", ".mjs": "text/javascript", ".js": "text/javascript", ".json": "application/json", ".gz": "application/gzip",
         ".mp4": "video/mp4", ".woff2": "font/woff2", ".svg": "image/svg+xml"}


def recordings(folders):
    """{name: folder} of every folder that holds a built recording."""
    found = {}
    for folder in folders:
        folder = Path(folder)
        for item in ([folder] if (folder / "entry.json").is_file() else sorted(folder.glob("*/"))):
            if (item / "entry.json").is_file() and (item / "replay.json.gz").is_file():
                found[item.name] = item
    return found


def catalogue(found):
    """The learned driver's recordings, newest first, ahead of the drives the repository already lists."""
    listed = sorted(found.values(), key=lambda item: (item / "replay.json.gz").stat().st_mtime, reverse=True)
    entries = [json.loads((item / "entry.json").read_text(encoding="utf8")) for item in listed]
    own = WEB / CATALOGUE
    if own.is_file():
        entries += [row for row in json.loads(own.read_text(encoding="utf8")) if row.get("path") not in found]
    return entries


def resolve(path, found):
    """The file a request path stands for, or None. Never leaves `web` or a recording's own folder."""
    parts = [part for part in unquote(path).split("/") if part]
    if any(part in (".", "..") or "\\" in part or ":" in part for part in parts):
        return None
    if len(parts) == 2 and parts[0] == "vehicle-assets":            # the car's 3D model, as crosswalk.viewio serves it
        target = ROOT / "assets" / VEHICLE.get(parts[1], "-")
        return target if target.is_file() else None
    if len(parts) >= 3 and parts[0] == "media" and parts[1] in found:
        base, rest = found[parts[1]], parts[2:]
    else:
        base, rest = WEB, parts or ["index.html"]
    target = base.joinpath(*rest)
    if not target.is_file() and base is not WEB:    # a published recording keeps its notice and licence in web/media
        target = WEB.joinpath(*parts)
    return target if target.is_file() else None


def handler(found, folders=()):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_HEAD(self):
            self.do_GET(body=False)

        def do_GET(self, body=True):
            path = urlsplit(self.path).path
            if path.lstrip("/") == CATALOGUE:
                found.update(recordings(folders))        # a recording built since the server started shows up on reload
                return self.send_bytes(json.dumps(catalogue(found)).encode("utf8"), "application/json", body)
            target = resolve(path, found)
            if target is None:
                return self.send_bytes(b"Not found", "text/plain", body, 404)
            size = target.stat().st_size
            kind = TYPES.get(target.suffix) or mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            first, last, status = 0, size - 1, 200
            wanted = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if wanted and (wanted[1] or wanted[2]):          # the browser seeks in a film by asking for a part of it
                if wanted[1]:
                    first, last = int(wanted[1]), min(int(wanted[2]) if wanted[2] else size - 1, size - 1)
                else:
                    first = max(0, size - int(wanted[2]))
                if first > last:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    return self.end_headers()
                status = 206
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(last - first + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-cache")
            if status == 206:
                self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
            self.end_headers()
            if not body:
                return
            try:
                with target.open("rb") as stream:
                    stream.seek(first)
                    left = last - first + 1
                    while left > 0:
                        block = stream.read(min(1 << 18, left))
                        if not block:
                            break
                        self.wfile.write(block)
                        left -= len(block)
            except (BrokenPipeError, ConnectionError):
                pass                                         # the browser stopped reading, as it does when seeking

        def send_bytes(self, content, kind, body=True, status=200):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            if body:
                self.wfile.write(content)

        def log_message(self, *_args):
            pass

    return Handler


class Server(ThreadingHTTPServer):
    allow_reuse_address = False      # on Windows a second server could otherwise share the port and answer for the first


def start(folders, port=8760):
    found = recordings(folders)
    if not found:
        raise FileNotFoundError(f"No built recording in {[str(folder) for folder in folders]}. "
                                "Run `python -m ado.show build <drive folder>` first.")
    return Server(("127.0.0.1", port), handler(found, folders)), found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="*", type=Path, help=f"default: every recording in {DEFAULT_OUT}, or in web/media where that folder does not exist")
    parser.add_argument("--port", type=int, default=8760)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    try:
        # Without the private folder (an extracted release package) the recording under web/media is what there is.
        server, found = start(args.folders or [DEFAULT_OUT if DEFAULT_OUT.is_dir() else WEB / "media"], args.port)
    except OSError as problem:
        parser.error(f"Port {args.port} is taken, probably by a display server that is already running: open "
                     f"http://127.0.0.1:{args.port} or pass --port. ({problem})")
    first = catalogue(found)[0]["trial_id"]
    url = f"http://127.0.0.1:{server.server_port}/?run={first}"
    print(f"ADO_SHOW_SERVE {url}\nRecordings: {', '.join(found)}\nCtrl+C stops it.", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

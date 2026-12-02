#!/usr/bin/env python3
"""Serves the built page (web/dist, from `npm run build` in web/) on localhost without caching.

The firmware's WebUSB landing page is http://localhost:8010/ when built with NSX_FB_WEBUSB_URL set to it. For page work,
`npm run dev -- --port 8010` in web/ serves the sources with hot reload instead.
"""
import argparse
import functools
import http.server
import sys
from pathlib import Path


class NoStoreHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8010)
    args = ap.parse_args()
    if not 1 <= args.port <= 65535:
        sys.exit("port must be in 1..65535")
    root = Path(__file__).resolve().parent.parent / "web" / "dist"
    if not root.is_dir():
        sys.exit(f"{root} does not exist: run `npm ci && npm run build` in web/ first")
    handler = functools.partial(NoStoreHandler, directory=str(root))
    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    except OSError as error:
        sys.exit(f"cannot listen on port {args.port}: {error}")
    print(f"Viewer: http://localhost:{args.port}/", flush=True)
    with server:
        server.serve_forever()


if __name__ == "__main__":
    main()

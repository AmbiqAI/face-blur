#!/usr/bin/env python3
"""Serves web/ on localhost without caching (the firmware's WebUSB landing page is http://localhost:8010/)."""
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
    root = Path(__file__).resolve().parent.parent / "web"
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

"""Serve mobile/www for development in a desktop browser (http://localhost:8790).

    python mobile/serve.py [--port 8790]

localhost counts as a secure origin, so the camera works. Sets the MIME types
the WebAssembly runtimes need and disables caching.
"""
import argparse
import functools
import http.server
import mimetypes
from pathlib import Path

WWW = Path(__file__).resolve().parent / "www"
for ext, mime in {".wasm": "application/wasm", ".mjs": "text/javascript", ".js": "text/javascript",
                  ".task": "application/octet-stream", ".json": "application/json"}.items():
    mimetypes.add_type(mime, ext)


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        # cross-origin isolation, as in the Android app: lets wllama use several threads
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8790)
    port = ap.parse_args().port
    print(f"Serving {WWW} at http://localhost:{port}/")
    http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=str(WWW))).serve_forever()

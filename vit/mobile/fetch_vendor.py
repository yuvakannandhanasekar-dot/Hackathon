"""Download the two web runtimes the phone app bundles (pinned and integrity-checked).

    python mobile/fetch_vendor.py

* @mediapipe/tasks-vision - MediaPipe Pose Landmarker running in the app's WebView (WebAssembly)
* @wllama/wllama          - llama.cpp in WebAssembly, for the optional on-phone Qwen assistant
* @wllama/wllama-compat   - its build for older WebViews (no JSPI / relaxed SIMD)

Files go to mobile/www/vendor/ (git-ignored). The pose models are copied from
models/ (downloaded by the desktop app on first run, or fetched here).
"""
from __future__ import annotations

import base64
import hashlib
import io
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "www" / "vendor"
MODELS = HERE.parent / "models"

PACKAGES = {
    "mediapipe": {
        "url": "https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-1.3.0.tgz",
        "files": {"package/vision_bundle.mjs": "vision_bundle.mjs",
                  "package/wasm/vision_wasm_internal.js": "wasm/vision_wasm_internal.js",
                  "package/wasm/vision_wasm_internal.wasm": "wasm/vision_wasm_internal.wasm",
                  "package/LICENSE": "LICENSE"},
    },
    "wllama": {
        "url": "https://registry.npmjs.org/@wllama/wllama/-/wllama-4.0.0.tgz",
        "files": {"package/esm/index.js": "index.js", "package/esm/wasm/wllama.wasm": "wasm/wllama.wasm",
                  "package/LICENCE": "LICENSE"},
    },
    # Asyncify build for older Android WebViews without JSPI / relaxed SIMD (otherwise fetched from a CDN)
    "wllama-compat": {
        "url": "https://registry.npmjs.org/@wllama/wllama-compat/-/wllama-compat-4.0.0.tgz",
        "files": {"package/wasm/wllama.wasm": "wasm/wllama.wasm"},
    },
}
POSE_MODELS = {
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                                 "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "pose_landmarker_full.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                                 "pose_landmarker_full/float16/latest/pose_landmarker_full.task",
}


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "movesafe-build"}), timeout=120) as r:
        return r.read()


def integrity(tarball_url: str) -> str:
    """The sha512 integrity string npm publishes for this tarball."""
    import json

    name_ver = tarball_url.split("/-/")[0].replace("https://registry.npmjs.org/", "")
    version = tarball_url.rsplit("-", 1)[1].removesuffix(".tgz")
    meta = json.loads(get(f"https://registry.npmjs.org/{name_ver}/{version}"))
    return meta["dist"]["integrity"]


def main() -> int:
    for name, spec in PACKAGES.items():
        out = VENDOR / name
        if all((out / dst).exists() for dst in spec["files"].values()):
            print(f"{name}: already present")
            continue
        print(f"{name}: downloading {spec['url']}")
        blob = get(spec["url"])
        algo, want = integrity(spec["url"]).split("-", 1)
        got = base64.b64encode(hashlib.new(algo, blob).digest()).decode()
        if got != want:
            print(f"{name}: integrity check FAILED", file=sys.stderr)
            return 1
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
            for src, dst in spec["files"].items():
                data = tar.extractfile(src).read()
                (out / dst).parent.mkdir(parents=True, exist_ok=True)
                (out / dst).write_bytes(data)
        print(f"{name}: ok ({len(blob) // 1024} KB, {algo} verified)")

    model_dir = VENDOR / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    for fname, url in POSE_MODELS.items():
        dst = model_dir / fname
        if dst.exists():
            continue
        if (MODELS / fname).exists():
            shutil.copy2(MODELS / fname, dst)
        else:
            print(f"downloading {fname}")
            dst.write_bytes(get(url))
        print(f"{fname}: {dst.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())

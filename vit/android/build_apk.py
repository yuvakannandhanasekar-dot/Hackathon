"""Build MoveSafe.apk, the standalone phone app, with the Android SDK command-line tools (no Gradle).

    python mobile/fetch_vendor.py     # once: MediaPipe, wllama and the pose models
    python mobile/export_data.py      # engine data from the Python source of truth
    python android/build_apk.py

The APK bundles mobile/www (the whole app: pose tracking, risk engine, coach,
optional on-device Qwen runtime) and serves it from a secure in-app origin.

Needs a JDK (javac, keytool) and an Android SDK with build-tools and a
platform (found via ANDROID_HOME / ANDROID_SDK_ROOT or the default
%LOCALAPPDATA%\\Android\\Sdk). Signs with the standard Android debug key
(~/.android/debug.keystore, created if missing), which is fine for
installing on your own phones. Output: android/dist/MoveSafe.apk
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD, DIST = HERE / "build", HERE / "dist"
VERSION_CODE, VERSION_NAME = 2, "2.0"
MIN_SDK, TARGET_SDK = 24, 35
WIN = os.name == "nt"
WWW = HERE.parent / "mobile" / "www"
# Developer-only files that stay out of the APK.
SKIP = {"tests.html", "data/test_cases.json"}
SKIP_DIRS = {"_test"}
REQUIRED = ["index.html", "data/config.json", "data/texts.json", "data/exercises.json", "data/demo_samples.json",
            "vendor/mediapipe/vision_bundle.mjs", "vendor/mediapipe/wasm/vision_wasm_internal.wasm",
            "vendor/models/pose_landmarker_lite.task", "vendor/models/pose_landmarker_full.task",
            "vendor/wllama/index.js", "vendor/wllama/wasm/wllama.wasm", "vendor/wllama-compat/wasm/wllama.wasm"]


def stage_assets(dest: Path) -> int:
    """Copy the web app into dest/www, leaving out test files. Returns the number of files."""
    missing = [r for r in REQUIRED if not (WWW / r).exists()]
    if missing:
        sys.exit("Missing app files:\n  " + "\n  ".join(missing) +
                 "\nRun: python mobile/fetch_vendor.py && python mobile/export_data.py")
    n = 0
    for src in WWW.rglob("*"):
        rel = src.relative_to(WWW).as_posix()
        if src.is_dir() or rel in SKIP or rel.split("/")[0] in SKIP_DIRS:
            continue
        out = dest / "www" / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out)
        n += 1
    return n


def sdk_dir() -> Path:
    for env in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        if os.environ.get(env) and Path(os.environ[env]).is_dir():
            return Path(os.environ[env])
    default = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "Android" / "Sdk"
    if default.is_dir():
        return default
    for p in (Path.home() / "Library/Android/sdk", Path.home() / "Android/Sdk"):
        if p.is_dir():
            return p
    sys.exit("Android SDK not found. Install Android Studio or set ANDROID_HOME.")


def newest(d: Path, prefix: str = "") -> Path:
    items = sorted((p for p in d.iterdir() if p.name.startswith(prefix)),
                   key=lambda p: [int(x) if x.isdigit() else 0 for x in p.name.replace(prefix, "").split(".")])
    if not items:
        sys.exit(f"Nothing in {d}")
    return items[-1]


def tool(bt: Path, name: str) -> str:
    for ext in ((".exe", ".bat", "") if WIN else ("",)):
        p = bt / (name + ext)
        if p.exists():
            return str(p)
    sys.exit(f"{name} not found in {bt}")


def run(*cmd: str) -> None:
    print(">", " ".join(Path(c).name if i == 0 else c for i, c in enumerate(cmd)))
    subprocess.run(list(cmd), check=True)


def make_icons(res: Path) -> None:
    from PIL import Image, ImageDraw

    for folder, size in (("mdpi", 48), ("hdpi", 72), ("xhdpi", 96), ("xxhdpi", 144), ("xxxhdpi", 192)):
        s = size * 4
        img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((0, 0, s - 1, s - 1), radius=s // 4, fill=(14, 124, 102, 255))
        w = s // 16
        white, amber = (255, 255, 255, 255), (242, 163, 58, 255)

        def P(x, y):
            return (x * s, y * s)
        # squatting figure: head, trunk, thigh, shin, arms
        d.ellipse((*P(0.47, 0.17), *P(0.59, 0.29)), fill=white)
        d.line((P(0.52, 0.32), P(0.42, 0.55)), fill=white, width=w)          # trunk
        d.line((P(0.50, 0.38), P(0.72, 0.46)), fill=white, width=w)          # arms forward
        d.line((P(0.42, 0.55), P(0.64, 0.60)), fill=white, width=w)          # thigh
        d.line((P(0.64, 0.60), P(0.56, 0.80)), fill=white, width=w)          # shin
        d.line((P(0.50, 0.81), P(0.66, 0.81)), fill=white, width=w)          # foot
        for x, y in ((0.42, 0.55), (0.64, 0.60), (0.56, 0.80)):                # joints
            r = 0.035
            d.ellipse((*P(x - r, y - r), *P(x + r, y + r)), fill=amber)
        out = res / f"mipmap-{folder}"
        out.mkdir(parents=True, exist_ok=True)
        img.resize((size, size), Image.LANCZOS).save(out / "ic_launcher.png")


def main() -> None:
    sdk = sdk_dir()
    bt = newest(sdk / "build-tools")
    platform = None
    for api in range(40, MIN_SDK - 1, -1):
        jar = sdk / "platforms" / f"android-{api}" / "android.jar"
        if jar.exists():
            platform = jar
            break
    if platform is None:
        sys.exit("No Android platform found in the SDK.")
    javac = shutil.which("javac") or sys.exit("javac not found: install a JDK 17+")
    keytool = shutil.which("keytool") or sys.exit("keytool not found: install a JDK 17+")
    print(f"SDK {sdk}\nbuild-tools {bt.name}, platform {platform.parent.name}")

    shutil.rmtree(BUILD, ignore_errors=True)
    gen_res, gen_java, classes, dex = BUILD / "res-gen", BUILD / "gen", BUILD / "classes", BUILD / "dex"
    for d in (gen_res, gen_java, classes, dex, DIST):
        d.mkdir(parents=True, exist_ok=True)
    make_icons(gen_res)
    assets = BUILD / "assets"
    print(f"bundled {stage_assets(assets)} app files from {WWW}")

    aapt2 = tool(bt, "aapt2")
    run(aapt2, "compile", "--dir", str(HERE / "res"), "-o", str(BUILD / "res.zip"))
    run(aapt2, "compile", "--dir", str(gen_res), "-o", str(BUILD / "icons.zip"))
    unsigned = BUILD / "unsigned.apk"
    run(aapt2, "link", "-o", str(unsigned), "-I", str(platform), "--manifest", str(HERE / "AndroidManifest.xml"),
        "-A", str(assets), "-0", "wasm", "-0", "task", "--java", str(gen_java), "--auto-add-overlay",
        "--min-sdk-version", str(MIN_SDK), "--target-sdk-version", str(TARGET_SDK),
        "--version-code", str(VERSION_CODE), "--version-name", VERSION_NAME,
        str(BUILD / "res.zip"), str(BUILD / "icons.zip"))

    sources = [str(p) for p in (HERE / "src").rglob("*.java")] + [str(p) for p in gen_java.rglob("*.java")]
    run(javac, "-encoding", "UTF-8", "-source", "11", "-target", "11", "-Xlint:-options", "-nowarn",
        "-classpath", str(platform), "-d", str(classes), *sources)
    run(tool(bt, "d8"), "--release", "--min-api", str(MIN_SDK), "--lib", str(platform), "--output", str(dex),
        *[str(p) for p in classes.rglob("*.class")])

    with zipfile.ZipFile(unsigned, "a", zipfile.ZIP_DEFLATED) as z:
        z.write(dex / "classes.dex", "classes.dex")
    aligned = BUILD / "aligned.apk"
    run(tool(bt, "zipalign"), "-p", "-f", "4", str(unsigned), str(aligned))

    ks = Path.home() / ".android" / "debug.keystore"
    if not ks.exists():
        ks.parent.mkdir(exist_ok=True)
        run(keytool, "-genkeypair", "-keystore", str(ks), "-storepass", "android", "-keypass", "android",
            "-alias", "androiddebugkey", "-keyalg", "RSA", "-keysize", "2048", "-validity", "10000",
            "-dname", "CN=Android Debug,O=Android,C=US")
    apk = DIST / "MoveSafe.apk"
    run(tool(bt, "apksigner"), "sign", "--ks", str(ks), "--ks-pass", "pass:android", "--key-pass", "pass:android",
        "--ks-key-alias", "androiddebugkey", "--out", str(apk), str(aligned))
    run(tool(bt, "apksigner"), "verify", "--print-certs", str(apk))
    print(f"\nBuilt {apk} ({apk.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()

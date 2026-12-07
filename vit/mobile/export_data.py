"""Export the engine's data for the phone app, so Python stays the single source of truth.

    python mobile/export_data.py           # config, texts, exercises, sample clips
    python mobile/export_data.py --tests   # also synthetic clips + Python reports (JS parity tests)

Writes mobile/www/data/*.json. The JavaScript engine reads thresholds, labels,
templates and the exercise library from here instead of copying them by hand.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from agents.base import FLAG_LABELS, MOVEMENT_LABELS, SIDE_LABELS, load_config  # noqa: E402
from agents.capture_quality import BODY, FIXES  # noqa: E402
from agents.coach_explainer import BANNED  # noqa: E402
from agents.exercise_planner import ALWAYS_AVAILABLE, MAINTENANCE  # noqa: E402
from agents.progress_agent import METRIC_LABELS, PAIN_WORDS, PHYSIO  # noqa: E402
from agents.router import EXPERT_LABELS, UNLOCK_HINTS  # noqa: E402
from agents.templates import FLAGS, SIDE, TEXT  # noqa: E402

OUT = HERE / "www" / "data"


def dump(name: str, obj) -> None:
    path = OUT / name
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{name}: {path.stat().st_size // 1024} KB")


def export_tests() -> None:
    import numpy as np

    from agents.pipeline import analyse_sample
    from agents.synth import SAMPLES, make_sample

    cases = []
    for name in SAMPLES:
        raw = make_sample(name)
        res = analyse_sample(raw)
        rep = res.report
        cases.append({
            "name": name, "label": raw["label"], "fps": raw["fps"], "aspect": raw["aspect"],
            "lm": np.round([f["lm"] for f in raw["frames"]], 5).tolist(),
            "expect": {"status": res.status, "movement": rep["movement"], "view": rep["view"],
                       "n_reps": rep["n_reps"], "risk_level": rep["risk_level"], "score": rep["score"],
                       "confidence": rep["confidence"],
                       "flags": sorted(f"{f['id']}:{f['side']}" for f in rep["flags"]),
                       "occasional": sorted(f"{f['id']}:{f['side']}" for f in rep["occasional"]),
                       "weights": rep["weights"], "cadence_spm": rep["cadence_spm"]},
        })
        print(f"  {name}: {rep['risk_level']} {rep['score']} {[f['id'] for f in rep['flags']]}")
    dump("test_cases.json", cases)


DEMOS = ["squat_valgus_front", "squat_faulty_side", "landing_stiff_side", "landing_good_front", "run_overstride_side"]


def export_demos() -> None:
    """A few synthetic clips the app offers as 'Try a sample clip'."""
    import numpy as np

    from agents.synth import make_sample

    out = []
    for name in DEMOS:
        raw = make_sample(name)
        out.append({"name": name, "label": raw["label"], "movement": raw["movement"], "fps": raw["fps"],
                    "aspect": raw["aspect"], "lm": np.round([f["lm"] for f in raw["frames"]], 4).tolist()})
    dump("demo_samples.json", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    dump("config.json", {k: cfg[k] for k in ("pose", "capture_quality", "classifier", "router",
                                              "thresholds", "coordinator")})
    dump("texts.json", {
        "flags": {fid: {lang: list(v) for lang, v in langs.items()} for fid, langs in FLAGS.items()},
        "text": TEXT, "side": SIDE, "flag_labels": FLAG_LABELS, "side_labels": SIDE_LABELS,
        "movement_labels": MOVEMENT_LABELS, "expert_labels": EXPERT_LABELS, "unlock_hints": UNLOCK_HINTS,
        "metric_labels": {k: list(v) for k, v in METRIC_LABELS.items()}, "banned": list(BANNED),
        "pain_words": list(PAIN_WORDS), "physio": PHYSIO, "capture_fixes": FIXES, "body": BODY,
        "maintenance": MAINTENANCE, "always_available": sorted(ALWAYS_AVAILABLE),
    })
    shutil.copy2(ROOT / "data" / "exercises.json", OUT / "exercises.json")
    print("exercises.json copied")
    export_demos()
    if args.tests:
        export_tests()


if __name__ == "__main__":
    main()

"""Export labelled sample landmark files (contract 1, with angles) for the team.

    python samples/export_samples.py            # the 4 blueprint test clips
    python samples/export_samples.py --all      # every synthetic clip

Anyone can build and test an expert, the router or the UI from these files
before the live camera pipeline works (blueprint 4.5).
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from agents.pose_kinematics import PoseKinematicsAgent  # noqa: E402
from agents.synth import SAMPLES, make_sample  # noqa: E402

DEFAULT = ["squat_valgus_front", "landing_stiff_side", "landing_valgus_front", "run_overstride_side"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    names = list(SAMPLES) if ap.parse_args().all else DEFAULT
    for name in names:
        raw = make_sample(name)
        seq = PoseKinematicsAgent.from_contract(raw)
        data = seq.to_contract(include_lm=True)
        data.update(label=raw["label"], movement=raw["movement"], synthetic=True)
        path = HERE / f"{name}.json"
        path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        print(f"{path.name}: {len(data['frames'])} frames, {path.stat().st_size // 1024} KB - {raw['label']}")


if __name__ == "__main__":
    main()

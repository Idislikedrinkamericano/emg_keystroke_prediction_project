"""Choose reproducible nested training subsets from the official course split."""
import argparse
import json
from pathlib import Path
import random

import h5py

from check_baseline_data import check_data, course_sessions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check_data(args.data_root, verify_hdf5=True)
    sessions = course_sessions()
    selection_seed = 1501
    permutation = random.Random(selection_seed).sample(sessions["train"], len(sessions["train"]))
    counts = {}
    for name in sessions["train"]:
        with h5py.File(args.data_root / name, "r") as session:
            counts[name] = len(session["emg2qwerty/timeseries"])
    sampling_hz = 2000
    args.output.mkdir(parents=True, exist_ok=True)
    subsets = {}
    for size in (4, 8, 16):
        # Preserve the course order within each randomly selected subset.
        selected = [name for name in sessions["train"] if name in permutation[:size]]
        subset_name = f"train_{size}_sessions"
        (args.output / f"{subset_name}.json").write_text(json.dumps(selected, indent=2))
        subsets[str(size)] = {
            "sessions": selected,
            "raw_emg_samples": sum(counts[name] for name in selected),
            "duration_minutes": sum(counts[name] for name in selected) / sampling_hz / 60,
        }
    manifest = {
        "subject": "89335547",
        "selection_seed": selection_seed,
        "sample_rate_hz": sampling_hz,
        "subsets": subsets,
        "validation_sessions": sessions["val"],
        "test_sessions": sessions["test"],
    }
    (args.output / "subset_manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

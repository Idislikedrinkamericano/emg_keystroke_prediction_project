"""Check the course single-subject files without changing the dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
SPLIT_FILE = REPO_ROOT / "config/user/single_user.yaml"


def course_sessions() -> dict[str, list[str]]:
    config = yaml.safe_load(SPLIT_FILE.read_text(encoding="utf-8"))
    splits = {}
    seen = set()
    for split in ("train", "val", "test"):
        rows = config["dataset"][split]
        if any(str(row["user"]) != "89335547" for row in rows):
            raise ValueError("The course split must use subject 89335547.")
        names = [row["session"] + ".hdf5" for row in rows]
        for name in names:
            if name in seen:
                raise ValueError(f"Duplicate session across course splits: {name}")
            seen.add(name)
        splits[split] = names
    if {key: len(value) for key, value in splits.items()} != {
        "train": 16, "val": 1, "test": 1
    }:
        raise ValueError("Unexpected course split; expected 16 train / 1 val / 1 test.")
    return splits


def check_data(data_root: Path, verify_hdf5: bool = False) -> dict:
    splits = course_sessions()
    root = data_root.expanduser().resolve()
    missing = [name for names in splits.values() for name in names
               if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} course session file(s) directly under {root}:\n"
            + "\n".join(missing)
            + "\nExtract the single-subject download and point --data-root to the folder containing these files."
        )
    if verify_hdf5:
        import h5py

        for names in splits.values():
            for name in names:
                with h5py.File(root / name, "r") as session:
                    group = session["emg2qwerty"]
                    series = group["timeseries"]
                    fields = series.dtype.fields or {}
                    if len(series) == 0 or not {"emg_left", "emg_right", "time"} <= fields.keys():
                        raise ValueError(f"Invalid EMG timeseries in {name}")
                    for band in ("emg_left", "emg_right"):
                        if fields[band][0].shape != (16,):
                            raise ValueError(f"Expected 16 channels per band in {name}")
                    if not json.loads(group.attrs["keystrokes"]):
                        raise ValueError(f"No ground-truth keystrokes in {name}")
    return {
        "subject": "89335547",
        "data_root": str(root),
        "sessions": {key: len(value) for key, value in splits.items()},
        "hdf5_headers_checked": verify_hdf5,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--verify-hdf5", action="store_true")
    args = parser.parse_args()
    try:
        print(json.dumps(check_data(args.data_root, args.verify_hdf5), indent=2))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Data check failed: {error}\n")


if __name__ == "__main__":
    main()

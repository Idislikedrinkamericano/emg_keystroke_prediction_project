"""Download the 18 publicly shared course HDF5 files directly from UCLA Box."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import urlopen


REPO_ROOT = Path(__file__).resolve().parents[1]
HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"


def download_file(entry: dict, root: Path) -> dict:
    name, file_id = entry["name"], entry["file_id"]
    if Path(name).name != name or not name.endswith(".hdf5") or not file_id.isdigit():
        raise ValueError("Invalid course download manifest entry")
    query = urlencode({"rm": "box_download_shared_file",
                       "shared_name": "3xc4nwpfjfpo6ydjs94t0v2kuq37d5eg",
                       "file_id": "f_" + file_id})
    destination = root / name
    with urlopen("https://ucla.app.box.com/index.php?" + query, timeout=120) as response:
        expected_bytes = int(response.headers["Content-Length"])
        if destination.exists():
            with destination.open("rb") as existing:
                valid = existing.read(8) == HDF5_MAGIC
            if valid and destination.stat().st_size == expected_bytes:
                return {"file": name, "bytes": expected_bytes, "status": "already_downloaded"}
            raise FileExistsError(f"Existing file has unexpected content or size: {destination}")
        partial = destination.with_suffix(".hdf5.part")
        written = 0
        with partial.open("wb") as output:
            while chunk := response.read(4 * 1024 * 1024):
                output.write(chunk)
                written += len(chunk)
        with partial.open("rb") as downloaded:
            valid = downloaded.read(8) == HDF5_MAGIC
        if written != expected_bytes or not valid:
            raise ValueError(f"Incomplete or invalid HDF5 download: {name}")
        partial.rename(destination)
    return {"file": name, "bytes": written, "status": "downloaded"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    files = json.loads((REPO_ROOT / "config/course_data_manifest.json").read_text(encoding="utf-8"))
    if len(files) != 18 or len({row["name"] for row in files}) != 18:
        parser.error("Expected 18 unique course session files")
    root = args.data_root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download_file, entry, root) for entry in files]
        for completed, future in enumerate(as_completed(futures), 1):
            print(json.dumps({"completed": completed, "total": len(files), **future.result()}), flush=True)
    print(f"Download complete in {time.monotonic() - started:.1f} seconds: {root}")


if __name__ == "__main__":
    main()

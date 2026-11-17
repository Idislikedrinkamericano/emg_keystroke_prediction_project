#!/usr/bin/env bash
set -euo pipefail

baseline_repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$baseline_repo_dir"

# Use Ubuntu's Python rather than the newer conda Python in the DLVM image.
baseline_python="${BASELINE_PYTHON:-/usr/bin/python3}"
"$baseline_python" -c 'import sys; print(sys.version); assert (3, 10) <= sys.version_info[:2] < (3, 12), "Use Python 3.10 or 3.11 for the course requirements"'
nvidia-smi

if ! command -v cmake >/dev/null || ! command -v c++ >/dev/null || ! "$baseline_python" -c 'import ensurepip; import sysconfig; from pathlib import Path; assert (Path(sysconfig.get_path("include")) / "Python.h").is_file()' 2>/dev/null; then
  sudo apt-get update
  sudo apt-get install -y build-essential cmake python3-venv python3-dev
fi

"$baseline_python" -m venv .venv
.venv/bin/python -m pip install pip==24.0
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e .
.venv/bin/python -c 'import torch, pytorch_lightning; print("torch", torch.__version__); print("lightning", pytorch_lightning.__version__); print("CUDA", torch.cuda.is_available()); assert torch.cuda.is_available()'

"""Run an EMG sequence model and save reproducibility records."""

from __future__ import annotations

import argparse
import ast
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

from check_baseline_data import REPO_ROOT, check_data, course_sessions


def hydra_path(key: str, path: Path) -> str:
    return key + "=" + json.dumps(path.expanduser().resolve().as_posix())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "train", "evaluate"))
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument(
        "--variant", choices=("tds", "bilstm", "unidirectional", "no_augmentation"),
        default="tds",
    )
    parser.add_argument("--train-sessions-file", type=Path)
    parser.add_argument("--match-full-data-steps", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1501)
    parser.add_argument("--accelerator", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.mode == "evaluate" and args.checkpoint is None:
        parser.error("evaluate requires --checkpoint pointing to the validation-selected model")
    if args.mode != "evaluate" and args.checkpoint is not None:
        parser.error("--checkpoint is only used for final evaluation")
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 1:
        parser.error("epochs, batch-size, and num-workers must be positive")

    if args.resume and args.mode != "train":
        parser.error("--resume is only supported for training")

    split = course_sessions()
    selected = split["train"]
    if args.train_sessions_file is not None:
        try:
            selected = json.loads(args.train_sessions_file.read_text(encoding="utf-8"))
            if (
                not isinstance(selected, list)
                or not selected
                or any(not isinstance(name, str) or name not in split["train"] for name in selected)
                or len(set(selected)) != len(selected)
            ):
                raise ValueError("Expected unique file names from the course train split.")
        except (OSError, ValueError) as error:
            parser.error(str(error))

    run_dir = args.run_dir.expanduser().resolve()
    command = [
        sys.executable, "-m", "emg2qwerty.train",
        "user=single_user", "transforms=log_spectrogram",
        "model=tds_conv_ctc" if args.variant == "tds" else "model=lstm_ctc",
        "decoder=ctc_greedy", f"seed={args.seed}", f"batch_size={args.batch_size}",
        f"num_workers={args.num_workers}", f"trainer.accelerator={args.accelerator}",
        "trainer.devices=1", f"trainer.max_epochs={1 if args.mode == 'smoke' else args.epochs}",
        hydra_path("dataset.root", args.data_root), hydra_path("hydra.run.dir", run_dir),
        "+trainer.enable_progress_bar=False",
    ]
    if args.train_sessions_file is not None:
        train_rows = ",".join(
            "{user:89335547,session:" + json.dumps(Path(name).stem) + "}"
            for name in selected
        )
        command.append("dataset.train=[" + train_rows + "]")

    if args.variant == "unidirectional":
        command.append("module.bidirectional=false")
    if args.variant == "no_augmentation":
        command.extend(["transforms.train=${transforms.val}", "+datamodule.train_window_jitter=false"])
    if args.match_full_data_steps:
        # The full-data BiLSTM performed 120 updates per epoch for 40 epochs.
        command.append("lr_scheduler=reference_epoch_updates")
        if args.mode == "train":
            command.extend([
                "trainer.max_epochs=-1",
                "+trainer.max_steps=4800",
                "+trainer.val_check_interval=120",
                "+trainer.check_val_every_n_epoch=null",
            ])

    if args.mode == "smoke":
        command.extend(["+trainer.limit_train_batches=2", "+trainer.limit_val_batches=2",
                        "+trainer.num_sanity_val_steps=0"])
    if args.mode != "evaluate":
        # The upstream entry point always calls trainer.test after training.
        # Set its batch limit to zero until final evaluation is requested.
        command.append("+trainer.limit_test_batches=0")
    else:
        command.extend(["train=False", hydra_path("checkpoint", args.checkpoint)])

    if args.dry_run:
        print(json.dumps({"mode": args.mode, "command": command,
                          "split_counts": {**{k: len(v) for k, v in split.items()}, "train": len(selected)}}, indent=2))
        return 0

    try:
        data_report = check_data(args.data_root, verify_hdf5=True)
        data_report["sessions"]["train"] = len(selected)
        data_report["train_session_files"] = selected
        if args.checkpoint is not None and not args.checkpoint.expanduser().is_file():
            raise FileNotFoundError(args.checkpoint)
        # Separate output directories prevent a smoke run from becoming a full-run result.
        if args.resume:
            prior_metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
            if prior_metadata["command"][1:] != command[1:]:
                raise ValueError("Cannot resume with a different experiment command")
        run_dir.mkdir(parents=True, exist_ok=args.resume)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    def git_output(*arguments: str) -> str:
        result = subprocess.run(["git", *arguments], cwd=REPO_ROOT,
                                capture_output=True, text=True, encoding="utf-8")
        return result.stdout.strip() if result.returncode == 0 else "unavailable"

    metadata = {
        "mode": args.mode,
        "variant": args.variant,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "git_commit": git_output("rev-parse", "HEAD"),
        "git_dirty": bool(git_output("status", "--porcelain")),
        "upstream_commit": "376923bcb4892d8cddae0ca7cd3d472ae11d93aa",
        "command": command,
        "data": data_report,
        "status": "running",
    }
    metadata_path = run_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with (run_dir / "environment.txt").open("w", encoding="utf-8") as environment:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=environment, check=True)
    started = time.monotonic()
    tail = deque(maxlen=200)
    with (run_dir / "console.log").open("a" if args.resume else "w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=REPO_ROOT, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True,
                                   encoding="utf-8", errors="replace", bufsize=1)
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
            tail.append(line)
        return_code = process.wait()
    metadata.update(exit_code=return_code, duration_seconds=time.monotonic() - started,
                    status="completed" if return_code == 0 else "failed")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if return_code:
        return return_code

    # Upstream prints a final Python dictionary containing its measured metrics.
    output = "".join(tail)
    begin = output.rfind("{'val_metrics':")
    try:
        results = ast.literal_eval(output[begin:]) if begin >= 0 else None
        if not isinstance(results, dict) or "best_checkpoint" not in results:
            raise ValueError("Final result dictionary was not found")
        if args.mode == "evaluate" and not results.get("test_metrics"):
            raise ValueError("Final evaluation did not return test metrics")
    except (ValueError, SyntaxError) as error:
        metadata.update(status="result_export_failed", result_export_error=str(error))
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"Training exited successfully, but result export failed; inspect {run_dir / 'console.log'}.", file=sys.stderr)
        return 1
    results.update(mode=args.mode, seed=args.seed,
                   is_performance_result=args.mode != "smoke")
    (run_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved measured results to {run_dir / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

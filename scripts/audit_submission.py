"""Audit archived results without changing original metrics or running training.

Run from any directory with Python 3.10+. No third-party dependencies required.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main():
    checks = []
    manifests = []
    for folder in ("member3_data_efficiency_seed1501_40ep", "member3_matched_steps_seed1501_4800steps"):
        manifest = json.loads((RESULTS / folder / "subsets/subset_manifest.json").read_text())
        subsets = manifest["subsets"]
        heldout = set(manifest["validation_sessions"] + manifest["test_sessions"])
        for size in (4, 8, 16):
            sessions = subsets[str(size)]["sessions"]
            assert len(sessions) == len(set(sessions)) == size
            assert not set(sessions) & heldout
        assert set(subsets["4"]["sessions"]) <= set(subsets["8"]["sessions"]) <= set(subsets["16"]["sessions"])
        manifests.append(manifest)
        checks.append(f"{folder}: nested subsets, correct sizes, no held-out overlap")
    assert manifests[0] == manifests[1], "Protocols use different subset manifests"
    checks.append("Fixed-epoch and matched-update protocols use identical manifests")

    rows = []
    for path in sorted(RESULTS.glob("**/results.json")):
        if "evaluation" not in path.parts:
            continue
        result = json.loads(path.read_text())
        for split in ("val", "test"):
            for metrics in result.get(f"{split}_metrics", []):
                raw = lambda metric: metrics[f"{split}/{metric}"]
                assert abs(raw("CER") - raw("SER") - raw("IER") - raw("DER")) < 1e-4
                # Original code computes editops(prediction, reference).
                rows.append({"source": str(path.relative_to(ROOT)), "split": split,
                             "cer_percent": raw("CER"), "substitution_percent": raw("SER"),
                             "insertion_percent": raw("DER"), "deletion_percent": raw("IER")})
    assert rows, "No independent evaluation records found"
    checks.append(f"{len(rows)} evaluation split records: CER equals error-component sum")
    by_source = {(row["source"], row["split"]): row for row in rows}
    for folder in ("member3_data_efficiency_seed1501_40ep", "member3_matched_steps_seed1501_4800steps"):
        for summary in json.loads((RESULTS / folder / "summary.json").read_text()):
            if summary["train_sessions"] == 16:
                candidates = list((RESULTS / "bilstm/evaluation").glob("*/results.json"))
                assert len(candidates) == 1
                source = str(candidates[0].relative_to(ROOT))
            else:
                source = str((Path("results") / folder / summary["provenance"]).as_posix())
            for split in ("val", "test"):
                key = "validation_cer_percent" if split == "val" else "test_cer_percent"
                assert abs(summary[key] - by_source[(source, split)]["cer_percent"]) < 1e-5
    checks.append("BiLSTM data-efficiency summaries agree with original evaluation records")
    with (RESULTS / "tds_matched_steps_seed1501_4800steps/summary.csv").open() as stream:
        for summary in csv.DictReader(stream):
            size = int(summary["train_sessions"])
            source = ("results/tds_89335547_seed1501_40ep/evaluation/results.json" if size == 16 else
                      f"results/tds_matched_steps_seed1501_4800steps/train_{size}_sessions/evaluation/results.json")
            assert abs(float(summary["tds_test_cer_percent"]) - by_source[(source, "test")]["cer_percent"]) < 1e-5
    checks.append("TDS data-efficiency summary agrees with original evaluation records")
    output = RESULTS / "submission_audit"
    output.mkdir(exist_ok=True)
    with (output / "reference_to_prediction_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "audit.json").write_text(json.dumps({
        "checks_passed": checks,
        "scope": "Archived-result consistency audit; not independent dataset/checkpoint re-evaluation.",
        "checkpoint_files_in_package": len(list(ROOT.rglob("*.ckpt"))),
        "metric_convention": "Reference to prediction: insertion=raw DER, deletion=raw IER.",
    }, indent=2) + "\n")
    print("\n".join("PASS: " + check for check in checks))


if __name__ == "__main__":
    main()

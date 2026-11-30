"""Summarize only existing Dongseop core and ablation test results."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev


def rows_at(path):
    if not path.is_file():
        return None
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_result(results_dir, row):
    path = results_dir / row["run_id"] / "test.csv"
    rows = rows_at(path)
    if rows is None:
        return None
    if len(rows) != 1 or rows[0]["run_id"] != row["run_id"]:
        raise ValueError(f"Invalid test result: {path}")
    for key in ("model", "ratio", "seed", "lr", "epochs"):
        if str(rows[0][key]) != str(row[key]):
            raise ValueError(f"Test result mismatch for {row['run_id']}: {key}")
    return float(rows[0]["error_pct"])


def expected_reference(row):
    return f"core_{row['model']}_r{row['ratio']}_s{row['seed']}_lr{float(row['lr']):g}"


def report(results_dir):
    core = rows_at(results_dir / "core_plan.csv")
    ablation = rows_at(results_dir / "ablation_plan.csv")
    missing = []
    issues = []
    values = {}
    summary = {}
    for phase, rows in (("core", core), ("ablation", ablation)):
        if rows is None:
            missing.append(f"{phase}_plan.csv")
            continue
        owned = [row for row in rows if row["owner"] == "동섭"]
        expected_count = (6 * len({row["ratio"] for row in rows})
                          if phase == "core" else 6)
        if len(owned) != expected_count:
            issues.append(f"{phase}: expected {expected_count} owned rows, found {len(owned)}")
        for row in owned:
            run_id = row["run_id"]
            if phase == "ablation":
                label = run_id.split("_")[1]
                expected_stages = ["3"] if label == "s3" else ["2", "3"] if label == "s23" else None
                if expected_stages is None:
                    issues.append(f"Unexpected owned ablation: {run_id}")
                else:
                    argv = json.loads(row["argv"])
                    actual_stages = argv[argv.index("--stages") + 1:] if "--stages" in argv else []
                    if actual_stages != expected_stages:
                        issues.append(f"Stage mismatch: {run_id}")
                if row.get("reference") != expected_reference(row):
                    issues.append(f"Reference mismatch: {run_id}")
            error = test_result(results_dir, row)
            if error is None:
                missing.append(f"{run_id}/test.csv")
            else:
                values[run_id] = error
    if core is not None:
        for model in ("B0", "B0+"):
            for ratio in (100, 25, 10):
                group = [row for row in core if row["owner"] == "동섭" and
                         row["model"] == model and int(row["ratio"]) == ratio]
                errors = [values[row["run_id"]] for row in group if row["run_id"] in values]
                summary[f"{model}_r{ratio}"] = {
                    "n": len(errors), "error_pct_by_seed": {
                        row["seed"]: values[row["run_id"]] for row in group if row["run_id"] in values},
                    "mean_error_pct": mean(errors) if len(errors) == 3 else None,
                    "sample_sd_pct": stdev(errors) if len(errors) == 3 else None,
                }
    ablation_pairs = []
    ablation_summary = {}
    if ablation is not None:
        for label in ("s3", "s23"):
            group = [row for row in ablation if row["owner"] == "동섭" and
                     row["run_id"].startswith(f"abl_{label}_")]
            errors = [values[row["run_id"]] for row in group if row["run_id"] in values]
            ablation_summary[label] = {
                "n": len(errors), "error_pct_by_seed": {
                    row["seed"]: values[row["run_id"]] for row in group if row["run_id"] in values},
                "mean_error_pct": mean(errors) if len(errors) == 3 else None,
                "sample_sd_pct": stdev(errors) if len(errors) == 3 else None,
            }
        for row in ablation:
            if row["owner"] != "동섭" or row["run_id"] not in values:
                continue
            reference = row.get("reference")
            if reference in values:
                ablation_pairs.append({"run_id": row["run_id"], "reference": reference,
                                       "ablation_error_pct": values[row["run_id"]],
                                       "reference_error_pct": values[reference],
                                       "difference_pp": values[row["run_id"]] - values[reference]})
            else:
                missing.append(f"{reference}/test.csv (ablation reference)")
    b0 = summary.get("B0_r100", {})
    public = {"published_error_pct": 8.75,
              "our_mean_error_pct": b0.get("mean_error_pct"),
              "difference_pp": (b0["mean_error_pct"] - 8.75
                                if b0.get("mean_error_pct") is not None else None),
              "caveat": "He et al. used CIFAR-10 and ResNet-20 Option A, but 64k iterations, step LR, weight decay 0.0001, and per-pixel mean subtraction; our 100 epochs, cosine LR, weight decay 0.0005, channel normalization, and validation-selected checkpoint differ. The published 8.75% is one table entry, not our three-seed mean."}
    comparison = [dict(model=model, ratio=10, **summary.get(f"{model}_r10", {}))
                  for model in ("B0", "B0+")]
    comparison += [dict(model=label, ratio=10, **ablation_summary.get(label, {}))
                   for label in ("s3", "s23")]
    return {"core_summary": summary, "ablation_summary": ablation_summary,
            "comparison_10pct": comparison, "ablation_pairs": ablation_pairs,
            "b0_public_comparison": public, "missing": sorted(set(missing)),
            "issues": issues}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    results = args.results_dir.resolve()
    output = results / "ds06_report.json"
    result = report(results)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(output)
    print(f"missing={len(result['missing'])}, issues={len(result['issues'])}")

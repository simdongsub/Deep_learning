"""Run Dongseop's manifest rows on Colab without repeating completed training."""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path


MANIFESTS = {"tune": "tune_plan.csv", "core": "core_plan.csv",
             "ablation": "ablation_plan.csv"}


def selected(row, phase):
    if row["owner"] != "동섭":
        return False
    if phase == "ablation":
        return row["run_id"].startswith(("abl_s3_", "abl_s23_"))
    return row["model"] in ("B0", "B0+")


def read_manifest(path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if len({row["run_id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate run IDs in {path}")
    return rows


def save_manifest(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def inspect_run(row, results_dir, checkpoints_dir, expected_commit=None):
    run_id = row["run_id"]
    out = results_dir / run_id
    checkpoint = checkpoints_dir / run_id / "last.pt"
    settings_path = out / "settings.json"
    history_path = out / "history.csv"
    present = [path.exists() for path in (settings_path, history_path, checkpoint)]
    if not any(present):
        return "new", 0.0
    if not all(present):
        raise ValueError(f"Incomplete artifacts for {run_id}; inspect before retrying")
    with settings_path.open(encoding="utf-8") as file:
        settings = json.load(file)
    for key in ("run_id", "model", "ratio", "seed", "lr", "epochs"):
        if str(settings[key]) != str(row[key]):
            raise ValueError(f"Settings mismatch for {run_id}: {key}")
    if expected_commit and settings.get("commit") != expected_commit:
        raise ValueError(f"Commit mismatch for {run_id}")
    with history_path.open(newline="", encoding="utf-8") as file:
        history = list(csv.DictReader(file))
    if [int(item["epoch"]) for item in history] != list(range(1, len(history) + 1)):
        raise ValueError(f"Non-contiguous history for {run_id}")
    if len(history) > int(row["epochs"]):
        raise ValueError(f"Too many epochs for {run_id}")
    seconds = sum(float(item["seconds"]) for item in history)
    return ("complete" if len(history) == int(row["epochs"]) else "resume"), seconds


def stream(command, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n$ " + " ".join(map(str, command)) + "\n")
        log.flush()
        process = subprocess.Popen(command, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=MANIFESTS)
    parser.add_argument("action", choices=("train", "evaluate", "audit"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="cuda")
    parser.add_argument("--commit", help="Expected fixed source commit SHA")
    parser.add_argument("--run-id", action="append", help="Limit to one or more owned IDs")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()
    if args.phase == "tune" and args.action == "evaluate":
        parser.error("Final test evaluation is only for core and ablation rows")
    if args.commit:
        try:
            source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                    text=True, stderr=subprocess.DEVNULL).strip()
            dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=normal"],
                                            text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            source_commit = os.environ.get("TRACK_A_ARCHIVE_COMMIT")
            dirty = ""
        if source_commit != args.commit:
            parser.error("Current source commit does not match --commit")
        if dirty:
            parser.error("Source tree has uncommitted changes; use a fixed clean commit")
    results_dir = args.results_dir.resolve()
    checkpoints_dir = args.checkpoints_dir.resolve()
    manifest = results_dir / MANIFESTS[args.phase]
    rows = read_manifest(manifest)
    owned = [row for row in rows if selected(row, args.phase)]
    if args.run_id:
        unknown = set(args.run_id) - {row["run_id"] for row in owned}
        if unknown:
            parser.error(f"Unknown or unowned run IDs: {sorted(unknown)}")
        owned = [row for row in owned if row["run_id"] in args.run_id]
    if not owned:
        raise ValueError("No Dongseop rows in the manifest; check owner mapping")
    failures = []
    counts = {"new": 0, "resume": 0, "complete": 0, "evaluated": 0}
    for row in owned:
        run_id = row["run_id"]
        started = None
        try:
            state, training_seconds = inspect_run(row, results_dir, checkpoints_dir, args.commit)
            counts[state] += 1
            row["actual_seconds"] = f"{training_seconds:.3f}" if training_seconds else ""
            if args.action == "audit":
                print(f"{run_id}: {state}")
                continue
            if args.action == "evaluate":
                if state != "complete":
                    raise ValueError(f"Training is {state}; final test requires 100 epochs")
                test_csv = results_dir / run_id / "test.csv"
                if test_csv.exists():
                    with test_csv.open(newline="", encoding="utf-8") as file:
                        tests = list(csv.DictReader(file))
                    if len(tests) != 1 or tests[0].get("run_id") != run_id:
                        raise ValueError(f"Invalid existing test.csv: {test_csv}")
                    if row["model"] == "F4" and not (results_dir / run_id / "gates.csv").exists():
                        raise ValueError(f"F4 gates.csv missing for evaluated run: {run_id}")
                    row["status"] = "evaluated"
                    counts["evaluated"] += 1
                    print(f"{run_id}: existing test.csv, skipped")
                    save_manifest(manifest, rows)
                    continue
                command = [sys.executable, "evaluate.py", checkpoints_dir / run_id / "last.pt",
                           "--results-dir", results_dir, "--device", args.device, "--flops"]
                if args.data_dir:
                    command.extend(("--data-dir", args.data_dir.resolve()))
            else:
                if state == "complete":
                    row["status"] = "trained"
                    print(f"{run_id}: 100 epochs complete, skipped")
                    save_manifest(manifest, rows)
                    continue
                if args.phase == "core" and int(row["seed"]) == 0 and state == "new":
                    raise ValueError(f"Selected seed-0 tuning checkpoint missing: {run_id}")
                command = [sys.executable, "experiments.py", "run", "--output", manifest,
                           "--run-id", run_id, "--device", args.device]
                if args.data_dir:
                    command.extend(("--data-dir", args.data_dir.resolve()))
                if state == "resume":
                    command.append("--resume")
                row["status"] = "running"
                save_manifest(manifest, rows)
            started = time.perf_counter()
            stream(command, results_dir / "runner_logs" / f"{run_id}.log")
            row["wall_seconds"] = f"{float(row.get('wall_seconds') or 0) + time.perf_counter() - started:.3f}"
            started = None
            if args.action == "train":
                final_state, seconds = inspect_run(row, results_dir, checkpoints_dir, args.commit)
                if final_state != "complete":
                    raise ValueError(f"Run stopped with state {final_state}: {run_id}")
                row["actual_seconds"] = f"{seconds:.3f}"
                row["status"] = "trained"
            else:
                row["status"] = "evaluated"
                counts["evaluated"] += 1
            row["error_log"] = ""
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
            if started is not None:
                row["wall_seconds"] = f"{float(row.get('wall_seconds') or 0) + time.perf_counter() - started:.3f}"
            row["status"] = "interrupted"
            row["error_log"] = str(results_dir / "runner_logs" / f"{run_id}.log")
            Path(row["error_log"]).parent.mkdir(parents=True, exist_ok=True)
            with Path(row["error_log"]).open("a", encoding="utf-8") as log:
                log.write(f"\nERROR: {error}\n")
            print(f"{run_id}: ERROR {error}", file=sys.stderr)
            failures.append(run_id)
            if not args.continue_on_error:
                save_manifest(manifest, rows)
                break
        save_manifest(manifest, rows)
    print(json.dumps({"selected": len(owned), "states": counts, "failures": failures}, ensure_ascii=False))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

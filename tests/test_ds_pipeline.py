import csv
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from ds_pipeline import inspect_run, main, selected
from ds_report import report


def csv_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class PipelineTests(unittest.TestCase):
    def test_owned_rows_and_resume_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = dict(run_id="core_B0_r10_s1_lr0.1", model="B0", ratio="10",
                       seed="1", lr="0.1", epochs="100", owner="동섭")
            self.assertTrue(selected(row, "core"))
            self.assertEqual(inspect_run(row, root / "results", root / "checkpoints"),
                             ("new", 0.0))
            out = root / "results" / row["run_id"]
            out.mkdir(parents=True)
            (out / "settings.json").write_text(json.dumps(row | {"commit": "sha"}))
            csv_rows(out / "history.csv", [{"epoch": 1, "seconds": 2.5}])
            checkpoint = root / "checkpoints" / row["run_id"] / "last.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"placeholder for presence check")
            self.assertEqual(inspect_run(row, root / "results", root / "checkpoints", "sha"),
                             ("resume", 2.5))
            with self.assertRaisesRegex(ValueError, "Commit mismatch"):
                inspect_run(row, root / "results", root / "checkpoints", "other")

    def test_report_lists_missing_without_inventing_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory)
            row = dict(run_id="core_B0_r100_s0_lr0.1", model="B0", ratio="100",
                       seed="0", lr="0.1", epochs="100", owner="동섭")
            csv_rows(results / "core_plan.csv", [row])
            result = report(results)
            self.assertIn("core_B0_r100_s0_lr0.1/test.csv", result["missing"])
            self.assertIsNone(result["core_summary"]["B0_r100"]["mean_error_pct"])
            self.assertIsNone(result["b0_public_comparison"]["difference_pp"])

    def test_completed_run_is_skipped_without_launching_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "results"
            checkpoints = root / "checkpoints"
            row = dict(run_id="core_B0_r10_s1_lr0.1", model="B0", ratio="10",
                       seed="1", lr="0.1", epochs="100", owner="동섭",
                       status="planned", actual_seconds="", result_path="", argv="[]")
            csv_rows(results / "core_plan.csv", [row])
            out = results / row["run_id"]
            out.mkdir()
            (out / "settings.json").write_text(json.dumps(row))
            csv_rows(out / "history.csv", [dict(epoch=i, seconds=1) for i in range(1, 101)])
            checkpoint = checkpoints / row["run_id"] / "last.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint presence")
            argv = ["ds_pipeline.py", "core", "train", "--results-dir", str(results),
                    "--checkpoints-dir", str(checkpoints)]
            with patch("sys.argv", argv), patch("ds_pipeline.stream") as stream, redirect_stdout(StringIO()):
                main()
            stream.assert_not_called()
            self.assertEqual(rows_at_for_test(results / "core_plan.csv")[0]["status"], "trained")


def rows_at_for_test(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


if __name__ == "__main__":
    unittest.main()

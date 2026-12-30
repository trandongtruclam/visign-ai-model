"""Who may release what: gate thresholds, rehearsals and rollback."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from mlops.gate import THRESHOLDS, evaluate_gate
from mlops.pipeline import build_parser
from mlops.registry import load_registry, promote, record_digest, register_candidate

ROOT = Path(__file__).resolve().parents[1]


def write_candidate(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "metadata.json").write_text(json.dumps({"metrics": {"macro_f1_supported": 0.05}}), encoding="utf-8")
    (path / "gate_report.json").write_text(json.dumps({"passed": True}), encoding="utf-8")
    return path


class ThresholdTests(unittest.TestCase):
    def test_a_build_cannot_lower_the_threshold(self) -> None:
        self.assertGreater(THRESHOLDS["min_macro_f1"], 0)
        self.assertNotIn("min_macro_f1", vars(build_parser().parse_args(["run"])))

    def test_rehearsal_records_a_low_score_without_enforcing_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            candidate = write_candidate(Path(tmp) / "candidate")
            self.assertIn("macro_f1", evaluate_gate(candidate, min_macro_f1=0.4)["failed_required"])
            report = evaluate_gate(candidate, min_macro_f1=0.4, rehearsal=True)
            self.assertNotIn("macro_f1", report["failed_required"])
            self.assertIn("load", report["failed_required"])  # everything else still counts
            self.assertTrue(report["rehearsal"])
            self.assertFalse(next(c for c in report["checks"] if c["name"] == "macro_f1")["passed"])


class RollbackPlanTests(unittest.TestCase):
    def test_rollback_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, shared = Path(tmp) / "registry", Path(tmp) / "shared"
            shared.mkdir()
            for version in ("one", "two"):
                register_candidate(root, version, write_candidate(Path(tmp) / version), "Pending", "gate passed")
                promote(root, version, "Approved", "release")

            def plan(*args):
                command = [sys.executable, "ci/rollback_plan.py", str(root), *args]
                return subprocess.run(command, cwd=ROOT, capture_output=True, text=True)

            self.assertIn("approved: two", plan().stdout)
            self.assertNotEqual(plan("one", "bad release", str(shared)).returncode, 0)  # no image digest
            record_digest(root, "one", "sha256:abc")
            self.assertNotEqual(plan("one", " ", str(shared)).returncode, 0)  # no reason
            self.assertNotEqual(plan("two", "again", str(shared)).returncode, 0)  # already serving
            self.assertEqual(load_registry(root)["approved"], "two")

            result = plan("one", "bad release", str(shared))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((shared / "digest").read_text(), "sha256:abc")
            data = load_registry(root)
            self.assertEqual(data["approved"], "one")
            self.assertEqual(data["history"][-1]["reason"], "bad release")


if __name__ == "__main__":
    unittest.main()

import json
import tempfile
import unittest
from pathlib import Path

from mlops.gate import evaluate_gate
from mlops.registry import (
    abort_release,
    approved_digest,
    export_version,
    load_registry,
    promote,
    record_digest,
    register_candidate,
    release,
)


def _write_candidate(path: Path, passed: bool, synthetic: bool = False) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "checkpoint.pt").write_bytes(b"not-a-real-checkpoint")
    (path / "metadata.json").write_text(
        json.dumps(
            {
                "model_version": "v-test",
                "commit": "abc",
                "dataset_hash": "00",
                "seed": 42,
                "hyperparameters": {},
                "library_versions": {},
                "metrics": {"macro_f1_supported": 0.5},
                "synthetic": synthetic,
            }
        ),
        encoding="utf-8",
    )
    (path / "gate_report.json").write_text(
        json.dumps({"passed": passed, "failed_required": [] if passed else ["load"], "checks": []}),
        encoding="utf-8",
    )
    (path / "label_mapping.json").write_text("{}", encoding="utf-8")
    (path / "splits.json").write_text(json.dumps({"sources": {"a/1": "train"}}), encoding="utf-8")


class RegistryTests(unittest.TestCase):
    def test_promote_fails_when_gate_failed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "registry"
            cand = Path(tmp) / "cand"
            _write_candidate(cand, passed=False)
            register_candidate(root, "bad", cand, "Rejected", "gate failed")
            with self.assertRaises(RuntimeError):
                promote(root, "bad", "Approved", "should fail")
            exported = Path(tmp) / "out"
            with self.assertRaises(FileNotFoundError):
                export_version(root, "Approved", exported)

    def test_promote_blocks_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "registry"
            cand = Path(tmp) / "cand"
            _write_candidate(cand, passed=True, synthetic=True)
            register_candidate(root, "syn", cand, "Pending", "gate passed")
            with self.assertRaises(RuntimeError):
                promote(root, "syn", "Approved", "ci")

    def test_corrupt_checkpoint_fails_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp)
            _write_candidate(cand, passed=True)
            report = evaluate_gate(cand)
            self.assertFalse(report["passed"])
            self.assertIn("load", report["failed_required"])

    def test_missing_evaluation_fails_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp)
            _write_candidate(cand, passed=True)
            meta = json.loads((cand / "metadata.json").read_text(encoding="utf-8"))
            meta["metrics"] = {}
            (cand / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
            self.assertIn("evaluation", evaluate_gate(cand)["failed_required"])

    def _register(self, tmp: Path, version: str, score: float) -> Path:
        cand = tmp / version
        _write_candidate(cand, passed=True)
        meta = json.loads((cand / "metadata.json").read_text(encoding="utf-8"))
        meta["model_version"] = version
        meta["metrics"]["macro_f1_supported"] = score
        (cand / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        root = tmp / "registry"
        register_candidate(root, version, cand, "Pending", "gate passed")
        return root

    def test_release_rejects_regression(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = self._register(base, "v1", 0.5)
            release(root, "v1", base / "out")
            self._register(base, "v2", 0.3)
            with self.assertRaises(RuntimeError):
                release(root, "v2", base / "out")
            data = load_registry(root)
            self.assertEqual(data["approved"], "v1")
            self.assertEqual(data["models"]["v2"]["status"], "Rejected")

    def test_abort_restores_previous_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = self._register(base, "v1", 0.5)
            release(root, "v1", base / "out")
            self._register(base, "v2", 0.6)
            result = release(root, "v2", base / "out")
            record_digest(root, "v2", "sha256:abc")
            self.assertEqual(approved_digest(root), "sha256:abc")
            abort_release(root, "v2", result["previous"], "smoke failed")
            data = load_registry(root)
            self.assertEqual(data["approved"], "v1")
            self.assertEqual(data["models"]["v2"]["status"], "Rejected")


if __name__ == "__main__":
    unittest.main()

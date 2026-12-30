"""CLI: python -m mlops.pipeline <command>."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from mlops.data_check import check_dataset, near_duplicates, write_report
from mlops.gate import THRESHOLDS, evaluate_gate
from mlops.registry import (
    abort_release,
    approved_digest,
    export_version,
    load_registry,
    promote,
    record_digest,
    register_candidate,
    release,
    rollback,
)
from mlops.synthetic import write_synthetic_keypoints


ROOT = Path(__file__).resolve().parents[1]


def _git_commit() -> str:
    env = os.environ.get("GIT_COMMIT") or os.environ.get("GITHUB_SHA")
    if env:
        return env
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _library_versions() -> Dict[str, str]:
    versions = {"python": platform.python_version()}
    for name in ("torch", "numpy", "pandas", "sklearn"):
        try:
            mod = __import__(name)
            versions[name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[name] = "missing"
    return versions


def _hash_dataset(content_hash: str, splits_path: Path) -> str:
    digest = hashlib.sha256(content_hash.encode("utf-8"))
    if splits_path.exists():
        digest.update(splits_path.read_bytes())
    return digest.hexdigest()


def _run(cmd: List[str], cwd: Path) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def _append_run_log(root: Path, payload: Dict[str, Any]) -> None:
    log_dir = root / "reports" / "runs"
    log_dir.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, ensure_ascii=False)
    with (log_dir / "pipeline.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _version_id(commit: str, seed: int) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%S")
    short = (commit or "unknown")[:7]
    return f"{stamp}-{short}-s{seed}"


def _print_data_report(report: Dict[str, Any]) -> None:
    summary = {key: value for key, value in report.items() if key != "samples_per_class"}
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def cmd_check_data(args: argparse.Namespace) -> int:
    report = check_dataset(Path(args.data_dir))
    if args.report:
        write_report(report, Path(args.report))
    _print_data_report(report)
    return 0 if report["passed"] else 1


def cmd_drop_copies(args: argparse.Namespace) -> int:
    """Copy a dataset without the clips that repeat an earlier recording."""
    import numpy as np

    source, out = Path(args.data_dir), Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists")
    poses = {}
    for path in sorted(source.glob("*/*.npz")):
        with np.load(path) as payload:
            poses[path.relative_to(source).as_posix()] = payload["pose"]
    dropped = sorted({copy for _, copy in near_duplicates(poses)})
    for name in sorted(set(poses) - set(dropped)):
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, out / name)
    print(json.dumps({"kept": len(poses) - len(dropped), "dropped": dropped}, ensure_ascii=False, indent=2))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    work_root = Path(args.work_dir)
    registry_root = Path(args.registry_dir)
    seed = args.seed
    rehearsal = bool(args.rehearsal or args.synthetic)
    commit = _git_commit()
    version = args.version or _version_id(commit, seed)
    run_dir = work_root / version
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    keypoints_dir = run_dir / "keypoints"
    if args.synthetic:
        write_synthetic_keypoints(keypoints_dir, seed=seed)
        n_augment = args.n_augment if args.n_augment is not None else 2
        epochs = args.epochs if args.epochs is not None else 2
        hidden = 32
        proj = 32
        layers = 1
        patience = 3
        batch = 8
    else:
        source = Path(args.data_dir)
        if not source.exists():
            raise FileNotFoundError(f"keypoints directory not found: {source}")
        shutil.copytree(source, keypoints_dir)
        n_augment = args.n_augment if args.n_augment is not None else 50
        epochs = args.epochs if args.epochs is not None else 60
        hidden = 256
        proj = 256
        layers = 2
        patience = 12
        batch = 32

    data_report = check_dataset(keypoints_dir)
    report_path = ROOT / "reports" / "data" / f"{version}.json"
    write_report(data_report, report_path)
    _print_data_report(data_report)
    if not data_report["passed"]:
        print(f"dataset rejected, see {report_path}", file=sys.stderr)
        return 2

    splits_path = run_dir / "splits.json"
    augmented_dir = run_dir / "augmented"
    feature_dir = run_dir / "preprocessed_npz"
    index_csv = run_dir / "index.csv"
    artifacts_dir = run_dir / "artifacts"
    eval_dir = run_dir / "eval"
    candidate_dir = run_dir / "candidate"
    candidate_dir.mkdir()

    py = sys.executable
    if args.splits:
        assigned = json.loads(Path(args.splits).read_text(encoding="utf-8"))["sources"]
        present = {path.relative_to(keypoints_dir).with_suffix("").as_posix() for path in keypoints_dir.glob("*/*.npz")}
        # Anything missing from the file would silently be trained on.
        if set(assigned) != present:
            raise ValueError(f"{args.splits} does not match the dataset: {sorted(set(assigned) ^ present)[:3]}")
        shutil.copy2(args.splits, splits_path)
    else:
        _run(
            [
                py, "-m", "src.keypoints.split_sources",
                "--keypoints-dir", str(keypoints_dir),
                "--output", str(splits_path),
                "--val-ratio", "0.10",
                "--test-ratio", "0.15",
                "--seed", str(seed),
            ],
            cwd=ROOT,
        )
    _run(
        [
            py, "src/keypoints/augment.py",
            str(keypoints_dir), str(augmented_dir),
            "--n", str(n_augment),
            "--splits", str(splits_path),
            "--augment-splits", "train",
            "--mirror-prob", "0.5",
            "--time-warp-prob", "0.7",
        ],
        cwd=ROOT,
    )
    _run(
        [
            py, "src/train/preprocess_pipeline.py",
            "--data-dir", str(augmented_dir),
            "--index-csv", str(index_csv),
            "--feature-dir", str(feature_dir),
            "--splits-json", str(splits_path),
            "--strict",
        ],
        cwd=ROOT,
    )
    # Training only reads feature_dir, so free the augmented copies early.
    shutil.rmtree(augmented_dir, ignore_errors=True)
    _run(
        [
            py, "src/train/modeling.py",
            "--index-csv", str(index_csv),
            "--feature-dir", str(feature_dir),
            "--output-dir", str(artifacts_dir),
            "--epochs", str(epochs),
            "--batch-size", str(batch),
            "--lr", "0.001",
            "--seed", str(seed),
            "--patience", str(patience),
            "--proj-dim", str(proj),
            "--hidden-size", str(hidden),
            "--num-layers", str(layers),
            "--use-class-weights",
            "--label-smoothing", "0.05",
            "--device", "cpu",
        ],
        cwd=ROOT,
    )

    checkpoint = artifacts_dir / "best_model.pt"
    if args.corrupt_checkpoint:
        raw = checkpoint.read_bytes()
        checkpoint.write_bytes(raw[: max(64, len(raw) // 8)])

    try:
        _run(
            [
                py, "-m", "src.eval.evaluate",
                "--checkpoint", str(checkpoint),
                "--index-csv", str(index_csv),
                "--feature-dir", str(feature_dir),
                "--split", "test",
                "--output-dir", str(eval_dir),
                "--latency-cpu-only",
                "--device", "cpu",
            ],
            cwd=ROOT,
        )
    except subprocess.CalledProcessError as exc:
        print(f"evaluate failed: {exc}", flush=True)
        eval_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(checkpoint, candidate_dir / "checkpoint.pt")
    shutil.copy2(report_path, candidate_dir / "data_report.json")
    shutil.copy2(splits_path, candidate_dir / "splits.json")
    shutil.copy2(index_csv, candidate_dir / "index.csv")
    if (eval_dir / "eval_summary.json").exists():
        shutil.copy2(eval_dir / "eval_summary.json", candidate_dir / "eval_summary.json")
    if (eval_dir / "EVAL_REPORT.md").exists():
        shutil.copy2(eval_dir / "EVAL_REPORT.md", candidate_dir / "EVAL_REPORT.md")
    if (eval_dir / "eval_confusion_matrix.npy").exists():
        shutil.copy2(eval_dir / "eval_confusion_matrix.npy", candidate_dir / "eval_confusion_matrix.npy")
    if (eval_dir / "eval_per_class.csv").exists():
        shutil.copy2(eval_dir / "eval_per_class.csv", candidate_dir / "eval_per_class.csv")
    if (artifacts_dir / "training_history.json").exists():
        shutil.copy2(artifacts_dir / "training_history.json", candidate_dir / "training_history.json")

    import torch

    label_mapping = {}
    try:
        ckpt = torch.load(candidate_dir / "checkpoint.pt", map_location="cpu")
        label_mapping = ckpt.get("label2idx") or {}
    except Exception:
        label_mapping = {}
    (candidate_dir / "label_mapping.json").write_text(
        json.dumps(label_mapping, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = {}
    if (candidate_dir / "eval_summary.json").exists():
        summary = json.loads((candidate_dir / "eval_summary.json").read_text(encoding="utf-8"))
    metrics = summary.get("metrics") or {}
    metadata = {
        "model_version": version,
        "commit": commit,
        "dataset_hash": _hash_dataset(data_report["content_hash"], splits_path),
        "dataset_version": "synthetic" if args.synthetic else Path(args.data_dir).name,
        "image_digest": os.environ.get("IMAGE_DIGEST", ""),
        "seed": seed,
        "synthetic": bool(args.synthetic),
        "rehearsal": rehearsal,
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": batch,
            "lr": 0.001,
            "proj_dim": proj,
            "hidden_size": hidden,
            "num_layers": layers,
            "n_augment": n_augment,
        },
        "library_versions": _library_versions(),
        "metrics": {
            "macro_f1_supported": metrics.get("macro_f1_supported"),
            "macro_f1_all_classes": metrics.get("macro_f1_all_classes"),
            "precision_weighted": metrics.get("weighted_f1"),
            "recall_weighted": metrics.get("weighted_f1"),
            "top1_acc": metrics.get("top1_acc"),
            "sample_count": summary.get("sample_count"),
        },
        "checkpoint": "checkpoint.pt",
    }
    (candidate_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    report = evaluate_gate(
        candidate_dir,
        min_macro_f1=THRESHOLDS["min_macro_f1"],
        max_latency_ms=THRESHOLDS["max_latency_ms"],
        rehearsal=rehearsal,
    )
    status = "Pending" if report["passed"] else "Rejected"
    accepted = "rehearsal, macro-F1 not enforced" if rehearsal else "gate passed"
    reason = accepted if report["passed"] else "gate failed: " + ",".join(report["failed_required"])

    exit_code = 0 if report["passed"] else 1
    if args.register:
        register_candidate(registry_root, version, candidate_dir, status, reason)

    _append_run_log(
        ROOT,
        {
            "at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "command": "run",
            "exit_code": exit_code,
            "version": version,
            "dataset_hash": metadata["dataset_hash"],
            "status": status,
            "synthetic": bool(args.synthetic),
        },
    )
    print(json.dumps({"version": version, "status": status, "gate": report["passed"]}, indent=2))
    return exit_code


def cmd_promote(args: argparse.Namespace) -> int:
    registry_root = Path(args.registry_dir)
    try:
        record = promote(
            registry_root,
            args.version,
            args.to,
            args.reason,
            allow_synthetic=args.allow_synthetic,
        )
    except Exception as exc:  # noqa: BLE001
        _append_run_log(
            ROOT,
            {
                "at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                "command": "registry promote",
                "exit_code": 1,
                "version": args.version,
                "error": str(exc),
            },
        )
        print(f"promote failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(record, indent=2))
    _append_run_log(
        ROOT,
        {
            "at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "command": "registry promote",
            "exit_code": 0,
            "version": args.version,
            "status": record["status"],
        },
    )
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    try:
        export_version(Path(args.registry_dir), args.token, Path(args.out))
    except Exception as exc:  # noqa: BLE001
        print(f"export failed: {exc}", file=sys.stderr)
        return 1
    print(f"exported {args.token} -> {args.out}")
    return 0


def cmd_rollback(args: argparse.Namespace) -> int:
    try:
        record = rollback(Path(args.registry_dir), args.version, args.reason)
    except Exception as exc:  # noqa: BLE001
        print(f"rollback failed: {exc}", file=sys.stderr)
        return 1
    digest = approved_digest(Path(args.registry_dir), args.version)
    print(json.dumps({"version": args.version, "status": record["status"], "image_digest": digest}, indent=2))
    return 0


def cmd_release(args: argparse.Namespace) -> int:
    try:
        result = release(Path(args.registry_dir), args.version, Path(args.out), args.tolerance)
    except Exception as exc:  # noqa: BLE001
        print(f"release failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


def cmd_digest(args: argparse.Namespace) -> int:
    record_digest(Path(args.registry_dir), args.version, args.digest)
    print(f"recorded {args.digest} for {args.version}")
    return 0


def cmd_abort(args: argparse.Namespace) -> int:
    abort_release(Path(args.registry_dir), args.version, args.previous or None, args.reason)
    print(f"aborted {args.version}; restored {args.previous or 'nothing'}")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    print(json.dumps(load_registry(Path(args.registry_dir)), indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m mlops.pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="validate, split, augment, train, evaluate, gate")
    run.add_argument("--synthetic", action="store_true")
    run.add_argument("--register", action="store_true")
    run.add_argument("--data-dir", default=str(ROOT / "dataset" / "keypoints"))
    run.add_argument("--splits", default=None, help="use this splits.json, e.g. one that keeps signers apart")
    run.add_argument("--work-dir", default=str(ROOT / "work"))
    run.add_argument("--registry-dir", default=str(ROOT / "registry"))
    run.add_argument("--epochs", type=int, default=None)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--n-augment", type=int, default=None)
    run.add_argument("--version", default=None)
    run.add_argument(
        "--rehearsal",
        action="store_true",
        help="Exercise the release path: macro-F1 is recorded but not enforced, and the model is marked.",
    )
    run.add_argument(
        "--corrupt-checkpoint",
        action="store_true",
        help="Truncate the checkpoint after training to force a Rejected candidate.",
    )
    run.set_defaults(func=cmd_run)

    check = sub.add_parser("check-data", help="validate a keypoint dataset without training")
    check.add_argument("--data-dir", default=str(ROOT / "dataset" / "keypoints"))
    check.add_argument("--report", default=None, help="write the full JSON report here")
    check.set_defaults(func=cmd_check_data)

    copies = sub.add_parser("drop-copies", help="write a new dataset version without repeated recordings")
    copies.add_argument("--data-dir", required=True)
    copies.add_argument("--out", required=True)
    copies.set_defaults(func=cmd_drop_copies)

    registry = sub.add_parser("registry")
    reg_sub = registry.add_subparsers(dest="registry_command", required=True)

    promote_p = reg_sub.add_parser("promote")
    promote_p.add_argument("version")
    promote_p.add_argument("--to", required=True)
    promote_p.add_argument("--reason", required=True)
    promote_p.add_argument("--registry-dir", default=str(ROOT / "registry"))
    promote_p.add_argument("--allow-synthetic", action="store_true")
    promote_p.set_defaults(func=cmd_promote)

    export_p = reg_sub.add_parser("export")
    export_p.add_argument("token", help="version id, Approved, or staging")
    export_p.add_argument("--out", required=True)
    export_p.add_argument("--registry-dir", default=str(ROOT / "registry"))
    export_p.set_defaults(func=cmd_export)

    rollback_p = reg_sub.add_parser("rollback")
    rollback_p.add_argument("version")
    rollback_p.add_argument("--reason", required=True)
    rollback_p.add_argument("--registry-dir", default=str(ROOT / "registry"))
    rollback_p.set_defaults(func=cmd_rollback)

    release_p = reg_sub.add_parser("release", help="approve and export unless the candidate regresses")
    release_p.add_argument("version")
    release_p.add_argument("--out", required=True)
    release_p.add_argument("--tolerance", type=float, default=0.01)
    release_p.add_argument("--registry-dir", default=str(ROOT / "registry"))
    release_p.set_defaults(func=cmd_release)

    digest_p = reg_sub.add_parser("digest", help="record the image digest built for a version")
    digest_p.add_argument("version")
    digest_p.add_argument("digest")
    digest_p.add_argument("--registry-dir", default=str(ROOT / "registry"))
    digest_p.set_defaults(func=cmd_digest)

    abort_p = reg_sub.add_parser("abort", help="reject a failed release and restore the previous one")
    abort_p.add_argument("version")
    abort_p.add_argument("--previous", default="")
    abort_p.add_argument("--reason", required=True)
    abort_p.add_argument("--registry-dir", default=str(ROOT / "registry"))
    abort_p.set_defaults(func=cmd_abort)

    show_p = reg_sub.add_parser("show")
    show_p.add_argument("--registry-dir", default=str(ROOT / "registry"))
    show_p.set_defaults(func=cmd_show)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

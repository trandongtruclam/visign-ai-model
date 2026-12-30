"""Filesystem model registry. Status values: Pending, Approved, Rejected."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


STATUSES = ("Pending", "Approved", "Rejected")
PROMOTE_ALIASES = {
    "pending": "Pending",
    "approved": "Approved",
    "rejected": "Rejected",
    "staging": "Approved",
    "production": "Approved",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def registry_path(root: Path) -> Path:
    return root / "registry.json"


def load_registry(root: Path) -> Dict[str, Any]:
    path = registry_path(root)
    if not path.exists():
        return {"approved": None, "models": {}, "history": []}
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    data.setdefault("approved", None)
    data.setdefault("models", {})
    data.setdefault("history", [])
    return data


def save_registry(root: Path, data: Dict[str, Any]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    path = registry_path(root)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    tmp.replace(path)


def model_dir(root: Path, version: str) -> Path:
    return root / "models" / version


def normalize_status(value: str) -> str:
    key = value.strip()
    if key in STATUSES:
        return key
    mapped = PROMOTE_ALIASES.get(key.lower())
    if not mapped:
        raise ValueError(f"unknown registry status: {value}")
    return mapped


def register_candidate(
    root: Path,
    version: str,
    source_dir: Path,
    status: str,
    reason: str,
) -> Dict[str, Any]:
    status = normalize_status(status)
    dest = model_dir(root, version)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(source_dir, dest)

    data = load_registry(root)
    data["models"][version] = {
        "status": status,
        "reason": reason,
        "path": f"models/{version}",
        "updated_at": utc_now(),
    }
    data["history"].append(
        {
            "at": utc_now(),
            "version": version,
            "status": status,
            "reason": reason,
        }
    )
    save_registry(root, data)
    return data["models"][version]


def read_gate_report(root: Path, version: str) -> Dict[str, Any]:
    path = model_dir(root, version) / "gate_report.json"
    if not path.exists():
        raise FileNotFoundError(f"missing gate report for {version}")
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def promote(
    root: Path,
    version: str,
    target: str,
    reason: str,
    allow_synthetic: bool = False,
) -> Dict[str, Any]:
    target = normalize_status(target)
    data = load_registry(root)
    record = data["models"].get(version)
    if record is None:
        raise FileNotFoundError(f"unknown model version: {version}")

    if target == "Rejected":
        record["status"] = "Rejected"
        record["reason"] = reason
        record["updated_at"] = utc_now()
        if data.get("approved") == version:
            data["approved"] = None
        data["history"].append(
            {"at": utc_now(), "version": version, "status": "Rejected", "reason": reason}
        )
        save_registry(root, data)
        return record

    report = read_gate_report(root, version)
    if not report.get("passed"):
        raise RuntimeError(f"gate failed for {version}; serving pointer unchanged")

    metadata_path = model_dir(root, version) / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("synthetic") and target == "Approved" and not allow_synthetic:
        raise RuntimeError("synthetic candidate cannot be Approved")

    previous = data.get("approved")
    record["status"] = target
    record["reason"] = reason
    record["updated_at"] = utc_now()
    if target == "Approved":
        data["approved"] = version
        if previous and previous != version and previous in data["models"]:
            data["models"][previous]["status"] = "Pending"
    data["history"].append(
        {
            "at": utc_now(),
            "version": version,
            "status": target,
            "reason": reason,
            "previous_approved": previous,
        }
    )
    save_registry(root, data)
    return record


def resolve_version(root: Path, token: str) -> str:
    data = load_registry(root)
    if token in data["models"]:
        return token
    status = normalize_status(token)
    if status == "Approved":
        approved = data.get("approved")
        if not approved:
            raise FileNotFoundError("no Approved model in registry")
        return approved
    matches = [v for v, rec in data["models"].items() if rec.get("status") == status]
    if not matches:
        raise FileNotFoundError(f"no model with status {status}")
    return matches[-1]


def export_version(root: Path, token: str, out_dir: Path) -> Path:
    version = resolve_version(root, token)
    src = model_dir(root, version)
    if not src.exists():
        raise FileNotFoundError(f"artifact directory missing for {version}")
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = src / "checkpoint.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"checkpoint missing for {version}")
    shutil.copy2(checkpoint, out_dir / "lstm_150.pt")
    for name in ("metadata.json", "gate_report.json", "eval_summary.json", "label_mapping.json"):
        candidate = src / name
        if candidate.exists():
            shutil.copy2(candidate, out_dir / name)
    (out_dir / "MODEL_VERSION").write_text(version + "\n", encoding="utf-8")
    return out_dir


def rollback(root: Path, version: str, reason: str) -> Dict[str, Any]:
    data = load_registry(root)
    record = data["models"].get(version)
    if record is None:
        raise FileNotFoundError(f"unknown model version: {version}")
    report = read_gate_report(root, version)
    if not report.get("passed"):
        raise RuntimeError(f"cannot rollback to {version}: gate did not pass")
    return promote(root, version, "Approved", reason, allow_synthetic=False)


def read_metadata(root: Path, version: str) -> Dict[str, Any]:
    return json.loads((model_dir(root, version) / "metadata.json").read_text(encoding="utf-8"))


def release(root: Path, version: str, out_dir: Path, tolerance: float = 0.01) -> Dict[str, Any]:
    """Approve and export a candidate unless it regresses against the Approved model."""
    data = load_registry(root)
    record = data["models"].get(version)
    if record is None:
        raise FileNotFoundError(f"unknown model version: {version}")
    if record["status"] != "Pending":
        raise RuntimeError(f"{version} is {record['status']}; only Pending candidates are released")

    previous = data.get("approved")
    candidate = read_metadata(root, version)
    score = (candidate.get("metrics") or {}).get("macro_f1_supported")
    if previous:
        current = read_metadata(root, previous)
        baseline = (current.get("metrics") or {}).get("macro_f1_supported")
        same_data = current.get("dataset_hash") == candidate.get("dataset_hash")
        if same_data and baseline is not None and (score is None or score < baseline - tolerance):
            reason = f"macro_f1_supported={score} below Approved {previous} ({baseline})"
            promote(root, version, "Rejected", reason)
            raise RuntimeError(reason)

    promote(root, version, "Approved", f"auto release: macro_f1_supported={score}")
    export_version(root, version, out_dir)
    return {"version": version, "previous": previous}


def record_digest(root: Path, version: str, digest: str) -> None:
    if not digest.startswith("sha256:"):
        raise ValueError(f"invalid image digest: {digest}")
    metadata = read_metadata(root, version)
    metadata["image_digest"] = digest
    (model_dir(root, version) / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def abort_release(root: Path, version: str, previous: Optional[str], reason: str) -> None:
    """Reject a release that failed to deploy and restore the previous Approved model."""
    data = load_registry(root)
    if version not in data["models"]:
        raise FileNotFoundError(f"unknown model version: {version}")
    if data.get("approved") != version:
        return
    promote(root, version, "Rejected", reason)
    if previous:
        rollback(root, previous, f"restored after failed release of {version}")


def approved_digest(root: Path, version: Optional[str] = None) -> Optional[str]:
    data = load_registry(root)
    version = version or data.get("approved")
    if not version:
        return None
    metadata_path = model_dir(root, version) / "metadata.json"
    if not metadata_path.exists():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    digest = metadata.get("image_digest")
    return digest or None

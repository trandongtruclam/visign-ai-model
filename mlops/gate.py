"""Quality gate for a packaged candidate directory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from src.train.modeling import LSTMClassifier


THRESHOLDS = json.loads((Path(__file__).parent / "thresholds.json").read_text(encoding="utf-8"))

REQUIRED_METADATA = (
    "model_version",
    "commit",
    "dataset_hash",
    "seed",
    "hyperparameters",
    "library_versions",
    "metrics",
    "synthetic",
)


def _check(name: str, passed: bool, detail: str, required: bool = True) -> Dict[str, Any]:
    return {"name": name, "passed": passed, "required": required, "detail": detail}


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def _split_leak(splits: Dict[str, str], index_csv: Optional[Path]) -> Optional[str]:
    train_sources = {k for k, v in splits.items() if v == "train"}
    held_out = {k for k, v in splits.items() if v in {"val", "test"}}
    overlap = train_sources & held_out
    if overlap:
        return f"source appears in two splits: {sorted(overlap)[:3]}"
    if index_csv and index_csv.exists():
        import pandas as pd

        df = pd.read_csv(index_csv)
        if {"source_video", "split", "filepath"}.issubset(df.columns):
            leaked = []
            for _, row in df.iterrows():
                source = str(row["source_video"])
                split = str(row["split"])
                name = Path(str(row["filepath"])).name
                if split in {"val", "test"} and "__" in Path(name).stem:
                    leaked.append(name)
                if source in train_sources and split in {"val", "test"}:
                    leaked.append(source)
            if leaked:
                return f"augmented or train source leaked into val/test: {leaked[:3]}"
    return None


def evaluate_gate(
    candidate_dir: Path,
    min_macro_f1: Optional[float] = None,
    max_latency_ms: Optional[float] = None,
    expected_in_feat: int = 628,
    rehearsal: bool = False,
) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    metadata_path = candidate_dir / "metadata.json"
    checkpoint_path = candidate_dir / "checkpoint.pt"
    mapping_path = candidate_dir / "label_mapping.json"
    splits_path = candidate_dir / "splits.json"
    summary_path = candidate_dir / "eval_summary.json"

    if not metadata_path.exists():
        checks.append(_check("metadata", False, "metadata.json missing"))
        metadata: Dict[str, Any] = {}
    else:
        metadata = _load_json(metadata_path)
        absent = [key for key in REQUIRED_METADATA if key not in metadata]
        checks.append(
            _check("metadata", not absent, "ok" if not absent else f"missing {absent}")
        )

    if not checkpoint_path.exists():
        checks.append(_check("load", False, "checkpoint.pt missing"))
        ckpt = None
    else:
        try:
            ckpt = torch.load(checkpoint_path, map_location="cpu")
            cfg = ckpt["model_config"]
            model = LSTMClassifier(
                in_feat=cfg["in_feat"],
                proj_dim=cfg.get("proj_dim", 256),
                hidden_size=cfg.get("hidden_size", 256),
                num_layers=cfg.get("num_layers", 2),
                bidirectional=cfg.get("bidirectional", True),
                dropout=cfg.get("dropout", 0.35),
                num_classes=cfg.get("num_classes", 1),
                use_attention=cfg.get("use_attention", True),
            )
            model.load_state_dict(ckpt["model_state"])
            model.eval()
            dummy = torch.zeros(1, 150, cfg["in_feat"])
            mask = torch.ones(1, 150)
            with torch.inference_mode():
                logits, _ = model(dummy, mask)
            finite = bool(torch.isfinite(logits).all())
            checks.append(_check("load", finite, "forward pass finite" if finite else "NaN/Inf in logits"))
            checks.append(
                _check(
                    "schema",
                    cfg.get("in_feat") == expected_in_feat,
                    f"in_feat={cfg.get('in_feat')} expected {expected_in_feat}",
                )
            )
            n_cls = int(cfg.get("num_classes", -1))
            label2idx = ckpt.get("label2idx") or {}
            mapping_ok = n_cls == len(label2idx)
            if mapping_path.exists():
                mapping = _load_json(mapping_path)
                mapping_ok = mapping_ok and n_cls == len(mapping)
            checks.append(
                _check("classes", mapping_ok, f"num_classes={n_cls} labels={len(label2idx)}")
            )
            weights_finite = all(torch.isfinite(t).all() for t in ckpt["model_state"].values())
            checks.append(_check("finite_weights", bool(weights_finite), "weights finite" if weights_finite else "NaN/Inf in weights"))
        except Exception as exc:  # noqa: BLE001 — gate must catch any load failure
            ckpt = None
            checks.append(_check("load", False, f"{type(exc).__name__}: {exc}"))

    if splits_path.exists():
        payload = _load_json(splits_path)
        sources = payload.get("sources", payload)
        leak = _split_leak(sources, candidate_dir / "index.csv")
        checks.append(_check("split", leak is None, leak or "source split clean"))
    else:
        checks.append(_check("split", False, "splits.json missing"))

    metrics = (metadata.get("metrics") or {}) if metadata else {}
    macro = metrics.get("macro_f1_supported")
    checks.append(_check("evaluation", macro is not None, f"macro_f1_supported={macro}"))
    if min_macro_f1 is None:
        checks.append(
            _check(
                "macro_f1",
                True,
                f"threshold unlocked; recorded {macro}",
                required=False,
            )
        )
    else:
        ok = macro is not None and float(macro) >= float(min_macro_f1)
        note = " (rehearsal, not enforced)" if rehearsal else ""
        checks.append(
            _check("macro_f1", ok, f"macro_f1_supported={macro} min={min_macro_f1}{note}", required=not rehearsal)
        )

    latency = None
    if summary_path.exists():
        summary = _load_json(summary_path)
        for row in summary.get("latency") or []:
            if row.get("device") == "cpu":
                latency = row.get("p95_ms")
    if max_latency_ms is None:
        checks.append(
            _check("latency", True, f"threshold unlocked; p95_ms={latency}", required=False)
        )
    else:
        ok = latency is not None and float(latency) <= float(max_latency_ms)
        checks.append(_check("latency", ok, f"p95_ms={latency} max={max_latency_ms}"))

    required_failed = [c["name"] for c in checks if c["required"] and not c["passed"]]
    report = {
        "passed": not required_failed,
        "rehearsal": rehearsal,
        "failed_required": required_failed,
        "checks": checks,
    }
    (candidate_dir / "gate_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report

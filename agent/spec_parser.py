"""Parse evaluation target_spec.json with flexible shapes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DEFAULT_SPEC = Path("/target/target_spec.json")


def load_spec(path: Path | None = None) -> dict[str, Any]:
    spec_path = path or DEFAULT_SPEC
    if not spec_path.exists():
        raise FileNotFoundError(f"target_spec not found: {spec_path}")
    with spec_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError("target_spec root must be a JSON object")
    targets = raw.get("targets")
    if targets is None and isinstance(raw.get("raw_spec"), dict):
        targets = raw["raw_spec"].get("targets")
    if targets is None and isinstance(raw.get("parsed_tasks"), list):
        targets = [
            str(t["operator_name"])
            for t in raw["parsed_tasks"]
            if isinstance(t, dict) and t.get("operator_name")
        ]
    if targets is None:
        raise ValueError('target_spec must contain a "targets" array')
    if not isinstance(targets, list) or not targets:
        raise ValueError('"targets" must be a non-empty list')
    cleaned: list[str] = []
    for i, t in enumerate(targets):
        if not isinstance(t, str) or not t.strip():
            raise ValueError(f"targets[{i}] must be a non-empty string")
        cleaned.append(t.strip())
    run = raw.get("run") or raw.get("executable") or raw.get("global_run") or ""
    if not run and isinstance(raw.get("parsed_tasks"), list):
        for t in raw["parsed_tasks"]:
            if isinstance(t, dict) and str(t.get("executable_path", "")).strip():
                run = str(t["executable_path"]).strip()
                break
    if run is not None and not isinstance(run, str):
        run = str(run)
    return {"targets": cleaned, "run": (run or "").strip(), "raw": raw}


def is_ncu_metric_style(name: str) -> bool:
    """Nsight Compute counter names use double-underscore segments (e.g. sm__)."""
    return "__" in name and name.count("_") >= 2

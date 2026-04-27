"""Echo `/target/target_spec.json` for logs; kept separate from parsing/agent flow."""

from __future__ import annotations

import json
import os
from pathlib import Path

_DEFAULT = Path("/target/target_spec.json")


def print_target_spec_json(spec_path: Path | None = None) -> None:
    """
    Pretty-print the evaluation spec file to stdout (captured in results.log).

    Optional override: environment variable TARGET_SPEC_PATH.
    """
    path = spec_path or Path(os.getenv("TARGET_SPEC_PATH", str(_DEFAULT)))
    sep = "=" * 72
    print(f"{sep}\nTARGET_SPEC_JSON ({path})\n{sep}", flush=True)
    if not path.exists():
        print(f"(file not found: {path})", flush=True)
        return
    raw = path.read_text(encoding="utf-8")
    try:
        obj = json.loads(raw)
        print(json.dumps(obj, ensure_ascii=False, indent=2), flush=True)
    except json.JSONDecodeError:
        print("(JSON parse failed; raw text below)\n" + raw, flush=True)
    print(sep + "\n", flush=True)

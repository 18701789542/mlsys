"""Nsight Compute invocation and lightweight CSV/text parsing."""

from __future__ import annotations

import csv
import io
import re
import shutil
import subprocess
from pathlib import Path


def find_ncu() -> str:
    ncu = shutil.which("ncu")
    if ncu is None:
        raise RuntimeError("ncu not found in PATH")
    return ncu


def run_ncu(
    binary: Path,
    metrics: list[str],
    program_args: list[str] | None = None,
) -> str:
    if not metrics:
        raise ValueError("ncu metrics list must be non-empty")
    metric_str = ",".join(dict.fromkeys(metrics))
    cmd = [
        find_ncu(),
        "-f",
        "--target-processes",
        "all",
        "--metrics",
        metric_str,
        "--csv",
        str(binary),
        *(program_args or []),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    combined = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        raise RuntimeError("ncu failed:\n" + combined[:8000])
    return combined


def parse_ncu_metric_value(ncu_text: str, metric: str) -> str | None:
    if metric in ncu_text:
        reader = csv.reader(io.StringIO(ncu_text))
        for row in reader:
            joined = ",".join(row)
            if metric in joined:
                for cell in reversed(row):
                    cell = cell.strip()
                    if not cell:
                        continue
                    if re.search(r"\d", cell):
                        return cell
    for line in ncu_text.splitlines():
        if metric not in line:
            continue
        nums = re.findall(r"\d+\.\d+|\d+", line)
        if nums:
            return nums[-1]
    return None

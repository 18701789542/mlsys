"""Compile and run CUDA sources produced by the agent workflow."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path


def find_nvcc() -> str:
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError("nvcc not found in PATH")
    return nvcc


def extract_cuda_from_llm_response(text: str) -> str:
    t = text.strip()
    for fence in ("```cuda", "```cpp", "```cu", "```"):
        if t.startswith(fence):
            t = t[len(fence) :].lstrip("\n")
            break
    if "```" in t:
        t = t[: t.rfind("```")].rstrip()
    return t.strip()


def compile_cu(source_path: Path, binary_path: Path) -> None:
    binary_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        find_nvcc(),
        str(source_path),
        "-O3",
        "-std=c++17",
        "-lineinfo",
        "-o",
        str(binary_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "nvcc failed:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def write_cu_and_build(idx: int, target: str, source: str, build_dir: Path) -> tuple[Path, Path]:
    slug = sanitize_name(target)
    build_dir.mkdir(parents=True, exist_ok=True)
    cu_path = build_dir / f"{idx:02d}_{slug}.cu"
    bin_path = build_dir / f"{idx:02d}_{slug}.bin"
    cu_path.write_text(source, encoding="utf-8")
    compile_cu(cu_path, bin_path)
    return cu_path, bin_path


def run_binary(binary_path: Path, args: list[str] | None = None) -> str:
    proc = subprocess.run(
        [str(binary_path), *(args or [])],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"binary failed ({binary_path}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout + "\n" + proc.stderr


def sanitize_name(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()
    return (slug or "task")[: 80]

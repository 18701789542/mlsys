"""Integration smoke: nvcc + binary + ncu; mock synthesis LLM only."""

from __future__ import annotations

import json
import os
import subprocess
import unittest.mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "self_test"
TARGET = Path("/target")


def _ensure_cuda_path() -> None:
    cuda_bin = Path("/usr/local/cuda/bin")
    if cuda_bin.is_dir():
        os.environ["PATH"] = str(cuda_bin) + os.pathsep + os.environ.get("PATH", "")


def _write_probe_cu(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        r"""
#include <cuda_runtime.h>

__global__ void stress(float* a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = a[i];
  #pragma unroll 8
  for (int k = 0; k < 256; k++) {
    x = fmaf(x, 0.9999f, 0.0001f);
  }
  a[i] = x;
}

int main() {
  const int n = 1 << 22;
  float* d = nullptr;
  if (cudaMalloc(&d, n * sizeof(float)) != cudaSuccess) return 1;
  if (cudaMemset(d, 0, n * sizeof(float)) != cudaSuccess) return 1;
  dim3 block(256);
  dim3 grid((n + block.x - 1) / block.x);
  for (int it = 0; it < 20; it++) {
    stress<<<grid, block>>>(d, n);
  }
  cudaDeviceSynchronize();
  cudaFree(d);
  return 0;
}
""".strip()
        + "\n",
        encoding="utf-8",
    )


def _compile(cu: Path, exe: Path) -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    nvcc = Path("/usr/local/cuda/bin/nvcc")
    if not nvcc.is_file():
        nvcc = Path("nvcc")
    cmd = [str(nvcc), "-O3", "-std=c++17", str(cu), "-o", str(exe)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout


def _fake_chat(user_prompt: str, **_kwargs) -> str:
    if "global_bottleneck_hypothesis" in user_prompt:
        return json.dumps(
            {
                "executive_summary": "self-test",
                "per_target": [],
                "global_bottleneck_hypothesis": "n/a",
                "risk_notes": [],
            },
            ensure_ascii=False,
        )
    raise AssertionError("unexpected LLM in ncu-only self-test")


def main() -> None:
    _ensure_cuda_path()
    os.environ["API_KEY"] = "dummy"
    os.environ.setdefault("BASE_URL", "http://127.0.0.1:9")
    os.environ.setdefault("BASE_MODEL", "gpt-4o-mini")

    cu = BUILD / "stress.cu"
    exe = BUILD / "stress.bin"
    _write_probe_cu(cu)
    _compile(cu, exe)

    TARGET.mkdir(parents=True, exist_ok=True)
    (TARGET / "target_spec.json").write_text(
        json.dumps(
            {
                "targets": ["sm__throughput.avg.pct_of_peak_sustained_elapsed"],
                "run": str(exe),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    out_json = ROOT / "output.json"
    if out_json.exists():
        out_json.unlink()

    import agent.agent_framework as af

    with unittest.mock.patch.object(af, "chat_completion", side_effect=_fake_chat):
        af.AgentFramework().run()

    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data.get("resolved_executable")
    pts = data["per_target"]
    assert len(pts) == 1 and pts[0]["success"] and pts[0]["metric_value"]
    print("self_test_ncu OK:", pts[0]["metric_value"])


if __name__ == "__main__":
    main()

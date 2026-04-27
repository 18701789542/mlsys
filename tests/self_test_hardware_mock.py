"""Hardware target path with mocked LLM returning minimal CUDA."""

from __future__ import annotations

import json
import os
import unittest.mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = Path("/target")


def _ensure_cuda_path() -> None:
    cuda_bin = Path("/usr/local/cuda/bin")
    if cuda_bin.is_dir():
        os.environ["PATH"] = str(cuda_bin) + os.pathsep + os.environ.get("PATH", "")


def _fake_chat(user_prompt: str, **_kwargs) -> str:
    if "global_bottleneck_hypothesis" in user_prompt:
        return json.dumps(
            {
                "executive_summary": "hw",
                "per_target": [],
                "global_bottleneck_hypothesis": "n/a",
                "risk_notes": [],
            },
            ensure_ascii=False,
        )
    return r"""
#include <cuda_runtime.h>
#include <cstdio>
__global__ void k() {}
int main() {
  k<<<1,1>>>();
  cudaDeviceSynchronize();
  printf("AGENT_RESULT_KEY=dummy\nAGENT_RESULT_VALUE=123\n");
  return 0;
}
"""


def main() -> None:
    _ensure_cuda_path()
    os.environ["API_KEY"] = "x"
    os.environ.setdefault("BASE_URL", "http://127.0.0.1:9")
    os.environ.setdefault("BASE_MODEL", "gpt-4o-mini")

    TARGET.mkdir(parents=True, exist_ok=True)
    (TARGET / "target_spec.json").write_text(
        json.dumps({"targets": ["dram_latency_cycles_mock"]}, indent=2),
        encoding="utf-8",
    )

    out = ROOT / "output.json"
    if out.exists():
        out.unlink()

    import agent.agent_framework as af

    with unittest.mock.patch.object(af, "chat_completion", side_effect=_fake_chat):
        af.AgentFramework().run()

    data = json.loads(out.read_text(encoding="utf-8"))
    pts = data["per_target"]
    assert len(pts) == 1 and pts[0]["success"] and pts[0]["metric_value"] == "123"
    print("self_test_hardware_mock OK")


if __name__ == "__main__":
    main()

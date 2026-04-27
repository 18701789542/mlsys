"""
Course agent entrypoint: read /target/target_spec.json, generate CUDA via LLM,
compile/run/ncu, emit /workspace/output.json.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent.cuda_toolchain import (
    extract_cuda_from_llm_response,
    run_binary,
    write_cu_and_build,
)
from agent.llm_runner import chat_completion, model_name, safe_json_loads
from agent.ncu_helpers import parse_ncu_metric_value, run_ncu
from agent.spec_parser import is_ncu_metric_style, load_spec
from agent.target_spec_printer import print_target_spec_json

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "agent" / "prompts"
BUILD = ROOT / "build" / "agent_runs"
OUTPUT_FILE = ROOT / "output.json"


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _target_hint(name: str) -> str:
    n = name.lower()
    if "latency" in n or "cycle" in n:
        return (
            "使用设备端指针追逐或串行依赖访存链测量延迟/周期；"
            "可扫描多个工作集尺寸观察台阶。"
        )
    if "bandwidth" in n or "bw" in n or ("throughput" in n and "gb" in n):
        return "测量合并访存下的有效带宽（GB/s），字节数与 cudaEvent 计时一致。"
    if "clock" in n or "mhz" in n or "frequency" in n:
        return (
            "生成可持续占用 SM 的负载；可用主机 nvidia-smi 解释主频，"
            "CUDA 仍输出 AGENT_RESULT_VALUE。"
        )
    if "l2" in n and "cache" in n and "size" in n:
        return "通过改变工作集尺寸并记录时间台阶，推断 L2 容量区间（KB）。"
    if "sm" in n and "count" in n:
        return (
            "设计可观察并行扩展的微基准，结合 block 配置扫描推断可见 SM 数；"
            "勿单独盲信可能被虚拟化的 deviceQuery 字段。"
        )
    if "shmem" in n or ("shared" in n and "mem" in n):
        return "探测 shared 配额或 bank conflict：调节静态 shared 或对照访问模式。"
    if "fp32" in n or "tflops" in n or "gflops" in n:
        return "大量独立 FMA，寄存器驻留，测稳态吞吐并换算 TFLOPS。"
    if "tensor" in n or "hmma" in n or "mma" in n:
        return "组织可触发张量指令的 WMMA/MMA 路径，代码自研。"
    if "occupancy" in n or "warp" in n:
        return "调节寄存器/shared 与网格尺寸，关注活跃 warp。"
    return "根据标识自主设计最合理的微基准与可观测输出。"


def _resolve_run_path(run_field: str) -> Path | None:
    if not run_field:
        return None
    candidates = [
        Path(run_field),
        ROOT / run_field,
        Path("/target") / run_field,
        Path("/workspace") / run_field,
    ]
    for p in candidates:
        if p.is_file():
            return p.resolve()
    return None


def _maybe_clock_from_smi() -> str | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=clocks.sm.current",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if proc.returncode != 0:
            return None
        line = proc.stdout.strip().splitlines()[0]
        parts = [x.strip() for x in line.split(",")]
        if parts and parts[0].replace(".", "").isdigit():
            return parts[0].split(".")[0] if "." in parts[0] else parts[0]
    except (OSError, subprocess.TimeoutExpired, IndexError, ValueError):
        return None
    return None


def _parse_agent_result(stdout: str) -> tuple[str | None, str | None]:
    key = None
    val = None
    for line in stdout.splitlines():
        if line.startswith("AGENT_RESULT_KEY="):
            key = line.split("=", 1)[1].strip()
        if line.startswith("AGENT_RESULT_VALUE="):
            val = line.split("=", 1)[1].strip()
    return key, val


@dataclass
class TargetRecord:
    target: str
    kind: str
    success: bool
    message: str = ""
    metric_value: str | None = None
    program_log: str = ""
    ncu_excerpt: str = ""
    source_path: str | None = None


class AgentFramework:
    def __init__(self) -> None:
        self.spec = load_spec()
        self.records: list[TargetRecord] = []
        self.build_log: list[str] = []
        self.binary_path: Path | None = None
        self.binary_origin: str = "none"

    def _emit(self, msg: str) -> None:
        print(msg, flush=True)
        self.build_log.append(msg)

    def _load_principles(self, target: str) -> str:
        template = _read_text(PROMPTS / "principles_cuda_codegen.txt")
        return template.format(
            target_name=target,
            target_hint=_target_hint(target),
        )

    def _llm_cuda_for(self, target: str, extra: str = "") -> str:
        principles = self._load_principles(target)
        user_tpl = _read_text(PROMPTS / "generate_benchmark_flexible.txt")
        user = user_tpl.format(principles=principles) + "\n" + extra
        raw = chat_completion(user, system_prompt=None)
        return extract_cuda_from_llm_response(raw)

    def _ensure_profiling_binary(self) -> Path:
        run_field = self.spec.get("run", "")
        resolved = _resolve_run_path(run_field) if run_field else None
        if resolved is not None and os.access(resolved, os.X_OK):
            self.binary_origin = f"provided:{resolved}"
            return resolved
        if resolved is not None:
            self.binary_origin = f"provided_non_executable:{resolved}"
            return resolved

        self._emit("No runnable `run` in spec; asking LLM for a profiling baseline kernel.")
        last_err = ""
        for attempt in range(3):
            try:
                extra = ""
                if last_err:
                    extra = f"上一次 nvcc/运行 报错如下，请修复：\n{last_err}\n"
                cuda = self._llm_cuda_for(
                    "baseline_profiling_kernel",
                    extra
                    + "目标：生成 GEMM/大规模 FMA 或合并访存基准，便于 ncu 收集 roofline 相关计数器。"
                    "main 打印 AGENT_RESULT_KEY/VALUE。",
                )
                _, bin_path = write_cu_and_build(900, "baseline", cuda, BUILD)
                run_binary(bin_path)
                self.binary_origin = "llm_generated_baseline"
                return bin_path
            except Exception as exc:  # noqa: BLE001
                last_err = repr(exc)
                self._emit(f"Baseline attempt {attempt + 1} failed: {last_err}")
        raise RuntimeError("Could not obtain a working profiling binary.")

    def _handle_ncu_metric(self, idx: int, target: str, binary: Path) -> TargetRecord:
        rec = TargetRecord(target=target, kind="ncu_metric", success=False)
        roof = [
            "sm__throughput.avg.pct_of_peak_sustained_elapsed",
            "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
        ]
        metrics = [target] + [m for m in roof if m != target]
        try:
            out = run_ncu(binary, metrics)
            excerpt = out if len(out) < 12000 else out[:12000] + "\n# ... truncated ...\n"
            rec.ncu_excerpt = excerpt
            rec.metric_value = parse_ncu_metric_value(out, target)
            rec.success = True
            rec.message = "ncu completed"
        except Exception as exc:  # noqa: BLE001
            rec.message = repr(exc)
        return rec

    def _handle_hardware(self, idx: int, target: str) -> TargetRecord:
        rec = TargetRecord(target=target, kind="hardware_probe", success=False)
        if re.search(r"clock|mhz|frequency", target, re.I):
            smi_clock = _maybe_clock_from_smi()
            if smi_clock:
                rec.program_log += f"# host nvidia-smi sm clock sample: {smi_clock} MHz\n"

        last_err = ""
        for attempt in range(3):
            try:
                extra = ""
                if last_err:
                    extra = f"上一次失败信息：\n{last_err}\n"
                cuda = self._llm_cuda_for(target, extra)
                cu_path, bin_path = write_cu_and_build(idx, target, cuda, BUILD)
                rec.source_path = str(cu_path)
                out = run_binary(bin_path)
                rec.program_log += out
                _k, v = _parse_agent_result(out)
                if v is None:
                    raise RuntimeError("Missing AGENT_RESULT_VALUE in program output")
                rec.metric_value = v
                rec.success = True
                rec.message = "ok"
                break
            except Exception as exc:  # noqa: BLE001
                last_err = repr(exc)
                self._emit(f"hardware probe {target} attempt {attempt + 1}: {last_err}")
        if not rec.success:
            rec.message = last_err or "failed"
        if not rec.success and re.search(r"clock|mhz|frequency", target, re.I):
            smi_clock = _maybe_clock_from_smi()
            if smi_clock:
                rec.metric_value = smi_clock
                rec.success = True
                rec.message = "host nvidia-smi SM clock fallback"
                rec.program_log += (
                    f"\n# fallback\nAGENT_RESULT_KEY={target}\n"
                    f"AGENT_RESULT_VALUE={smi_clock}\n"
                )
        return rec

    def run(self) -> None:
        BUILD.mkdir(parents=True, exist_ok=True)
        targets: list[str] = self.spec["targets"]
        self._emit(f"Loaded {len(targets)} targets; model={model_name()!r}")

        need_shared_binary = any(is_ncu_metric_style(t) for t in targets)
        binary: Path | None = None
        if need_shared_binary:
            binary = self._ensure_profiling_binary()
            self.binary_path = binary

        for idx, target in enumerate(targets):
            self._emit(f"=== [{idx + 1}/{len(targets)}] {target} ===")
            if is_ncu_metric_style(target):
                assert binary is not None
                rec = self._handle_ncu_metric(idx, target, binary)
            else:
                rec = self._handle_hardware(idx, target)
            self.records.append(rec)
            time.sleep(0.15)

        synthesis = self._synthesize()
        payload: dict[str, Any] = {
            "agent_version": "memxlife-agent-framework-0.3",
            "spec": self.spec["raw"],
            "resolved_executable": str(self.binary_path) if self.binary_path else None,
            "binary_origin": self.binary_origin,
            "model": model_name(),
            "per_target": [
                {
                    "target": r.target,
                    "kind": r.kind,
                    "success": r.success,
                    "message": r.message,
                    "metric_value": r.metric_value,
                    "source_path": r.source_path,
                    "program_log_excerpt": (
                        r.program_log[:6000] + ("..." if len(r.program_log) > 6000 else "")
                    ),
                    "ncu_excerpt": (
                        r.ncu_excerpt[:8000] + ("..." if len(r.ncu_excerpt) > 8000 else "")
                    ),
                }
                for r in self.records
            ],
            "build_log": self.build_log[-250:],
            "synthesis": synthesis,
        }
        OUTPUT_FILE.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._emit(f"Wrote {OUTPUT_FILE}")

    def _synthesize(self) -> dict[str, Any] | str:
        evidence = [
            {
                "target": r.target,
                "kind": r.kind,
                "success": r.success,
                "metric_value": r.metric_value,
                "message": r.message,
                "ncu_excerpt": r.ncu_excerpt[:4000],
                "program_log": r.program_log[:4000],
            }
            for r in self.records
        ]
        tpl = _read_text(PROMPTS / "synthesize_report.txt")
        prompt = tpl.format(
            spec_json=json.dumps(self.spec["raw"], ensure_ascii=False, indent=2),
            evidence_blob=json.dumps(evidence, ensure_ascii=False, indent=2),
        )
        raw = ""
        try:
            raw = chat_completion(
                prompt,
                system_prompt="你只输出 JSON 对象本身，不要 Markdown。",
                temperature=0.1,
            )
            return safe_json_loads(raw)
        except Exception as exc:  # noqa: BLE001
            return {"error": repr(exc), "raw_excerpt": raw[:4000]}


def main() -> None:
    print_target_spec_json()
    if not os.getenv("API_KEY", "").strip():
        OUTPUT_FILE.write_text(
            json.dumps(
                {
                    "error": "API_KEY missing; evaluation should inject API_KEY.",
                    "hint": "Set API_KEY, BASE_URL, BASE_MODEL for full agent behavior.",
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print("WARNING: API_KEY not set; wrote minimal output.json", flush=True)
        return
    AgentFramework().run()


if __name__ == "__main__":
    main()

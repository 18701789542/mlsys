"""OpenAI-compatible chat wrapper with retries and token-limit compatibility."""

from __future__ import annotations

import json
import os
import random
import time
from typing import Any

from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError

from llm.openai_client import client


def model_name() -> str:
    return os.getenv("BASE_MODEL", "").strip() or "gpt-4o-mini"


def _create_chat(
    messages: list[dict[str, str]],
    temperature: float,
    max_out_tokens: int,
    use_completion_cap: bool,
) -> Any:
    kwargs: dict[str, Any] = {
        "model": model_name(),
        "messages": messages,
        "temperature": temperature,
    }
    if use_completion_cap:
        kwargs["max_completion_tokens"] = max_out_tokens
    else:
        kwargs["max_tokens"] = max_out_tokens
    return client.chat.completions.create(**kwargs)


def _is_transient_network(exc: BaseException) -> bool:
    if isinstance(exc, (APIConnectionError, APITimeoutError)):
        return True
    if isinstance(exc, RateLimitError):
        return True
    # httpx / TLS / DNS 等常被包装在 message 里
    em = str(exc).lower()
    return any(
        x in em
        for x in (
            "connection error",
            "connect error",
            "timeout",
            "timed out",
            "temporarily unavailable",
            "eof occurred",
            "ssl",
            "broken pipe",
            "reset by peer",
        )
    )


def chat_completion(
    user_prompt: str,
    system_prompt: str | None = None,
    temperature: float = 0.15,
    max_tokens: int = 8192,
    retries: int | None = None,
) -> str:
    """
    GPT-5.x 等模型不接受 ``max_tokens``，必须使用 ``max_completion_tokens``。
    部分旧网关仍只认 ``max_tokens``。每个重试轮次内依次尝试两种参数，再退避。

    对连接类错误增加退避与默认重试次数（可通过 LLM_CHAT_RETRIES 配置）。
    """
    if retries is None:
        retries = int(os.getenv("LLM_CHAT_RETRIES", "7"))

    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    style = os.getenv("LLM_OUTPUT_TOKENS_STYLE", "").strip().lower()
    if style == "legacy":
        order = (False, True)
    else:
        order = (True, False)

    last_err: Exception | None = None
    for attempt in range(retries):
        for use_completion in order:
            try:
                resp = _create_chat(
                    messages, temperature, max_tokens, use_completion
                )
                return (resp.choices[0].message.content or "").strip()
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                em = str(exc).lower()
                token_mismatch = (
                    "max_tokens" in em
                    and "max_completion_tokens" in em
                    and ("unsupported" in em or "invalid" in em)
                ) or (
                    "unknown parameter" in em
                    and (
                        "max_completion_tokens" in em
                        or "max_tokens" in em
                    )
                )
                if token_mismatch:
                    continue
                # 429 / 5xx：换轮次前不再尝试另一种 token 参数名
                if isinstance(exc, APIStatusError) and exc.status_code in (429, 500, 502, 503, 504):
                    break
                if _is_transient_network(exc):
                    break
                break
        # 指数退避 + 抖动，避免评测环境瞬时断连
        if attempt < retries - 1:
            base = float(os.getenv("LLM_RETRY_BACKOFF_BASE", "2.5"))
            cap = float(os.getenv("LLM_RETRY_BACKOFF_CAP", "90"))
            delay = min(cap, base * (2**attempt) + random.uniform(0, 1.5))
            time.sleep(delay)

    raise RuntimeError(f"LLM chat failed after {retries} attempts: {last_err!r}")


def safe_json_loads(text: str) -> dict[str, Any]:
    t = text.strip()
    if "```" in t:
        start = t.find("```")
        first_nl = t.find("\n", start)
        if first_nl != -1:
            end = t.find("```", first_nl + 1)
            if end != -1:
                t = t[first_nl + 1 : end].strip()
    return json.loads(t)

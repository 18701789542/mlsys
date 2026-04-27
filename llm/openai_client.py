import os
from typing import Any

from openai import OpenAI


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def build_client() -> OpenAI:
    """
    长推理模型（如 deepseek-reasoner）需要更长的 read 阶段；默认拉高整体 timeout。
    可用 OPENAI_HTTP_TIMEOUT 覆盖（秒，传给 OpenAI SDK，由底层 httpx 解释）。
    """
    api_key = os.getenv("API_KEY", "")

    base_url = os.getenv("BASE_URL", "").strip()
    model_l = os.getenv("BASE_MODEL", "").strip().lower()
    if not base_url and "deepseek" in model_l:
        base_url = "https://api.deepseek.com"

    # 单值超时：避免强依赖顶层 httpx 包（部分环境仅有 openai 自带依赖）
    timeout = _env_float("OPENAI_HTTP_TIMEOUT", 720.0)
    max_retries = _env_int("OPENAI_MAX_RETRIES", 5)

    kw: dict[str, Any] = {
        "api_key": api_key,
        "timeout": timeout,
        "max_retries": max_retries,
    }
    if base_url:
        kw["base_url"] = base_url

    return OpenAI(**kw)


client = build_client()

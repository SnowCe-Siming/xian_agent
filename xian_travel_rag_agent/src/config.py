"""Project configuration helpers."""

from __future__ import annotations

import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"

DEFAULT_CHAT_MODEL = "qwen3-max"
DEFAULT_EMBEDDING_MODEL = "text-embedding-v4"
DEFAULT_DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"


def get_qwen_api_key() -> str:
    """Read the Qwen/DashScope API key from local environment variables."""
    return os.getenv("DASHSCOPE_API_KEY") or os.getenv("QWEN_API_KEY") or ""


def get_dashscope_base_url() -> str:
    return os.getenv("DASHSCOPE_BASE_URL", DEFAULT_DASHSCOPE_BASE_URL)


def get_dashscope_verify_ssl() -> bool:
    return os.getenv("DASHSCOPE_VERIFY_SSL", "true").lower() not in {"0", "false", "no"}


def get_frontend_api_base_url() -> str:
    return os.getenv("XIAN_TRAVEL_API_BASE", DEFAULT_API_BASE_URL).rstrip("/")

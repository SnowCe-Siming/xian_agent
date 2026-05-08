"""LangChain-compatible wrappers for Qwen chat and embedding models."""

from __future__ import annotations

import json
from typing import Any, Iterator

import requests
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field
from requests import Response

from .config import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    get_dashscope_base_url,
    get_dashscope_verify_ssl,
    get_qwen_api_key,
)


def _headers(api_key: str) -> dict[str, str]:
    if not api_key:
        raise RuntimeError("未读取到通义千问 API Key，请设置 DASHSCOPE_API_KEY 或 QWEN_API_KEY。")
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def _message_to_openai(message: BaseMessage) -> dict[str, str]:
    if isinstance(message, SystemMessage):
        role = "system"
    elif isinstance(message, HumanMessage):
        role = "user"
    elif isinstance(message, AIMessage):
        role = "assistant"
    else:
        role = getattr(message, "type", "user")
    return {"role": role, "content": str(message.content)}


def _raise_for_bad_response(response: Response) -> None:
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        detail = response.text[:500]
        raise RuntimeError(f"请求 DashScope 失败：{response.status_code} {detail}") from exc


class QwenChatModel(BaseChatModel):
    """Minimal LangChain chat model backed by DashScope's OpenAI-compatible API."""

    model: str = Field(default=DEFAULT_CHAT_MODEL)
    api_key: str = Field(default_factory=get_qwen_api_key)
    base_url: str = Field(default_factory=get_dashscope_base_url)
    verify_ssl: bool = Field(default_factory=get_dashscope_verify_ssl)
    temperature: float = Field(default=0.25)
    timeout: int = Field(default=90)

    @property
    def _llm_type(self) -> str:
        return "qwen_dashscope_compatible"

    def _payload(self, messages: list[BaseMessage], stream: bool, **kwargs: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": kwargs.get("model", self.model),
            "messages": [_message_to_openai(message) for message in messages],
            "temperature": kwargs.get("temperature", self.temperature),
            "stream": stream,
        }
        if stop := kwargs.get("stop"):
            payload["stop"] = stop
        return payload

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        response = requests.post(
            f"{self.base_url.rstrip('/')}/chat/completions",
            headers=_headers(self.api_key),
            json=self._payload(messages, stream=False, stop=stop, **kwargs),
            timeout=self.timeout,
            verify=self.verify_ssl,
        )
        _raise_for_bad_response(response)
        data = response.json()
        content = data["choices"][0]["message"].get("content", "")
        message = AIMessage(
            content=content,
            response_metadata={"model": data.get("model", self.model), "usage": data.get("usage", {})},
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        with requests.post(
            f"{self.base_url.rstrip('/')}/chat/completions",
            headers=_headers(self.api_key),
            json=self._payload(messages, stream=True, stop=stop, **kwargs),
            timeout=self.timeout,
            verify=self.verify_ssl,
            stream=True,
        ) as response:
            _raise_for_bad_response(response)
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                if line.startswith("data: "):
                    line = line[6:]
                if line.strip() == "[DONE]":
                    break
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                delta = data.get("choices", [{}])[0].get("delta", {})
                content = delta.get("content") or ""
                if not content:
                    continue
                chunk = ChatGenerationChunk(message=AIMessageChunk(content=content))
                if run_manager:
                    run_manager.on_llm_new_token(content, chunk=chunk)
                yield chunk


class QwenEmbeddings(Embeddings):
    """LangChain embeddings backed by Qwen text-embedding-v4."""

    def __init__(
        self,
        model: str = DEFAULT_EMBEDDING_MODEL,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: int = 90,
        batch_size: int = 16,
        verify_ssl: bool | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key or get_qwen_api_key()
        self.base_url = base_url or get_dashscope_base_url()
        self.timeout = timeout
        self.batch_size = batch_size
        self.verify_ssl = get_dashscope_verify_ssl() if verify_ssl is None else verify_ssl

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._embed_batch(texts[start : start + self.batch_size]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        response = requests.post(
            f"{self.base_url.rstrip('/')}/embeddings",
            headers=_headers(self.api_key),
            json={"model": self.model, "input": texts},
            timeout=self.timeout,
            verify=self.verify_ssl,
        )
        _raise_for_bad_response(response)
        data = sorted(response.json()["data"], key=lambda item: item.get("index", 0))
        return [item["embedding"] for item in data]

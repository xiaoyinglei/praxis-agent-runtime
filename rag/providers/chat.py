from __future__ import annotations

import json
import re
from typing import Any, TypeVar, cast

from rag.providers.chat_text import extract_json_object
from rag.providers.openai_usage import openai_compatible_text, parse_openai_usage
from rag.schema.llm import LLMProviderResult, LLMUsage

T = TypeVar("T")
_JSON_CODE_FENCE_RE = re.compile(r"^\s*```\s*(?:[A-Za-z0-9_-]+)?\s*(?P<body>.*?)\s*```\s*$", re.DOTALL)


class OpenAICompatibleChatGenerator:
    """Lazy OpenAI-compatible chat client for RAG text and structured output."""

    def close(self) -> None:
        self._client.close()

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        from openai import OpenAI

        self.chat_model_name = model
        self._base_url = base_url
        self._client = OpenAI(
            base_url=base_url,
            api_key=api_key or "not-needed",
            timeout=timeout_seconds,
            max_retries=0,
        )

    def generate_text(self, *, prompt: str, system_prompt: str | None = None, **kwargs: object) -> str:
        return self.generate_text_with_usage(prompt=prompt, system_prompt=system_prompt, **kwargs).value

    def generate_text_with_usage(
        self, *, prompt: str, system_prompt: str | None = None, **kwargs: object
    ) -> LLMProviderResult[str]:
        system_instructions = kwargs.pop("system_instructions", None)
        if system_prompt is None and isinstance(system_instructions, str):
            system_prompt = system_instructions
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        response = self._client.chat.completions.create(model=self.chat_model_name, messages=messages, **kwargs)  # type: ignore[call-overload]
        content = response.choices[0].message.content
        return LLMProviderResult(value=openai_compatible_text(content), usage=_openai_response_usage(response))

    def generate_structured(
        self, *, prompt: str, schema: type[T], system_prompt: str | None = None, **kwargs: object
    ) -> T:
        return self.generate_structured_with_usage(
            prompt=prompt, schema=schema, system_prompt=system_prompt, **kwargs
        ).value

    def generate_structured_with_usage(
        self, *, prompt: str, schema: type[T], system_prompt: str | None = None, **kwargs: object
    ) -> LLMProviderResult[T]:
        schema_json = json.dumps(cast(Any, schema).model_json_schema(), ensure_ascii=False)
        structured_prompt = (
            f"Return ONLY valid JSON matching this schema.\n\nJSON schema:\n{schema_json}\n\nUser task:\n{prompt}"
        )
        generated = self.generate_text_with_usage(
            prompt=structured_prompt,
            system_prompt=system_prompt,
            **kwargs,
        )
        raw = extract_json_object(_strip_json_code_fence(generated.value)).strip()
        try:
            value = schema.model_validate(json.loads(raw))  # type: ignore[attr-defined]
        except json.JSONDecodeError as exc:
            raise RuntimeError("OpenAI-compatible structured fallback returned invalid JSON") from exc
        return LLMProviderResult(value=value, usage=generated.usage)

    def __repr__(self) -> str:
        return f"OpenAICompatibleChatGenerator(model={self.chat_model_name!r}, base_url={self._base_url!r})"


def _strip_json_code_fence(text: str) -> str:
    match = _JSON_CODE_FENCE_RE.match(text)
    return match.group("body") if match else text


def _openai_response_usage(response: object) -> LLMUsage | None:
    normalized = parse_openai_usage(response)
    if normalized is None:
        return None
    usage = getattr(response, "usage", None)
    details = getattr(usage, "completion_tokens_details", None)
    return normalized.model_copy(update={"reasoning_tokens": int(getattr(details, "reasoning_tokens", 0) or 0)})

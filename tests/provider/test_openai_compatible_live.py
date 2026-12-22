from __future__ import annotations

import os

import pytest

from rag.providers.chat import OpenAICompatibleChatGenerator
from rag.providers.llm_gateway import LLMGateway
from rag.schema.llm import LLMCallStage

_BASE_URL = os.environ.get("RAG_TEST_OPENAI_BASE_URL")
_MODEL = os.environ.get("RAG_TEST_OPENAI_MODEL")
_API_KEY = os.environ.get("RAG_TEST_OPENAI_API_KEY")

pytestmark = pytest.mark.skipif(
    not (_BASE_URL and _MODEL),
    reason=("set RAG_TEST_OPENAI_BASE_URL and RAG_TEST_OPENAI_MODEL to run live OpenAI-compatible tests"),
)


class _WhitespaceTokenAccounting:
    def count(self, text: str) -> int:
        return len(text.split())

    def clip(
        self,
        text: str,
        token_budget: int,
        *,
        add_ellipsis: bool = False,
    ) -> str:
        words = text.split()[:token_budget]
        clipped = " ".join(words)
        if add_ellipsis and len(words) < len(text.split()):
            return clipped + "..."
        return clipped


def _live_gateway() -> LLMGateway:
    assert _BASE_URL is not None
    assert _MODEL is not None
    return LLMGateway(
        generator=OpenAICompatibleChatGenerator(
            model=_MODEL,
            base_url=_BASE_URL,
            api_key=_API_KEY,
        ),
        token_accounting=_WhitespaceTokenAccounting(),
        model_context_tokens=32_768,
    )



@pytest.mark.anyio
async def test_live_text_completion() -> None:
    result = await _live_gateway().agenerate_text(
        stage=LLMCallStage.RAG_ANSWER, prompt="Reply with: live adapter ok",
        kwargs={"max_tokens": 32, "temperature": 0.0},
    )
    assert result.value.strip()
    assert result.usage.usage_source == "provider"

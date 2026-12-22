from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Protocol
from uuid import uuid4

from pydantic import BaseModel

from rag.providers.quota import (
    ProviderQuotaGate,
    ProviderQuotaPreflightError,
    acquire_provider_quota,
)
from rag.schema.llm import (
    DEFAULT_LLM_STAGE_BUDGETS,
    LLMCallResult,
    LLMCallStage,
    LLMProviderResult,
    LLMStageBudget,
    LLMUsage,
)


class TokenAccounting(Protocol):
    def count(self, text: str) -> int: ...

    def clip(
        self,
        text: str,
        token_budget: int,
        *,
        add_ellipsis: bool = False,
    ) -> str: ...


class AsyncBudgetLedger(Protocol):
    async def reserve(self, lease_id: str, amount: int) -> bool: ...
    async def commit(self, lease_id: str, actual: int) -> int: ...
    async def refund(self, lease_id: str) -> int: ...


_ACTIVE_LLM_BUDGET_LEDGER: ContextVar[AsyncBudgetLedger | None] = ContextVar(
    "active_llm_budget_ledger",
    default=None,
)


def current_llm_budget_ledger() -> AsyncBudgetLedger | None:
    return _ACTIVE_LLM_BUDGET_LEDGER.get()


@contextmanager
def llm_budget_scope(
    ledger: AsyncBudgetLedger | None,
) -> Iterator[None]:
    token = _ACTIVE_LLM_BUDGET_LEDGER.set(ledger)
    try:
        yield
    finally:
        _ACTIVE_LLM_BUDGET_LEDGER.reset(token)


class LLMGatewayError(RuntimeError):
    pass


class LLMContextOverflowError(LLMGatewayError):
    def __init__(
        self,
        *,
        stage: LLMCallStage,
        input_tokens: int,
        max_input_tokens: int,
    ) -> None:
        super().__init__(f"{stage.value} input uses {input_tokens} tokens; maximum is {max_input_tokens}")
        self.stage = stage
        self.input_tokens = input_tokens
        self.max_input_tokens = max_input_tokens


class LLMBudgetExceededError(LLMGatewayError):
    def __init__(self, *, stage: LLMCallStage, required_tokens: int) -> None:
        super().__init__(f"Insufficient LLM token budget for {stage.value}; required reservation is {required_tokens}")
        self.stage = stage
        self.required_tokens = required_tokens


class LLMGateway:
    def __init__(
        self,
        *,
        generator: object,
        token_accounting: TokenAccounting,
        model_context_tokens: int,
        stage_budgets: Mapping[LLMCallStage, LLMStageBudget] | None = None,
        provider: str = "",
        model: str = "",
        provider_quota_gate: ProviderQuotaGate | None = None,
    ) -> None:
        if model_context_tokens <= 0:
            raise ValueError("model_context_tokens must be positive")
        self._generator = generator
        self._token_accounting = token_accounting
        self._model_context_tokens = model_context_tokens
        self._stage_budgets = dict(stage_budgets or DEFAULT_LLM_STAGE_BUDGETS)
        self._provider, self._model = provider, model
        self._provider_quota_gate = provider_quota_gate

    @property
    def model_context_tokens(self) -> int:
        return self._model_context_tokens

    @property
    def token_accounting(self) -> TokenAccounting:
        return self._token_accounting

    def stage_budget(self, stage: LLMCallStage) -> LLMStageBudget:
        return self._stage_budget(stage).model_copy()

    def effective_stage_budget(
        self,
        stage: LLMCallStage,
        *,
        kwargs: Mapping[str, Any] | None = None,
    ) -> LLMStageBudget:
        budget = self._stage_budget(stage)
        max_output_tokens = self._effective_max_output_tokens(
            budget,
            kwargs=kwargs,
        )

        hard_input = self._model_context_tokens - max_output_tokens - budget.safety_margin_tokens
        max_input_tokens = hard_input if budget.max_input_tokens is None else min(budget.max_input_tokens, hard_input)
        if max_input_tokens <= 0:
            raise ValueError(f"No input budget remains for {stage.value} after reserving output and safety margin")
        return budget.model_copy(
            update={
                "max_input_tokens": max_input_tokens,
                "max_output_tokens": max_output_tokens,
            }
        )

    async def agenerate_text(
        self,
        *,
        stage: LLMCallStage,
        prompt: str,
        ledger: AsyncBudgetLedger | None = None,
        lease_id: str | None = None,
        kwargs: Mapping[str, Any] | None = None,
    ) -> LLMCallResult[str]:

        return await self._generate(
            stage, prompt, kwargs, ledger, lease_id, lambda options: self._invoke_text(prompt, options)
        )

    async def agenerate_structured[T: BaseModel](
        self,
        *,
        stage: LLMCallStage,
        prompt: str,
        schema: type[T],
        ledger: AsyncBudgetLedger | None = None,
        lease_id: str | None = None,
        kwargs: Mapping[str, Any] | None = None,
    ) -> LLMCallResult[T]:

        return await self._generate(
            stage,
            structured_accounted_prompt(prompt, schema),
            kwargs,
            ledger,
            lease_id,
            lambda options: self._invoke_structured(prompt, schema, options),
        )

    async def _generate[T: str | BaseModel](
        self,
        stage: LLMCallStage,
        prompt: str,
        kwargs: Mapping[str, Any] | None,
        ledger: AsyncBudgetLedger | None,
        lease_id: str | None,
        invoke: Callable[[dict[str, Any]], LLMProviderResult[T]],
    ) -> LLMCallResult[T]:
        ledger = ledger if ledger is not None else current_llm_budget_ledger()
        _, options, tokens, reservation = self._prepare_call(stage=stage, prompt=prompt, kwargs=kwargs)
        lease = lease_id or f"{stage.value}:{uuid4().hex}"
        if ledger is not None and not await ledger.reserve(lease, reservation):
            raise LLMBudgetExceededError(stage=stage, required_tokens=reservation)
        try:
            if self._provider_quota_gate is not None:
                await acquire_provider_quota(
                    self._provider_quota_gate,
                    provider=self._provider,
                    model=self._model,
                    requested_tokens=reservation,
                )
            response = await asyncio.to_thread(invoke, options)
            result = self._result(stage, tokens, response)
        except BaseException:
            if ledger is not None:
                await ledger.refund(lease)
            raise
        if ledger is not None:
            await ledger.commit(lease, result.usage.total_tokens)
        return result

    def _result[T: str | BaseModel](
        self,
        stage: LLMCallStage,
        tokens: int,
        response: LLMProviderResult[T],
    ) -> LLMCallResult[T]:
        value = response.value
        usage = response.usage or LLMUsage(
            input_tokens=tokens,
            output_tokens=self._token_accounting.count(value if isinstance(value, str) else value.model_dump_json()),
            source="tokenizer_estimate",
        )
        return LLMCallResult(value=value, usage=usage, stage=stage)

    def _check_sync_quota(self) -> None:
        if self._provider_quota_gate is not None:
            raise ProviderQuotaPreflightError("provider quota requires asynchronous generation")

    def generate_text(
        self,
        *,
        stage: LLMCallStage,
        prompt: str,
        kwargs: Mapping[str, Any] | None = None,
    ) -> LLMCallResult[str]:
        self._check_sync_quota()
        _, call_kwargs, input_tokens, _ = self._prepare_call(
            stage=stage,
            prompt=prompt,
            kwargs=kwargs,
        )
        provider_result = self._invoke_text(prompt, call_kwargs)
        return self._result(stage, input_tokens, provider_result)

    def generate_structured[T: BaseModel](
        self,
        *,
        stage: LLMCallStage,
        prompt: str,
        schema: type[T],
        kwargs: Mapping[str, Any] | None = None,
    ) -> LLMCallResult[T]:
        accounted_prompt = structured_accounted_prompt(prompt, schema)
        self._check_sync_quota()
        _, call_kwargs, input_tokens, _ = self._prepare_call(
            stage=stage,
            prompt=accounted_prompt,
            kwargs=kwargs,
        )
        provider_result = self._invoke_structured(
            prompt,
            schema,
            call_kwargs,
        )
        return self._result(stage, input_tokens, provider_result)

    def _stage_budget(self, stage: LLMCallStage) -> LLMStageBudget:

        try:
            return self._stage_budgets[stage]
        except KeyError as exc:
            raise ValueError(f"No LLM stage budget configured for {stage.value}") from exc

    def _prepare_call(
        self,
        *,
        stage: LLMCallStage,
        prompt: str,
        kwargs: Mapping[str, Any] | None,
    ) -> tuple[LLMStageBudget, dict[str, Any], int, int]:
        budget = self.effective_stage_budget(stage, kwargs=kwargs)
        call_kwargs = dict(kwargs or {})
        max_output_tokens = budget.max_output_tokens
        call_kwargs["max_tokens"] = max_output_tokens

        max_input_tokens = budget.max_input_tokens
        assert max_input_tokens is not None  # effective_stage_budget resolves optional caps
        count = getattr(self._token_accounting, "count_for_budget", None) or self._token_accounting.count
        input_tokens = count(prompt)
        if input_tokens > max_input_tokens:
            raise LLMContextOverflowError(
                stage=stage,
                input_tokens=input_tokens,
                max_input_tokens=max_input_tokens,
            )
        return (
            budget,
            call_kwargs,
            input_tokens,
            input_tokens + max_output_tokens,
        )

    @staticmethod
    def _effective_max_output_tokens(
        budget: LLMStageBudget,
        *,
        kwargs: Mapping[str, Any] | None,
    ) -> int:
        requested_output = (kwargs or {}).get("max_tokens")
        if isinstance(requested_output, int) and requested_output > 0:
            return min(budget.max_output_tokens, requested_output)
        return budget.max_output_tokens

    def _invoke_text(
        self,
        prompt: str,
        kwargs: dict[str, Any],
    ) -> LLMProviderResult[str]:
        with_usage = getattr(self._generator, "generate_text_with_usage", None)
        if callable(with_usage):
            result = with_usage(prompt=prompt, **kwargs)
            if isinstance(result, LLMProviderResult):
                return result
            raise TypeError("generate_text_with_usage must return LLMProviderResult")

        generate_text = getattr(self._generator, "generate_text", None)
        if callable(generate_text):
            return LLMProviderResult(value=str(generate_text(prompt=prompt, **kwargs)))

        chat = getattr(self._generator, "chat", None)
        if callable(chat):
            return LLMProviderResult(value=str(chat(prompt, **kwargs)))

        raise RuntimeError("Configured generator cannot generate text")

    def _invoke_structured[T: BaseModel](
        self,
        prompt: str,
        schema: type[T],
        kwargs: dict[str, Any],
    ) -> LLMProviderResult[T]:
        with_usage = getattr(self._generator, "generate_structured_with_usage", None)
        if callable(with_usage):
            result = with_usage(prompt=prompt, schema=schema, **kwargs)
            if isinstance(result, LLMProviderResult):
                return LLMProviderResult(
                    value=schema.model_validate(result.value),
                    usage=result.usage,
                )
            raise TypeError("generate_structured_with_usage must return LLMProviderResult")

        generate_structured = getattr(self._generator, "generate_structured", None)
        if callable(generate_structured):
            return LLMProviderResult(
                value=schema.model_validate(generate_structured(prompt=prompt, schema=schema, **kwargs))
            )
        raise RuntimeError("Configured generator cannot generate structured output")


def structured_accounted_prompt(
    prompt: str,
    schema: type[BaseModel],
) -> str:
    schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    return f"{prompt}\n\nJSON schema:\n{schema_json}"

"""测量 build_request 定型的请求。

tiktoken 可用时返回 ``bpe``;加载失败/离线/未知模型一律退回
``len(text) // 4 + 1`` 并如实标注 ``heuristic``——估算来源必须可审计,
不得把启发式冒充成 BPE。编码器实例按 tokenizer 模型 LRU 缓存(最多 8 个),
``threading.Lock`` 保护;加载在锁外进行,避免网络 I/O 阻塞其他线程。加载失败
的 key 进同样有界的负缓存:离线时后续测量直接走启发式,不会每次重试网络。

已知模型模板直接测量序列化器交给提供商的消息和工具。
其他请求仍用 ``WireRequest.serialized_json`` 做通用估算。
"""

from __future__ import annotations

import gzip
import threading
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import tiktoken
from tokenizers import Tokenizer  # type: ignore[import-untyped]

from praxis.adapters.models._deepseek_v41_vendor import encode_messages
from praxis.protocol.models import WireRequest

DEEPSEEK_FLASH_TEMPLATE = "deepseek-v4.1-flash-1017"
_DEEPSEEK_EFFORT_ALIASES = {
    "minimal": "low", "medium": "high", "xhigh": "high", "ultra": "max",
}
_DEFAULT_ENCODER_NAME = "o200k_base"
_HEURISTIC_CHARS_PER_TOKEN = 4
_MAX_ENCODER_CACHE = 8

# tokenizer_model / 默认编码名 → tiktoken 编码器实例(LRU,末尾最新)。
_ENCODER_CACHE: OrderedDict[str, Any] = OrderedDict()
# 负缓存:已知加载失败的 key。离线时避免每次测量都重试一次网络下载;
# 与正缓存同样有界(共用 _MAX_ENCODER_CACHE 的 LRU 上限)。
_UNAVAILABLE_ENCODERS: OrderedDict[str, None] = OrderedDict()
_ENCODER_CACHE_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class TokenMeasurement:
    """一次文本测量的结果;``source`` 让调用方区分真实 BPE 与启发式。"""

    count: int
    source: Literal["prompt_template", "bpe", "heuristic"]


def deepseek_thinking_mode(payload: dict[str, Any]) -> Literal["thinking", "chat"]:
    options = {**payload, **payload.get("extra_body", {})}
    thinking = options.get("thinking")
    if isinstance(thinking, dict):
        return "chat" if thinking.get("type") == "disabled" else "thinking"
    return "chat" if options.get("reasoning_effort") == "none" else "thinking"


@lru_cache(maxsize=1)
def _deepseek_tokenizer() -> Tokenizer:
    asset = Path(__file__).with_name("_model_data") / "deepseek_v41_flash_1017_tokenizer.json.gz"
    with gzip.open(asset, "rt", encoding="utf-8") as file:
        return Tokenizer.from_str(file.read())


def count_deepseek_prompt(payload: dict[str, Any]) -> int:
    """Use the pinned chat template on the same messages and tools sent to DeepSeek."""
    messages = [dict(message) for message in payload["messages"]]
    options = {**payload, **payload.get("extra_body", {})}
    tools = payload.get("tools")
    response_format = options.get("response_format")
    if tools or response_format:
        if not messages or messages[0]["role"] != "system":
            messages.insert(0, {"role": "system", "content": ""})
        if tools:
            messages[0]["tools"] = tools
        if response_format:
            messages[0]["response_format"] = response_format
    mode = deepseek_thinking_mode(payload)
    effort = options.get("reasoning_effort") if mode == "thinking" else None
    if isinstance(effort, str):
        effort = _DEEPSEEK_EFFORT_ALIASES.get(effort, effort)
        if effort == "none":
            effort = None
    prompt = encode_messages(messages, thinking_mode=mode, reasoning_effort=effort)
    return len(_deepseek_tokenizer().encode(prompt, add_special_tokens=False).ids)


def _load_encoder(tokenizer_model: str | None) -> Any:
    """加载编码器(不缓存);任何失败由 ``count_text_tokens`` 统一兜底。"""
    if tokenizer_model is None:
        return tiktoken.get_encoding(_DEFAULT_ENCODER_NAME)
    try:
        return tiktoken.encoding_for_model(tokenizer_model)
    except KeyError:
        # 有些配置直接给 encoding 名(如 o200k_base),不是模型名。
        return tiktoken.get_encoding(tokenizer_model)


def _get_encoder(tokenizer_model: str | None) -> Any:
    """取缓存编码器;未命中时加载,失败进有界负缓存(离线不反复重试)。"""
    key = tokenizer_model or _DEFAULT_ENCODER_NAME
    with _ENCODER_CACHE_LOCK:
        if key in _UNAVAILABLE_ENCODERS:
            _UNAVAILABLE_ENCODERS.move_to_end(key)
            raise RuntimeError(f"tokenizer encoder unavailable: {key}")
        cached = _ENCODER_CACHE.get(key)
        if cached is not None:
            _ENCODER_CACHE.move_to_end(key)
            return cached
    try:
        encoder = _load_encoder(tokenizer_model)
    except Exception:
        with _ENCODER_CACHE_LOCK:
            _UNAVAILABLE_ENCODERS[key] = None
            _UNAVAILABLE_ENCODERS.move_to_end(key)
            while len(_UNAVAILABLE_ENCODERS) > _MAX_ENCODER_CACHE:
                _UNAVAILABLE_ENCODERS.popitem(last=False)
        raise
    with _ENCODER_CACHE_LOCK:
        _ENCODER_CACHE[key] = encoder
        _ENCODER_CACHE.move_to_end(key)
        while len(_ENCODER_CACHE) > _MAX_ENCODER_CACHE:
            _ENCODER_CACHE.popitem(last=False)
    return encoder


def count_text_tokens(text: str, *, tokenizer_model: str | None = None) -> TokenMeasurement:
    """唯一文本估算入口:tiktoken 失败绝不抛穿,退回有界启发式。"""
    try:
        encoder = _get_encoder(tokenizer_model)
        count = len(encoder.encode(text, disallowed_special=()))
        return TokenMeasurement(count=count, source="bpe")
    except Exception:  # noqa: BLE001 — 离线/缺资源/未知模型都必须可继续运行
        return TokenMeasurement(
            count=len(text) // _HEURISTIC_CHARS_PER_TOKEN + 1, source="heuristic"
        )


def measure_request(req: WireRequest) -> TokenMeasurement:
    """Read the adapter's prompt measurement or estimate from the serialized request."""
    if req.prompt_tokens is not None:
        return TokenMeasurement(req.prompt_tokens, "prompt_template")
    return count_text_tokens(req.serialized_json, tokenizer_model=req.tokenizer_model)


__all__ = ["TokenMeasurement", "count_text_tokens", "measure_request"]

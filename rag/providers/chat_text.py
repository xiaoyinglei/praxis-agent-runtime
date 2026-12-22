"""Chat templates and response text shared by local generators."""

import re


def render_chat_prompt(tokenizer: object, prompt: str) -> str:
    apply_chat_template = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_chat_template):
        preferred_calls = (
            {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False},
            {"tokenize": False, "add_generation_prompt": True},
        )
        for kwargs in preferred_calls:
            try:
                rendered = apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    **kwargs,
                )
            except Exception:
                continue
            if isinstance(rendered, str) and rendered.strip():
                return rendered
    return prompt


def normalize_chat_text(text: str) -> str:
    normalized = re.sub(
        r"<think>\s*.*?\s*</think>\s*",
        "",
        text,
        flags=re.DOTALL,
    ).strip()
    return normalized or text.strip()


def extract_json_object(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and start < end:
        return stripped[start : end + 1]

    return stripped

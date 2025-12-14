"""Utility for polite text rewriting before sending messages."""

import os
from typing import Any

from openai import OpenAI


DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen3-max"
DEFAULT_TIMEOUT = 10.0


def _get_bool_env(var_name: str, default: bool = True) -> bool:
    value = os.getenv(var_name)
    if value is None:
        return default
    return value.lower() not in {"0", "false", "no", "off"}


def _extract_context_snippet(context: dict[str, Any] | None) -> str:
    if not context:
        return "(无可用上下文)"

    recent_messages = context.get("recent_messages")
    if not isinstance(recent_messages, list):
        return str(context)

    snippets: list[str] = []
    for item in recent_messages:
        if isinstance(item, str):
            snippet = item.strip()
        elif isinstance(item, dict):
            role = item.get("role", "")
            content = item.get("content", "")
            if isinstance(content, list):
                text_parts = [
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict)
                    and part.get("type") == "text"
                    and part.get("text")
                ]
                content = " ".join(text_parts)
            snippet = f"{role}: {content}" if content else str(item)
        else:
            snippet = str(item)

        if snippet:
            snippets.append(snippet)

    if not snippets:
        return "(无可用上下文)"

    return "\n".join(snippets[-5:])


def rewrite(text: str, context: dict[str, Any] | None = None) -> str:
    """Rewrite text politely using DashScope before sending.

    Falls back to returning the original text on any failure.
    """

    if not _get_bool_env("REWRITE_ENABLED", True):
        return text

    api_key = os.getenv("REWRITE_API_KEY")
    if not api_key:
        return text

    base_url = os.getenv("REWRITE_BASE_URL", DEFAULT_BASE_URL)
    model = os.getenv("REWRITE_MODEL", DEFAULT_MODEL)
    try:
        timeout = float(os.getenv("REWRITE_TIMEOUT", str(DEFAULT_TIMEOUT)))
    except ValueError:
        timeout = DEFAULT_TIMEOUT

    system_prompt = (
        "你是一名负责润色的助手，只能在不改变原意的前提下调整措辞和语气，"
        "使文本更礼貌、更圆滑。严禁新增或编造任何事实、承诺或信息，"
        "禁止提及任何AI、系统或提示词。如果内容已合适，可直接原样返回。"
    )

    context_snippet = _extract_context_snippet(context)
    user_prompt = (
        "请润色下述即将发送的文本，使其表达更礼貌自然，但保持原意：\n\n"
        f"待发送文本：{text}\n\n"
        f"最近上下文：\n{context_snippet}"
    )

    try:
        client = OpenAI(base_url=base_url, api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            timeout=timeout,
        )

        if not response or not response.choices:
            return text

        content = response.choices[0].message.content
        return content.strip() if content else text
    except Exception:
        return text

"""Minimal OpenAI-compatible chat client (DeepSeek / Qwen / vLLM / OpenAI).

No SDK dependency: one POST per call, defensive JSON extraction, hard budget.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from .config import Config
from .llm_cache import LLMCache
from .utils import log

USER_AGENT = "paper-radar/0.1"


class LLMError(RuntimeError):
    pass


class BudgetExceeded(LLMError):
    pass


def extract_json(text: str) -> Any:
    """Pull the first complete JSON object/array out of a model response."""
    if not text:
        raise LLMError("empty response")
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.+?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except ValueError:
        pass

    start = None
    opening = None
    for idx, ch in enumerate(text):
        if ch in "{[":
            start = idx
            opening = ch
            break
    if start is None:
        raise LLMError("no JSON found in response")
    closing = "}" if opening == "{" else "]"
    depth = 0
    in_str = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == opening:
            depth += 1
        elif ch == closing:
            depth -= 1
            if depth == 0:
                return json.loads(text[start : idx + 1])
    raise LLMError("unbalanced JSON in response")


class LLM:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.base_url = str(cfg.p("llm.base_url", "") or "").rstrip("/")
        self.api_key_env = str(cfg.p("llm.api_key_env", "DEEPSEEK_API_KEY") or "")
        self.api_key = os.environ.get(self.api_key_env, "").strip()
        self.enabled = bool(cfg.p("llm.enabled", True))
        self.max_calls = int(cfg.p("llm.max_calls_per_run", 40) or 40)
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.last_error = ""
        self.prompt_version = str(cfg.p("llm.prompt_version", "v1") or "v1")
        self.cache = LLMCache(
            cfg.cache_dir / "llm",
            enabled=bool(cfg.p("llm.cache_enabled", True)),
        )

    # ------------------------------------------------------------------
    @property
    def available(self) -> bool:
        return bool(self.enabled and self.api_key and self.base_url)

    def reason_unavailable(self) -> str:
        if not self.enabled:
            return "llm.enabled = false"
        if not self.api_key:
            return f"未设置环境变量 {self.api_key_env}"
        if not self.base_url:
            return "未配置 llm.base_url"
        return ""

    def model_for(self, role: str) -> str:
        override = str(self.cfg.p(f"llm.models.{role}", "") or "").strip()
        return override or str(self.cfg.p("llm.model", "deepseek-chat"))

    def _chat_once(self, messages: List[Dict[str, str]], model: str, max_tokens: int, json_mode: bool) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": float(self.cfg.p("llm.temperature", 0.2) or 0.2),
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": USER_AGENT,
            },
            method="POST",
        )
        timeout = int(self.cfg.p("llm.timeout_sec", 150) or 150)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw)

    def chat(
        self,
        messages: List[Dict[str, str]],
        role: str = "scoring",
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
        retries: int = 2,
    ) -> str:
        if not self.available:
            raise LLMError(self.reason_unavailable() or "LLM unavailable")
        if self.calls >= self.max_calls:
            raise BudgetExceeded(f"已达单次运行调用上限 {self.max_calls}")

        model = self.model_for(role)
        tokens = int(max_tokens or self.cfg.p("llm.max_tokens", 2600) or 2600)
        last: Optional[Exception] = None
        for attempt in range(retries + 1):
            try:
                self.calls += 1
                data = self._chat_once(messages, model, tokens, json_mode)
                usage = data.get("usage") or {}
                self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                self.completion_tokens += int(usage.get("completion_tokens") or 0)
                choices = data.get("choices") or []
                if not choices:
                    raise LLMError(f"响应中没有 choices: {str(data)[:200]}")
                content = (choices[0].get("message") or {}).get("content") or ""
                if not content.strip():
                    raise LLMError("模型返回空内容")
                return content
            except BudgetExceeded:
                raise
            except Exception as exc:  # noqa: BLE001 - network/quota/format
                last = exc
                self.last_error = str(exc)
                if attempt < retries:
                    wait = 2 * (attempt + 1)
                    log(f"  LLM 调用失败（{exc}），{wait}s 后重试")
                    time.sleep(wait)
        raise LLMError(f"LLM 调用失败：{last}")

    def chat_json(self, messages: List[Dict[str, str]], role: str = "scoring", max_tokens: Optional[int] = None) -> Any:
        content = self.chat(messages, role=role, max_tokens=max_tokens, json_mode=True)
        return extract_json(content)


def build_client(cfg: Config) -> LLM:
    return LLM(cfg)

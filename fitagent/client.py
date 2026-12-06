"""OpenAI-compatible streaming client with native and <tool_call> fallback parsing."""

from __future__ import annotations

import json
import re
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class LlmResponse:
    content: str
    tool_calls: List[ToolCallRequest] = field(default_factory=list)
    tokens_generated: int = 0
    elapsed_sec: float = 0.0
    tok_per_sec: float = 0.0
    model_reported: str = ""


_TOOL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse_fallback_tool_calls(text: str) -> List[ToolCallRequest]:
    calls: List[ToolCallRequest] = []
    for idx, m in enumerate(_TOOL_TAG_RE.finditer(text)):
        try:
            obj = json.loads(m.group(1))
            name = str(obj.get("name", "")).strip()
            args = obj.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if name and isinstance(args, dict):
                calls.append(ToolCallRequest(id=f"fallback_{idx}", name=name, arguments=args))
        except Exception:
            continue
    return calls


class LlmClient:
    def __init__(
        self,
        api_base: str = "http://127.0.0.1:8080/v1",
        model: str = "local-model",
        api_key: str = "sk-local",
        temperature: float = 0.2,
        max_tokens: int = 2048,
        enable_thinking: bool = True,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking

    def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        on_token: Optional[Callable[[str, float, int], None]] = None,
    ) -> LlmResponse:
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if not self.enable_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}

        req = urllib.request.Request(
            f"{self.api_base}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if ("127.0.0.1" in self.api_base or "localhost" in self.api_base)
            else urllib.request.build_opener()
        )

        t0 = time.perf_counter()
        first_tok_t: Optional[float] = None
        content_parts: List[str] = []
        raw_tc: Dict[int, Dict[str, str]] = {}
        chunk_count = 0
        reported_tokens = 0
        reported_tps = 0.0
        reported_model = self.model

        with opener.open(req, timeout=300) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    evt = json.loads(payload)
                except Exception:
                    continue

                if evt.get("model"):
                    reported_model = str(evt["model"])

                timings = evt.get("timings")
                if isinstance(timings, dict) and timings.get("predicted_per_second"):
                    reported_tps = float(timings["predicted_per_second"])
                    if timings.get("predicted_n"):
                        reported_tokens = int(timings["predicted_n"])
                usage = evt.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens"):
                    reported_tokens = int(usage["completion_tokens"])

                choices = evt.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}

                think_piece = delta.get("reasoning_content")
                if think_piece:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunk_count += 1
                    gen_elapsed = max(0.05, time.perf_counter() - first_tok_t)
                    if on_token:
                        on_token(think_piece, round(chunk_count / gen_elapsed, 2), chunk_count)

                piece = delta.get("content")
                if piece:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunk_count += 1
                    content_parts.append(piece)
                    gen_elapsed = max(0.05, time.perf_counter() - first_tok_t)
                    if on_token:
                        on_token(piece, round(chunk_count / gen_elapsed, 2), chunk_count)

                for tc in delta.get("tool_calls") or []:
                    idx = int(tc.get("index", 0))
                    slot = raw_tc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc.get("id"):
                        slot["id"] = str(tc["id"])
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        slot["arguments"] += str(fn["arguments"])

        total_elapsed = max(0.01, time.perf_counter() - (first_tok_t or t0))
        final_tokens = reported_tokens or chunk_count
        final_tps = round(reported_tps or (final_tokens / total_elapsed), 2)
        full_text = "".join(content_parts)

        parsed_calls: List[ToolCallRequest] = []
        for idx in sorted(raw_tc.keys()):
            slot = raw_tc[idx]
            try:
                args = json.loads(slot["arguments"] or "{}")
            except Exception:
                args = {"_raw": slot["arguments"]}
            parsed_calls.append(
                ToolCallRequest(
                    id=slot["id"] or f"call_{idx}",
                    name=slot["name"],
                    arguments=args if isinstance(args, dict) else {"value": args},
                )
            )

        if not parsed_calls and full_text:
            parsed_calls = parse_fallback_tool_calls(full_text)

        return LlmResponse(
            content=full_text,
            tool_calls=parsed_calls,
            tokens_generated=final_tokens,
            elapsed_sec=round(total_elapsed, 2),
            tok_per_sec=final_tps,
            model_reported=reported_model,
        )

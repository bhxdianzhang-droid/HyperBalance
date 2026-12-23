from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, RateLimitError

from hyperbalance.config import LLMConfig


@dataclass
class TokenStats:

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    num_calls: int = 0
    total_latency_s: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add(self, other: "TokenStats") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.cached_tokens += other.cached_tokens
        self.reasoning_tokens += other.reasoning_tokens
        self.num_calls += other.num_calls
        self.total_latency_s += other.total_latency_s

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cached_tokens": self.cached_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "num_calls": self.num_calls,
            "total_latency_s": round(self.total_latency_s, 4),
        }


@dataclass
class LLMResponse:

    content: str
    reasoning_content: str = ""
    truncated_thinking: bool = False
    stats: TokenStats = field(default_factory=TokenStats)


class AsyncLLMClient:

    def __init__(self, config: Optional[LLMConfig] = None, api_key: Optional[str] = None) -> None:
        self.config = config or LLMConfig()
        resolved_key = api_key or self.config.resolve_api_key()
        self._client = AsyncOpenAI(
            api_key=resolved_key,
            base_url=self.config.base_url,
            timeout=self.config.timeout_s,
            max_retries=0,
            default_headers={"Accept-Encoding": "gzip"},
        )
        self._semaphore = asyncio.Semaphore(self.config.max_concurrency)
        self.global_stats = TokenStats()

    async def complete(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        thinking_mode: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
    ) -> LLMResponse:
        temp = self.config.temperature if temperature is None else temperature
        max_tok = self.config.max_tokens if max_tokens is None else max_tokens
        mode = self.config.thinking_mode if thinking_mode is None else thinking_mode
        effort = self.config.reasoning_effort if reasoning_effort is None else reasoning_effort

        kwargs: Dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": max_tok,
        }

        is_deepseek = "deepseek" in self.config.model.lower() or "deepseek" in self.config.base_url.lower()
        if is_deepseek:
            if mode == "disabled":
                kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
                kwargs["temperature"] = temp
            elif mode == "enabled":
                kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
                kwargs["reasoning_effort"] = effort
            else:
                kwargs["temperature"] = temp
        else:
            kwargs["temperature"] = temp

        last_exc: Optional[Exception] = None
        for attempt in range(self.config.max_retries + 1):
            t0 = time.perf_counter()
            try:
                async with self._semaphore:
                    resp = await self._client.chat.completions.create(**kwargs)
                dt = time.perf_counter() - t0
                choice = resp.choices[0].message
                content = (choice.content or "").strip()
                reasoning = (getattr(choice, "reasoning_content", None) or "").strip()
                truncated_thinking = False
                if not content and reasoning:

                    truncated_thinking = True
                    content = reasoning[-600:].strip()

                usage = resp.usage
                p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                p_details = getattr(usage, "prompt_tokens_details", None)
                c_details = getattr(usage, "completion_tokens_details", None)
                cached = int(getattr(p_details, "cached_tokens", 0) or 0) if p_details else 0
                r_tok = int(getattr(c_details, "reasoning_tokens", 0) or 0) if c_details else 0

                stats = TokenStats(
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    cached_tokens=cached,
                    reasoning_tokens=r_tok,
                    num_calls=1,
                    total_latency_s=dt,
                )
                self.global_stats.add(stats)
                return LLMResponse(
                    content=content,
                    reasoning_content=reasoning,
                    truncated_thinking=truncated_thinking,
                    stats=stats,
                )
            except (RateLimitError, APITimeoutError, APIConnectionError, Exception) as exc:
                last_exc = exc
                if attempt >= self.config.max_retries:
                    break
                backoff = min(20.0, (1.5 ** attempt) + random.uniform(0.1, 0.8))
                await asyncio.sleep(backoff)

        raise RuntimeError(f"LLM completion failed after {self.config.max_retries + 1} attempts: {last_exc}") from last_exc

    async def aclose(self) -> None:
        await self._client.close()

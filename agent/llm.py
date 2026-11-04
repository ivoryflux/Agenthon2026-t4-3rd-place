# SPDX-License-Identifier: MIT
"""Budgeted client for the organizers' House model (OpenAI-compatible chat completions).

Contract (Agenthon2026-public docs/HOUSE-MODEL.md):
  POST $MODEL_ENDPOINT/v1/chat/completions, Authorization: Bearer $MODEL_TOKEN, model=$MODEL_NAME.
  25 admitted requests per unit, <= 4,000 output tokens per request, n>1 refused.
  Every admitted request counts, including failures and retries -> we never auto-retry blindly.

Uses only the standard library so the proxy variables (HTTP(S)_PROXY) injected by the harness are
honoured by urllib's default ProxyHandler, and there is no SDK retry logic spending our budget.
"""

from __future__ import annotations

import email.utils
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

HARD_REQUEST_CAP = 25
HARD_OUTPUT_TOKENS = 4000

MAX_RETRIES = 6
BACKOFF_BASE_S = 4.0  # full-jitter exponential backoff: uniform(0, min(cap, base * 2**n))
BACKOFF_CAP_S = 60.0
BACKOFF_SCALE = float(os.environ.get("PLUTO_BACKOFF_SCALE", "1") or 1)  # offline tests only: shrink waits
QUOTA_RESET_S = 300.0  # a rate limit that resets later than this is a quota, not worth waiting for
STREAM_IDLE_S = 90.0  # streaming: no bytes for this long = dead connection, retry
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def log(msg: str) -> None:
    print(f"[pluto] {msg}", file=sys.stderr, flush=True)


@dataclass
class House:
    endpoint: str
    token: str
    model: str
    max_calls: int
    thinking: bool
    extra_body: dict = field(default_factory=dict)
    calls_made: int = 0
    tokens_out: int = 0
    free_rate_limits: bool = False  # local testing: a provider's 429 does not use up our call budget
    stream: bool = False  # local testing: stream the reply so a dead connection is noticed quickly
    quota_exhausted: bool = False
    _rng: random.Random = field(default_factory=random.Random, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _reserve(self) -> int | None:
        """Take one request slot (thread-safe); None when the budget is spent."""
        with self._lock:
            if self.calls_made >= self.max_calls:
                return None
            self.calls_made += 1
            return self.calls_made

    def _refund(self) -> None:
        with self._lock:
            self.calls_made -= 1

    @classmethod
    def from_env(cls) -> "House | None":
        endpoint = os.environ.get("MODEL_ENDPOINT", "").strip()
        if not endpoint:
            return None
        max_calls = min(int(os.environ.get("PLUTO_MAX_CALLS", "20")), HARD_REQUEST_CAP)
        extra: dict = {}
        raw_extra = os.environ.get("PLUTO_EXTRA_BODY", "").strip()
        if raw_extra:
            try:
                extra = json.loads(raw_extra)
            except json.JSONDecodeError:
                log("PLUTO_EXTRA_BODY is not valid JSON; ignored")
        return cls(
            endpoint=endpoint.rstrip("/"),
            token=os.environ.get("MODEL_TOKEN", ""),
            model=os.environ.get("MODEL_NAME", "house"),
            max_calls=max_calls,
            thinking=os.environ.get("PLUTO_THINKING", "off").lower() in {"1", "on", "true"},
            extra_body=extra,
            free_rate_limits=os.environ.get("PLUTO_FREE_RATE_LIMITS") == "1",
            stream=os.environ.get("PLUTO_STREAM") == "1",
        )

    @property
    def remaining_calls(self) -> int:
        return self.max_calls - self.calls_made

    def chat(self, messages: list[dict], timeout_s: float, max_tokens: int = HARD_OUTPUT_TOKENS,
             temperature: float = 0.2, seed: int = 0, thinking: bool | None = None) -> str | None:
        """One chat completion, retried on transient failures until `timeout_s` runs out.

        Retries (exponential backoff with full jitter, honouring Retry-After / X-RateLimit-Reset):
        HTTP 408/429/5xx, connection errors, timeouts and error bodies returned with HTTP 200.
        No retry: 400/404/422 (the request itself is wrong), 401/403, and a daily quota that is
        used up (sets `quota_exhausted`, so the caller can stop instead of waiting).
        Returns the text content, or None when no completion could be obtained.
        """
        deadline = time.monotonic() + max(10.0, timeout_s)
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": min(max_tokens, HARD_OUTPUT_TOKENS),
            "temperature": temperature,
            "top_p": 0.95,
            "seed": seed,  # fixed per attempt: reproducible, yet different attempts can differ
            "chat_template_kwargs": {"enable_thinking": self.thinking if thinking is None else thinking},
        }
        if self.stream:
            body["stream"] = True
        body.update(self.extra_body)
        data = json.dumps(body).encode()
        for attempt in range(MAX_RETRIES + 1):
            if self.quota_exhausted:
                return None
            left = deadline - time.monotonic()
            if left < 10.0:
                log("no time left for another model call")
                return None
            n = self._reserve()
            if n is None:
                log("request budget exhausted")
                return None
            text, retry, hint = self._post(data, left, n)
            if text is not None:
                return text
            if not retry or attempt == MAX_RETRIES:
                return None
            delay = max(hint, self._rng.uniform(0.0, min(BACKOFF_CAP_S, BACKOFF_BASE_S * 2 ** attempt)))
            delay = min(delay, BACKOFF_CAP_S) * BACKOFF_SCALE
            if time.monotonic() + delay + 10.0 > deadline:
                log(f"giving up on this call: a {delay:.0f}s backoff would pass the time limit")
                return None
            log(f"retrying in {delay:.1f}s (retry {attempt + 1}/{MAX_RETRIES})")
            time.sleep(delay)
        return None

    def _post(self, data: bytes, timeout_s: float, n: int) -> tuple[str | None, bool, float]:
        """One HTTP request (slot `n` already reserved). Returns (text, retryable, suggested wait s)."""
        req = urllib.request.Request(
            f"{self.endpoint}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.token}"},
            method="POST",
        )
        t0 = time.monotonic()  # the slot is counted even if the call fails: admitted = charged
        try:
            if self.stream:
                # a socket read that waits longer than STREAM_IDLE_S means the connection is dead
                with urllib.request.urlopen(req, timeout=min(STREAM_IDLE_S, timeout_s)) as resp:
                    raw = json.dumps(_read_sse(resp, t0 + timeout_s))
            else:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    raw = resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:400].decode("utf-8", "replace") if exc.fp else ""
            log(f"call {n}: HTTP {exc.code} {detail[:300]}")
            hint = _wait_hint(exc.headers)
            if exc.code in (401, 403):
                self._refund()  # refused before admission: does not consume allowance
                return None, False, 0.0
            if exc.code == 429:
                if self.free_rate_limits:
                    self._refund()  # local testing only: a provider's rate limit is not a House request
                if _is_daily_quota(detail) or hint > QUOTA_RESET_S:
                    self.quota_exhausted = True
                    log("the provider's request quota is used up (daily limit); stopping model calls")
                    return None, False, 0.0
                return None, True, hint
            return None, exc.code in RETRY_STATUS or exc.code >= 500, hint
        except Exception as exc:  # timeout, connection reset, DNS, proxy...
            log(f"call {n}: {type(exc).__name__}: {exc}")
            return None, True, 0.0
        dt = time.monotonic() - t0
        try:
            payload = json.loads(raw)
            text = payload["choices"][0]["message"].get("content") or ""
        except (json.JSONDecodeError, KeyError, IndexError, TypeError, AttributeError):
            # e.g. OpenRouter returns an upstream provider error inside an HTTP 200 body
            log(f"call {n}: no completion in response: {raw[:300]}")
            return None, True, 0.0
        usage = payload.get("usage") or {}
        with self._lock:
            self.tokens_out += int(usage.get("completion_tokens") or 0)
        log(f"call {n}: {dt:.1f}s, out_tokens={usage.get('completion_tokens')}")
        if (payload["choices"][0].get("finish_reason") or "") == "length":
            log(f"call {n}: reply hit the output-token limit (the script may be cut off)")
        text = _THINK_RE.sub("", text)
        if "</think>" in text:  # the template opened the reasoning block itself: keep what follows it
            text = text.rsplit("</think>", 1)[1]
        return text.strip(), False, 0.0


def _read_sse(resp, deadline: float) -> dict:
    """Assemble an OpenAI-style streamed reply (server-sent events) into a non-streamed payload.
    Raises on an error event, a stream that ends before it finishes, or the call's deadline."""
    parts: list[str] = []
    usage: dict = {}
    finished = False
    reason = None
    for raw_line in resp:
        if time.monotonic() > deadline:
            raise TimeoutError("stream passed the call's time limit")
        line = raw_line.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue  # blank lines and ": keep-alive" comments
        chunk = line[5:].strip()
        if chunk == "[DONE]":
            finished = True
            break
        event = json.loads(chunk)
        if event.get("error"):
            raise ConnectionError(f"error event in stream: {json.dumps(event['error'])[:200]}")
        usage = event.get("usage") or usage
        for choice in event.get("choices") or []:
            parts.append((choice.get("delta") or {}).get("content") or "")
            reason = choice.get("finish_reason") or reason
            finished = finished or bool(reason)
    if not finished:
        raise ConnectionError(f"stream ended early after {sum(map(len, parts))} chars")
    return {"choices": [{"message": {"content": "".join(parts)}, "finish_reason": reason}], "usage": usage}


def _wait_hint(headers) -> float:
    """Seconds to wait from Retry-After (seconds or HTTP date) or X-RateLimit-Reset (epoch ms/s)."""
    if headers is None:
        return 0.0
    waits = []
    ra = headers.get("Retry-After")
    if ra:
        try:
            waits.append(float(ra))
        except ValueError:
            try:
                waits.append(email.utils.parsedate_to_datetime(ra).timestamp() - time.time())
            except (TypeError, ValueError):
                pass
    reset = headers.get("X-RateLimit-Reset")
    if reset:
        try:
            r = float(reset)
            waits.append((r / 1000.0 if r > 1e11 else r) - time.time())
        except ValueError:
            pass
    return max([0.0, *waits])


def _is_daily_quota(detail: str) -> bool:
    low = detail.lower()
    return "per-day" in low or "per day" in low or "daily" in low

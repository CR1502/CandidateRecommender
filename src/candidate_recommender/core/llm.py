"""
LLM clients. Two backends with the same interface (`model`, `provider`,
`is_available()`, `generate_json()`):

- `OllamaClient`: a local Ollama server (https://ollama.com). Private and
  free, but speed depends on your machine.
- `OpenAICompatClient`: anything that speaks the OpenAI chat-completions
  format. Either a model server on this machine (LM Studio, llama.cpp,
  vLLM, ...), which needs no key, or a hosted API with your own key (Groq,
  Cerebras, OpenAI, OpenRouter, ...). A hosted API is fast and runs requests
  in parallel, but the (redacted) resume text leaves the machine.

`make_llm_client(settings)` picks one from LLM_PROVIDER.

Shared behaviour:
- Structured output: replies are constrained to a JSON schema, so they parse,
  instead of scraping JSON out of prose with a regex.
- Replies are cached in memory by request content, so re-ranking the same
  resumes against the same job doesn't call the model again.
- Availability is re-checked every `availability_ttl` seconds, so starting
  Ollama (or fixing an API key) takes effect without a restart.

Ollama specifics:
- Model names are matched with their tag: "gemma4:12b" and
  "hf.co/org/repo:Q4_0" must match exactly, and a bare name like "llama3.2"
  means "llama3.2:latest", as it does for the Ollama CLI.
- Thinking is turned off. Reasoning models (Gemma 4, Qwen3, ...) otherwise
  spend the whole token budget "thinking" and return an empty answer.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from concurrent.futures import CancelledError
from typing import Any
from urllib.parse import urlsplit

import requests
from loguru import logger

from candidate_recommender.config import is_local_url


class LLMError(RuntimeError):
    """The model could not produce a usable reply."""


def check_cancelled(stop: threading.Event | None) -> None:
    if stop is not None and stop.is_set():
        raise CancelledError


def model_is_installed(configured: str, installed: list[str]) -> bool:
    """True if `configured` names one of Ollama's installed models (tag-aware)."""
    wanted = configured if ":" in configured.rsplit("/", 1)[-1] else f"{configured}:latest"
    return wanted in installed


class _BaseClient:
    """Availability caching and the reply cache, shared by both backends."""

    provider = "unknown"

    def __init__(self, model: str, availability_ttl: float, cache_size: int):
        self.model = model
        self.availability_ttl = availability_ttl
        self._available: bool | None = None
        self._checked_at = 0.0
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()

    def is_available(self) -> bool:
        """Whether the model can be called right now (cached for `availability_ttl`)."""
        now = time.monotonic()
        with self._lock:
            if self._available is not None and now - self._checked_at < self.availability_ttl:
                return self._available
        try:
            available = self._check()
        except Exception as e:  # a bad reply must not break /health or a ranking run
            logger.warning(f"{self.provider} availability check failed: {e}")
            available = False
        with self._lock:
            if available != self._available:
                status = "available" if available else "unavailable"
                logger.info(f"{self.provider} model '{self.model}' is {status}")
            self._available, self._checked_at = available, now
        return available

    def _check(self) -> bool:
        raise NotImplementedError

    def mark_unavailable(self) -> None:
        """Force the next is_available() to re-check (e.g. after a connection error)."""
        with self._lock:
            self._available, self._checked_at = False, time.monotonic()

    def _cached(self, payload: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return key, self._cache[key]
        return key, None

    def _store(self, key: str, result: dict[str, Any]) -> None:
        with self._lock:
            self._cache[key] = result
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)


def _parse_object(text: str) -> dict[str, Any]:
    try:
        result = json.loads(text)
    except json.JSONDecodeError as e:
        raise LLMError(f"reply was not valid JSON: {e}") from e
    if not isinstance(result, dict):
        raise LLMError("reply was not a JSON object")
    return result


class OllamaClient(_BaseClient):
    provider = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "gemma4:12b",
        timeout: float = 180,
        num_ctx: int = 6144,
        availability_ttl: float = 30.0,
        cache_size: int = 256,
    ):
        super().__init__(model, availability_ttl, cache_size)
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.num_ctx = num_ctx

    def _check(self) -> bool:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=3)
            resp.raise_for_status()
            installed = [m["name"] for m in resp.json().get("models", [])]
        except Exception as e:
            logger.debug(f"Ollama not reachable at {self.base_url}: {e}")
            return False
        if not model_is_installed(self.model, installed):
            logger.warning(
                f"Ollama is running but model '{self.model}' is not pulled "
                f"(installed: {', '.join(installed) or 'none'}). Run: ollama pull {self.model}"
            )
            return False
        return True

    def generate_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        system: str | None = None,
        num_predict: int = 512,
        temperature: float = 0.2,
        stop: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Generate a reply constrained to `schema` and return it parsed."""
        check_cancelled(stop)
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "format": schema,
            "options": {
                "temperature": temperature,
                "num_ctx": self.num_ctx,
                "num_predict": num_predict,
            },
        }
        if system:
            payload["system"] = system

        key, hit = self._cached(payload)
        if hit is not None:
            return hit

        data = self._post(payload, stop)
        if data.get("done_reason") == "length":
            raise LLMError(f"reply truncated at num_predict={num_predict}")
        result = _parse_object(data.get("response", ""))
        self._store(key, result)
        return result

    def _post(self, payload: dict[str, Any], stop: threading.Event | None) -> dict[str, Any]:
        url = f"{self.base_url}/api/generate"
        check_cancelled(stop)
        try:
            resp = requests.post(url, json=payload, timeout=self.timeout)
            if resp.status_code == 400 and "think" in resp.text.lower():
                # Models without a thinking mode reject the flag; retry without it.
                check_cancelled(stop)
                payload = {k: v for k, v in payload.items() if k != "think"}
                resp = requests.post(url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()
        except requests.ConnectionError as e:
            self.mark_unavailable()
            raise LLMError(f"Ollama not reachable: {e}") from e
        except requests.RequestException as e:
            raise LLMError(f"Ollama request failed: {e}") from e


# ----------------------------------------------------------------------
# Hosted APIs (OpenAI chat-completions format)
# ----------------------------------------------------------------------

# JSON-schema keywords that strict structured-output modes reject. Limits
# like maxItems are enforced after parsing instead (see summarizer.py).
_UNSUPPORTED_SCHEMA_KEYS = {
    "title", "default", "maxItems", "minItems", "maxLength", "minLength", "pattern", "format",
}  # fmt: skip


def strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """
    Adapt a JSON schema for OpenAI-style strict mode: every object lists all
    its properties as required and forbids extra ones, and keywords strict
    mode doesn't support are dropped.
    """
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key in _UNSUPPORTED_SCHEMA_KEYS:
            continue
        if key == "properties":
            out[key] = {name: strict_schema(sub) for name, sub in value.items()}
        elif key in ("items", "additionalProperties") and isinstance(value, dict):
            out[key] = strict_schema(value)
        elif key in ("anyOf", "allOf", "oneOf"):
            out[key] = [strict_schema(sub) for sub in value]
        elif key == "$defs":
            out[key] = {name: strict_schema(sub) for name, sub in value.items()}
        else:
            out[key] = value
    if out.get("type") == "object" and "properties" in out:
        out["required"] = list(out["properties"])
        out["additionalProperties"] = False
    return out


class RateLimiter:
    """
    Sliding one-minute window over requests and tokens. `acquire` blocks until
    a request of `tokens` fits under both limits (None = unlimited), so a
    burst of parallel calls queues instead of tripping the provider's 429s.
    """

    def __init__(self, requests_per_minute: int | None, tokens_per_minute: int | None):
        self.rpm = requests_per_minute
        self.tpm = tokens_per_minute
        self._sent: list[tuple[float, int]] = []  # (monotonic time, tokens)
        self._cond = threading.Condition()

    def acquire(self, tokens: int, stop: threading.Event | None = None) -> float:
        """Wait for capacity; return the seconds waited."""
        check_cancelled(stop)
        if not self.rpm and not self.tpm:
            return 0.0
        start = time.monotonic()
        # A single request bigger than the whole budget can never fit; cap it.
        tokens = min(tokens, self.tpm) if self.tpm else tokens
        with self._cond:
            while True:
                check_cancelled(stop)
                now = time.monotonic()
                self._sent = [(t, n) for t, n in self._sent if now - t < 60]
                used = sum(n for _, n in self._sent)
                fits_rpm = not self.rpm or len(self._sent) < self.rpm
                fits_tpm = not self.tpm or used + tokens <= self.tpm
                if fits_rpm and fits_tpm:
                    self._sent.append((now, tokens))
                    return now - start
                # Wait until the oldest request leaves the window
                wait = max(0.05, 60 - (now - self._sent[0][0]))
                self._cond.wait(timeout=min(wait, 0.25) if stop is not None else wait)


def estimate_tokens(*texts: str | None) -> int:
    """Rough token count (~4 characters per token), for rate limiting."""
    return sum(len(t) for t in texts if t) // 4 + 1


class OpenAICompatClient(_BaseClient):
    """
    Client for hosted APIs that implement OpenAI's /chat/completions: Groq,
    Cerebras, OpenAI, and others.

    - Asks for `response_format: json_schema` (strict). Models that don't
      support it get `json_object` mode with the schema in the system prompt
      instead; the switch is remembered for the rest of the process.
    - An optional client-side limit on requests and tokens per minute makes
      free tiers queue work instead of failing. HTTP 429 and transient 5xx
      errors are still retried, honouring the server's Retry-After header.
    - Reasoning models spend output tokens thinking; with `reasoning_effort`
      set, `reasoning_tokens` extra are allowed so the JSON isn't cut off.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        model: str,
        *,
        provider: str = "openai",
        require_key: bool = True,
        timeout: float = 60,
        max_retries: int = 3,
        max_retry_wait: float = 60.0,
        reasoning_effort: str | None = None,
        reasoning_tokens: int = 800,
        requests_per_minute: int | None = None,
        tokens_per_minute: int | None = None,
        availability_ttl: float = 300.0,
        cache_size: int = 256,
    ):
        super().__init__(model, availability_ttl, cache_size)
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.require_key = require_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_retry_wait = max_retry_wait
        self.reasoning_effort = reasoning_effort
        self.reasoning_tokens = reasoning_tokens if reasoning_effort not in (None, "none") else 0
        self.limiter = RateLimiter(requests_per_minute, tokens_per_minute)
        self._json_schema_supported = True
        self._session = requests.Session()
        # One pooled connection per parallel request, so each call skips the TLS handshake
        adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=32)
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)

    @property
    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _check(self) -> bool:
        if not self.api_key and self.require_key:
            logger.warning(
                f"No API key is set for {self.provider} "
                "(set LLM_API_KEY, or the provider's own, such as GROQ_API_KEY)"
            )
            return False
        try:
            resp = self._session.get(f"{self.base_url}/models", headers=self._headers, timeout=5)
        except requests.RequestException as e:
            logger.debug(f"{self.provider} not reachable at {self.base_url}: {e}")
            return False
        if resp.status_code in (401, 403):
            logger.warning(f"{self.provider} rejected the API key (HTTP {resp.status_code})")
            return False
        if not resp.ok:
            logger.warning(f"{self.provider} /models returned HTTP {resp.status_code}")
            return False
        try:
            body = resp.json()
        except ValueError:
            body = None
        data = body.get("data", []) if isinstance(body, dict) else None
        if not isinstance(data, list):
            logger.warning(f"{self.provider} /models reply wasn't a model list; using templates")
            return False
        models = [m["id"] for m in data if isinstance(m, dict) and isinstance(m.get("id"), str)]
        if models and self.model not in models:
            logger.warning(
                f"{self.provider} has no model '{self.model}' (available: {', '.join(sorted(models))})"
            )
            return False
        return True

    def generate_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        system: str | None = None,
        num_predict: int = 512,
        temperature: float = 0.2,
        stop: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Generate a reply constrained to `schema` and return it parsed."""
        check_cancelled(stop)
        base: dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "max_completion_tokens": num_predict + self.reasoning_tokens,
            "stream": False,
        }
        if self.reasoning_effort:
            base["reasoning_effort"] = self.reasoning_effort

        key, hit = self._cached({**base, "system": system, "prompt": prompt, "schema": schema})
        if hit is not None:
            return hit

        data = None
        if self._json_schema_supported:
            payload = {
                **base,
                "messages": _messages(system, prompt),
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "reply",
                        "strict": True,
                        "schema": strict_schema(schema),
                    },
                },
            }
            resp = self._post(payload, stop)
            if resp.status_code == 400 and _rejects_json_schema(resp.text):
                logger.info(
                    f"{self.provider} model '{self.model}' doesn't support json_schema; "
                    "using json_object mode"
                )
                self._json_schema_supported = False
            else:
                data = self._json_or_raise(resp)

        if data is None:
            guide = "Reply with a single JSON object that matches this JSON Schema:\n" + json.dumps(
                strict_schema(schema)
            )
            payload = {
                **base,
                "messages": _messages(f"{system}\n\n{guide}" if system else guide, prompt),
                "response_format": {"type": "json_object"},
            }
            data = self._json_or_raise(self._post(payload, stop))

        try:
            choice = data["choices"][0]
            content = choice["message"].get("content") or ""
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"unexpected {self.provider} response shape: {e}") from e
        if choice.get("finish_reason") == "length":
            raise LLMError(
                f"reply truncated at max_completion_tokens={base['max_completion_tokens']}"
            )
        result = _parse_object(content)
        self._store(key, result)
        return result

    def _post(self, payload: dict[str, Any], stop: threading.Event | None) -> requests.Response:
        """POST with retries for 429 / 5xx. Returns the final response."""
        url = f"{self.base_url}/chat/completions"
        # Providers count input plus the output budget against per-minute limits
        text = "".join(m["content"] for m in payload["messages"])
        tokens = estimate_tokens(text) + payload["max_completion_tokens"]
        for attempt in range(self.max_retries + 1):
            waited = self.limiter.acquire(tokens, stop)
            if waited > 1:
                logger.info(f"Waited {waited:.1f}s for the {self.provider} rate limit")
            try:
                check_cancelled(stop)
                resp = self._session.post(
                    url, json=payload, headers=self._headers, timeout=self.timeout
                )
            except requests.ConnectionError as e:
                self.mark_unavailable()
                raise LLMError(f"{self.provider} not reachable: {e}") from e
            except requests.RequestException as e:
                raise LLMError(f"{self.provider} request failed: {e}") from e
            retryable = resp.status_code == 429 or resp.status_code >= 500
            if not retryable or attempt == self.max_retries:
                return resp
            wait = min(_retry_after(resp) or 2.0**attempt, self.max_retry_wait)
            logger.info(
                f"{self.provider} returned HTTP {resp.status_code}; retrying in {wait:.1f}s "
                f"({attempt + 1}/{self.max_retries})"
            )
            if stop is None:
                time.sleep(wait)
            else:
                stop.wait(wait)
        raise AssertionError("unreachable")

    def _json_or_raise(self, resp: requests.Response) -> dict[str, Any]:
        if resp.status_code == 429:
            raise LLMError(f"{self.provider} rate limit reached; try again shortly")
        if resp.status_code in (401, 403):
            self.mark_unavailable()
            raise LLMError(f"{self.provider} rejected the API key (HTTP {resp.status_code})")
        if not resp.ok:
            raise LLMError(f"{self.provider} returned HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            return resp.json()
        except ValueError as e:
            raise LLMError(f"{self.provider} returned a non-JSON body") from e


def _messages(system: str | None, prompt: str) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": system}] if system else []
    return [*messages, {"role": "user", "content": prompt}]


def _rejects_json_schema(body: str) -> bool:
    body = body.lower()
    return "json_schema" in body or "response_format" in body or "structured output" in body


def _retry_after(resp: requests.Response) -> float | None:
    for header in ("retry-after", "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
        value = resp.headers.get(header)
        if not value:
            continue
        try:
            return float(value.rstrip("s"))
        except ValueError:
            continue
    return None


# ----------------------------------------------------------------------
# Factory
# ----------------------------------------------------------------------

LLMClient = OllamaClient | OpenAICompatClient


def make_llm_client(settings) -> LLMClient:
    """Build the client LLM_PROVIDER asks for (see config.py for the defaults)."""
    if settings.llm_provider == "ollama":
        return OllamaClient(
            base_url=settings.ollama_base_url,
            model=settings.resolved_llm_model,
            timeout=settings.ollama_timeout,
            num_ctx=settings.llm_num_ctx,
        )
    base_url = settings.resolved_llm_base_url
    local = is_local_url(base_url)  # a model server on this machine: no key needed
    # The provider name labels where resume text goes (UI and logs), so a
    # custom endpoint is named by its host rather than by LLM_PROVIDER.
    if local:
        provider = "local"
    elif settings.llm_base_url:
        provider = urlsplit(base_url).hostname or settings.llm_provider
    else:
        provider = settings.llm_provider
    return OpenAICompatClient(
        base_url=base_url,
        api_key=settings.resolved_llm_api_key,
        model=settings.resolved_llm_model,
        provider=provider,
        require_key=not local,
        timeout=settings.resolved_llm_timeout,
        reasoning_effort=settings.resolved_llm_reasoning_effort,
        requests_per_minute=settings.llm_requests_per_minute,
        tokens_per_minute=settings.llm_tokens_per_minute,
    )

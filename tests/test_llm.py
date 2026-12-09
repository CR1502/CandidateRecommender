"""
Unit tests for the Ollama client. HTTP is mocked; no server needed.
"""

import json
from concurrent.futures import CancelledError
from threading import Event
from unittest.mock import Mock, patch

import pytest
import requests

from candidate_recommender.core.llm import (
    LLMError,
    OllamaClient,
    OpenAICompatClient,
    RateLimiter,
    make_llm_client,
    model_is_installed,
    strict_schema,
)

INSTALLED = ["gemma4:12b", "llama3.2:latest", "hf.co/google/gemma-4-12B-it-qat-q4_0-gguf:Q4_0"]


@pytest.mark.parametrize(
    "configured, expected",
    [
        ("gemma4:12b", True),
        ("gemma4", False),  # means gemma4:latest, which isn't installed
        ("gemma4:27b", False),
        ("llama3.2", True),  # bare name means :latest
        ("llama3.2:latest", True),
        ("hf.co/google/gemma-4-12B-it-qat-q4_0-gguf:Q4_0", True),
        ("hf.co/google/gemma-4-12B-it-qat-q4_0-gguf", False),
    ],
)
def test_model_is_installed_matches_tags(configured, expected):
    assert model_is_installed(configured, INSTALLED) is expected


def _tags_response(names):
    resp = Mock(status_code=200)
    resp.json.return_value = {"models": [{"name": n} for n in names]}
    resp.raise_for_status.return_value = None
    return resp


class TestAvailability:
    def test_cached_within_ttl_then_rechecked(self):
        client = OllamaClient(model="gemma4:12b", availability_ttl=60)
        with patch(
            "candidate_recommender.core.llm.requests.get", return_value=_tags_response(INSTALLED)
        ) as get:
            assert client.is_available() and client.is_available()
            assert get.call_count == 1
            client._checked_at -= 61  # TTL expired
            client.is_available()
            assert get.call_count == 2

    def test_model_not_pulled(self):
        client = OllamaClient(model="qwen3:8b")
        with patch(
            "candidate_recommender.core.llm.requests.get", return_value=_tags_response(INSTALLED)
        ):
            assert not client.is_available()

    def test_server_down(self):
        client = OllamaClient()
        with patch(
            "candidate_recommender.core.llm.requests.get", side_effect=requests.ConnectionError
        ):
            assert not client.is_available()


def _generate_response(payload: dict, done_reason="stop", status=200):
    resp = Mock(status_code=status, text="")
    resp.json.return_value = {"response": json.dumps(payload), "done_reason": done_reason}
    resp.raise_for_status.return_value = None
    return resp


class TestGenerateJson:
    SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}}

    def test_request_shape_and_parse(self):
        client = OllamaClient(model="gemma4:12b", num_ctx=6144)
        with patch(
            "candidate_recommender.core.llm.requests.post",
            return_value=_generate_response({"ok": True}),
        ) as post:
            assert client.generate_json("hi", self.SCHEMA, system="sys", num_predict=100) == {
                "ok": True
            }
        body = post.call_args.kwargs["json"]
        assert body["think"] is False  # reasoning models would otherwise return nothing
        assert body["format"] == self.SCHEMA
        assert body["system"] == "sys"
        assert body["options"]["num_ctx"] == 6144 and body["options"]["num_predict"] == 100

    def test_identical_requests_are_cached(self):
        client = OllamaClient()
        with patch(
            "candidate_recommender.core.llm.requests.post",
            return_value=_generate_response({"ok": True}),
        ) as post:
            client.generate_json("same", self.SCHEMA)
            client.generate_json("same", self.SCHEMA)
            client.generate_json("different", self.SCHEMA)
        assert post.call_count == 2

    def test_truncated_reply_raises(self):
        client = OllamaClient()
        with patch(
            "candidate_recommender.core.llm.requests.post",
            return_value=_generate_response({}, "length"),
        ):
            with pytest.raises(LLMError, match="truncated"):
                client.generate_json("hi", self.SCHEMA)

    def test_invalid_json_raises(self):
        client = OllamaClient()
        resp = Mock(status_code=200, text="")
        resp.json.return_value = {"response": "not json", "done_reason": "stop"}
        with patch("candidate_recommender.core.llm.requests.post", return_value=resp):
            with pytest.raises(LLMError, match="not valid JSON"):
                client.generate_json("hi", self.SCHEMA)

    def test_retries_without_think_for_models_that_reject_it(self):
        client = OllamaClient()
        rejected = Mock(status_code=400, text='{"error":"model does not support thinking"}')
        ok = _generate_response({"ok": True})
        with patch(
            "candidate_recommender.core.llm.requests.post", side_effect=[rejected, ok]
        ) as post:
            assert client.generate_json("hi", self.SCHEMA) == {"ok": True}
        assert "think" not in post.call_args_list[1].kwargs["json"]

    def test_connection_error_marks_unavailable(self):
        client = OllamaClient()
        client._available, client._checked_at = True, 1e12  # "available", far from expiry
        with patch(
            "candidate_recommender.core.llm.requests.post",
            side_effect=requests.ConnectionError("down"),
        ):
            with pytest.raises(LLMError, match="not reachable"):
                client.generate_json("hi", self.SCHEMA)
        assert client._available is False


# ----------------------------------------------------------------------
# Hosted (OpenAI-compatible) client
# ----------------------------------------------------------------------


ASSESS_SCHEMA = {
    "type": "object",
    "title": "Reply",
    "properties": {
        "ok": {"type": "boolean"},
        "items": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
    },
    "required": ["ok"],
}


def _chat_response(content: str, finish="stop", status=200, headers=None):
    resp = Mock(status_code=status, ok=status < 400, text=content, headers=headers or {})
    resp.json.return_value = {
        "choices": [{"message": {"content": content}, "finish_reason": finish}]
    }
    return resp


def _hosted(**kw) -> OpenAICompatClient:
    return OpenAICompatClient("https://api.example.test/v1", "key", "m", provider="groq", **kw)


def test_strict_schema_requires_everything_and_drops_unsupported_keywords():
    out = strict_schema(ASSESS_SCHEMA)
    assert out["required"] == ["ok", "items"]
    assert out["additionalProperties"] is False
    assert "title" not in out and "maxItems" not in out["properties"]["items"]


class TestHostedGenerate:
    def test_request_shape(self):
        client = _hosted(reasoning_effort="low", reasoning_tokens=500)
        with patch.object(
            client._session, "post", return_value=_chat_response('{"ok": true}')
        ) as post:
            assert client.generate_json("hi", ASSESS_SCHEMA, system="sys", num_predict=300) == {
                "ok": True
            }
        body = post.call_args.kwargs["json"]
        assert post.call_args.args[0] == "https://api.example.test/v1/chat/completions"
        assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer key"
        assert body["messages"] == [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
        ]
        assert body["response_format"]["type"] == "json_schema"
        assert body["response_format"]["json_schema"]["strict"] is True
        assert body["max_completion_tokens"] == 800  # reply budget + reasoning allowance
        assert body["reasoning_effort"] == "low"

    def test_falls_back_to_json_object_mode_and_remembers(self):
        client = _hosted()
        rejected = _chat_response("response_format json_schema is not supported", status=400)
        ok = _chat_response('{"ok": true}')
        with patch.object(client._session, "post", side_effect=[rejected, ok, ok]) as post:
            client.generate_json("a", ASSESS_SCHEMA)
            client.generate_json("b", ASSESS_SCHEMA)
        formats = [c.kwargs["json"]["response_format"]["type"] for c in post.call_args_list]
        assert formats == ["json_schema", "json_object", "json_object"]
        assert "JSON Schema" in post.call_args_list[1].kwargs["json"]["messages"][0]["content"]

    def test_retries_rate_limits_using_retry_after(self):
        client = _hosted()
        limited = _chat_response("slow down", status=429, headers={"retry-after": "1.5"})
        with (
            patch.object(
                client._session, "post", side_effect=[limited, _chat_response('{"ok": true}')]
            ),
            patch("candidate_recommender.core.llm.time.sleep") as sleep,
        ):
            assert client.generate_json("hi", ASSESS_SCHEMA) == {"ok": True}
        sleep.assert_called_once_with(1.5)

    def test_gives_up_after_retries(self):
        client = _hosted(max_retries=1)
        limited = _chat_response("slow down", status=429)
        with (
            patch.object(client._session, "post", return_value=limited),
            patch("candidate_recommender.core.llm.time.sleep"),
        ):
            with pytest.raises(LLMError, match="rate limit"):
                client.generate_json("hi", ASSESS_SCHEMA)

    def test_cancellation_during_retry_delay_prevents_another_request(self):
        client = _hosted()
        stop = Event()
        limited = _chat_response("slow down", status=429)
        with (
            patch.object(client._session, "post", return_value=limited) as post,
            patch.object(stop, "wait", side_effect=lambda _: stop.set()),
            pytest.raises(CancelledError),
        ):
            client.generate_json("hi", ASSESS_SCHEMA, stop=stop)
        assert post.call_count == 1

    def test_truncated_reply_raises(self):
        client = _hosted()
        with patch.object(client._session, "post", return_value=_chat_response('{"ok"', "length")):
            with pytest.raises(LLMError, match="truncated"):
                client.generate_json("hi", ASSESS_SCHEMA)

    def test_identical_requests_are_cached(self):
        client = _hosted()
        with patch.object(
            client._session, "post", return_value=_chat_response('{"ok": true}')
        ) as post:
            client.generate_json("same", ASSESS_SCHEMA)
            client.generate_json("same", ASSESS_SCHEMA)
        assert post.call_count == 1


class TestHostedAvailability:
    def _models(self, status=200, ids=("m",)):
        resp = Mock(status_code=status, ok=status < 400)
        resp.json.return_value = {"data": [{"id": i} for i in ids]}
        return resp

    def test_no_key_means_unavailable_without_a_request(self):
        client = OpenAICompatClient("https://x/v1", None, "m")
        with patch.object(client._session, "get") as get:
            assert not client.is_available()
        get.assert_not_called()

    @pytest.mark.parametrize(
        "status, ids, expected",
        [(200, ("m", "other"), True), (200, ("other",), False), (401, (), False)],
        ids=["listed", "model-missing", "bad-key"],
    )
    def test_checks_key_and_model(self, status, ids, expected):
        client = _hosted()
        with patch.object(client._session, "get", return_value=self._models(status, ids)):
            assert client.is_available() is expected

    def test_local_server_needs_no_key_and_sends_no_auth_header(self):
        client = OpenAICompatClient("http://localhost:1234/v1", None, "m", require_key=False)
        with patch.object(client._session, "get", return_value=self._models()) as get:
            assert client.is_available()
        assert "Authorization" not in get.call_args.kwargs["headers"]

    @pytest.mark.parametrize(
        "body",
        [ValueError("not JSON"), ["m"], {"data": "m"}, {"data": None}],
        ids=["not-json", "list", "data-string", "data-null"],
    )
    def test_malformed_models_reply_means_unavailable_not_an_error(self, body):
        resp = Mock(status_code=200, ok=True)
        if isinstance(body, Exception):
            resp.json.side_effect = body
        else:
            resp.json.return_value = body
        client = _hosted()
        with patch.object(client._session, "get", return_value=resp):
            assert client.is_available() is False

    def test_unexpected_check_error_means_unavailable(self):
        client = _hosted()
        with patch.object(client, "_check", side_effect=RuntimeError("boom")):
            assert client.is_available() is False


class TestRateLimiter:
    def test_unlimited_never_waits(self):
        limiter = RateLimiter(None, None)
        assert all(limiter.acquire(10_000) == 0 for _ in range(100))

    def test_blocks_when_requests_per_minute_are_used_up(self):
        limiter = RateLimiter(requests_per_minute=2, tokens_per_minute=None)
        clock = [1000.0]
        with (
            patch("candidate_recommender.core.llm.time.monotonic", side_effect=lambda: clock[0]),
            patch.object(
                limiter._cond,
                "wait",
                side_effect=lambda timeout: clock.__setitem__(0, clock[0] + timeout),
            ),
        ):
            limiter.acquire(1)
            limiter.acquire(1)
            waited = limiter.acquire(1)  # must wait for the first request to age out
        assert waited == pytest.approx(60, abs=0.1)

    def test_token_budget(self):
        limiter = RateLimiter(requests_per_minute=None, tokens_per_minute=1000)
        clock = [0.0]
        with (
            patch("candidate_recommender.core.llm.time.monotonic", side_effect=lambda: clock[0]),
            patch.object(
                limiter._cond,
                "wait",
                side_effect=lambda timeout: clock.__setitem__(0, clock[0] + timeout),
            ),
        ):
            assert limiter.acquire(600) == 0
            assert limiter.acquire(600) == pytest.approx(60, abs=0.1)

    def test_cancelled_wait_does_not_consume_capacity(self):
        limiter = RateLimiter(requests_per_minute=1, tokens_per_minute=None)
        stop = Event()
        limiter.acquire(1)
        with (
            patch.object(limiter._cond, "wait", side_effect=lambda **_: stop.set()),
            pytest.raises(CancelledError),
        ):
            limiter.acquire(1, stop)
        assert len(limiter._sent) == 1


def test_factory_builds_hosted_client_from_settings(monkeypatch):
    from candidate_recommender.config import Settings

    monkeypatch.setenv("LLM_PROVIDER", "cerebras")
    monkeypatch.setenv("CEREBRAS_API_KEY", "csk-test")
    monkeypatch.setenv("LLM_REQUESTS_PER_MINUTE", "5")
    client = make_llm_client(Settings(_env_file=None))
    assert isinstance(client, OpenAICompatClient)
    assert client.provider == "cerebras" and client.model == "gpt-oss-120b"
    assert client.base_url == "https://api.cerebras.ai/v1" and client.api_key == "csk-test"
    assert client.reasoning_effort == "low" and client.limiter.rpm == 5


@pytest.mark.parametrize(
    "base_url", ["http://localhost:1234/v1", "http://127.0.0.1:8080/v1", "http://[::1]:8000/v1"]
)
def test_factory_treats_a_server_on_this_machine_as_local(monkeypatch, base_url):
    from candidate_recommender.config import Settings

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_BASE_URL", base_url)
    monkeypatch.setenv("LLM_MODEL", "qwen3-8b")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = Settings(_env_file=None)
    client = make_llm_client(settings)
    assert client.provider == "local" and client.require_key is False
    assert client.model == "qwen3-8b" and settings.resolved_llm_concurrency == 1
    assert client.timeout == 180  # local hardware is slower than a hosted API


def test_factory_requires_a_key_for_a_hosted_openai_compatible_api(monkeypatch):
    from candidate_recommender.config import Settings

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("LLM_MODEL", "some/model")
    settings = Settings(_env_file=None)
    client = make_llm_client(settings)
    assert client.provider == "openrouter.ai" and client.require_key is True
    assert settings.resolved_llm_concurrency > 1 and client.timeout == 60


def test_factory_defaults_to_ollama(monkeypatch):
    from candidate_recommender.config import Settings

    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    client = make_llm_client(Settings(_env_file=None))
    assert isinstance(client, OllamaClient) and client.model == "gemma4:12b"

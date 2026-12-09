"""
Unit tests for settings loading and validation.
"""

import pytest
from pydantic import ValidationError

from candidate_recommender.config import CANDIDATE_CATEGORIES, ScoringWeights, Settings


def test_defaults():
    settings = Settings(_env_file=None)
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.max_files_per_upload == 20


def test_env_overrides_use_the_old_variable_names(monkeypatch):
    monkeypatch.setenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
    monkeypatch.setenv("OLLAMA_MODEL", "mistral")
    monkeypatch.setenv("MAX_FILE_SIZE_MB", "5")
    monkeypatch.setenv(
        "SCORING_WEIGHTS", '{"semantic": 0.5, "skill_coverage": 0.4, "experience": 0.1}'
    )

    settings = Settings(_env_file=None)

    assert settings.embedding_model == "BAAI/bge-base-en-v1.5"
    assert settings.ollama_model == "mistral"
    assert settings.max_file_size_mb == 5
    assert settings.scoring_weights.skill_coverage == 0.4


def test_scoring_weights_must_sum_to_one():
    with pytest.raises(ValidationError, match="sum to 1.0"):
        ScoringWeights(semantic=0.7, skill_coverage=0.3, experience=0.1)


def test_categories_are_ordered_best_first_and_cover_zero():
    thresholds = [c.min_pct for c in CANDIDATE_CATEGORIES]
    assert thresholds == sorted(thresholds, reverse=True)
    assert thresholds[-1] == 0


def test_hosted_provider_defaults(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    s = Settings(_env_file=None)
    assert s.resolved_llm_model == "openai/gpt-oss-20b"
    assert s.resolved_llm_api_key == "gsk-test"
    assert s.resolved_llm_reasoning_effort == "low"
    assert s.resolved_llm_concurrency > 1
    assert "gsk-test" not in repr(s)  # keys are SecretStr


def test_custom_model_does_not_inherit_default_reasoning_effort(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_MODEL", "some/other-model")
    assert Settings(_env_file=None).resolved_llm_reasoning_effort is None


def test_ollama_uses_one_worker_and_ollama_model(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:8b")
    s = Settings(_env_file=None)
    assert s.resolved_llm_model == "qwen3:8b" and s.resolved_llm_concurrency == 1


def test_openai_provider_needs_a_model(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(ValueError, match="LLM_MODEL"):
        Settings(_env_file=None)


def test_empty_env_vars_count_as_unset(monkeypatch):
    # docker-compose passes "" for variables that aren't set on the host
    monkeypatch.setenv("LLM_REQUESTS_PER_MINUTE", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    s = Settings(_env_file=None)
    assert s.llm_requests_per_minute is None and s.groq_api_key is None


@pytest.mark.parametrize(
    "url, local",
    [
        ("http://localhost:11434", True),
        ("http://127.0.0.1:1234/v1", True),
        ("http://[::1]:8080/v1", True),
        ("https://api.groq.com/openai/v1", False),
        ("http://localhost.example.com/v1", False),
    ],
)
def test_is_local_url(url, local):
    from candidate_recommender.config import is_local_url

    assert is_local_url(url) is local

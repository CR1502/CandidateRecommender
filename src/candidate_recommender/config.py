"""
Configuration for the Candidate Recommendation Engine.

Every setting can be overridden with an environment variable of the same
name (case-insensitive) or a `.env` file in the working directory, e.g.

    EMBEDDING_MODEL=BAAI/bge-base-en-v1.5
    LLM_PROVIDER=groq
    GROQ_API_KEY=gsk_...
    SCORING_WEIGHTS='{"semantic": 0.5, "skill_coverage": 0.4, "experience": 0.1}'
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, NamedTuple
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# src/candidate_recommender/config.py → repo root
REPO_ROOT = Path(__file__).resolve().parents[2]


class ScoringWeights(BaseModel):
    """Composite score weights — must sum to 1.0.

    semantic:       overall semantic match via embeddings
    skill_coverage: fraction of required skills found in the resume
    experience:     whether stated years of experience meets the job requirement
    """

    semantic: float = Field(default=0.60, ge=0.0, le=1.0)
    skill_coverage: float = Field(default=0.30, ge=0.0, le=1.0)
    experience: float = Field(default=0.10, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _sums_to_one(self) -> ScoringWeights:
        total = self.semantic + self.skill_coverage + self.experience
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"scoring weights must sum to 1.0, got {total:.3f}")
        return self


def is_local_url(url: str) -> bool:
    """True if `url` points at this machine (localhost, 127.x.x.x, or ::1)."""
    host = (urlsplit(url).hostname or "").lower()
    return host in ("localhost", "::1") or host.startswith("127.")


class ProviderDefaults(NamedTuple):
    base_url: str
    model: str  # empty: LLM_MODEL must be set
    concurrency: int  # parallel assessments
    reasoning_effort: str | None  # for reasoning models; "low" keeps replies fast


# Hosted providers speak the OpenAI chat-completions format. Models checked
# against the providers' docs in September 2026 (both retired their
# self-serve Llama models); see README "Hosted LLM" for limits and prices.
LLM_PROVIDERS: dict[str, ProviderDefaults] = {
    "ollama": ProviderDefaults("http://localhost:11434", "gemma4:12b", 1, None),
    "groq": ProviderDefaults("https://api.groq.com/openai/v1", "openai/gpt-oss-20b", 6, "low"),
    "cerebras": ProviderDefaults("https://api.cerebras.ai/v1", "gpt-oss-120b", 6, "low"),
    "openai": ProviderDefaults("https://api.openai.com/v1", "", 6, None),
}


class Settings(BaseSettings):
    # Empty variables count as unset
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    # Embedding model — bge-small (~130MB) is a big step up from MiniLM with a
    # small size increase. For higher accuracy use BAAI/bge-base-en-v1.5 (~420MB).
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # BGE models retrieve better when queries carry this prefix (passages don't).
    bge_query_prefix: str = "Represent this sentence for searching relevant passages: "

    # --- LLM for candidate assessments -------------------------------------
    # "ollama": local and private (default). "groq" / "cerebras" / "openai":
    # hosted, fast, parallel — use these when deployed. Redacted resume text is
    # sent to the provider. Without a working LLM, summaries use a template.
    llm_provider: Literal["ollama", "groq", "cerebras", "openai"] = "ollama"
    # Model and base URL; empty means the provider's default (LLM_PROVIDERS).
    # For Ollama, OLLAMA_MODEL / OLLAMA_BASE_URL still work.
    llm_model: str | None = None
    llm_base_url: str | None = None
    # API key for hosted providers: LLM_API_KEY, or the provider's own
    # variable (GROQ_API_KEY, CEREBRAS_API_KEY, OPENAI_API_KEY).
    llm_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    cerebras_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    # Seconds per request. Empty: 60 for a hosted API, 180 for a server on
    # this machine, where a 12B model can take a minute per candidate.
    llm_timeout: int | None = None
    # For reasoning models on hosted APIs: "low" / "medium" / "high" (gpt-oss),
    # "none" (Qwen on Cerebras). Empty: the provider default.
    llm_reasoning_effort: str | None = None
    # Client-side rate limits for hosted APIs. Requests queue instead of
    # failing with HTTP 429. Set these to your plan's limits on a free tier,
    # e.g. Groq free: 30 and 8000; Cerebras trial: 5 and 30000. Empty: no limit.
    llm_requests_per_minute: int | None = None
    llm_tokens_per_minute: int | None = None
    # Candidates assessed at once. Empty: 1 for Ollama (on one GPU, 2 was only
    # ~16% faster and doubles context memory), the provider default otherwise.
    llm_concurrency: int | None = None
    # Hide names, contact details, links, and location from the LLM.
    redact_pii: bool = True

    # Ollama — free local LLM inference. Install from https://ollama.com, then
    # `ollama pull gemma4:12b`. Any Ollama model name works, including GGUF
    # builds from Hugging Face ("hf.co/<org>/<repo>:<quant>").
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "gemma4:12b"
    ollama_timeout: int = 180  # seconds per request
    # Context window. Ollama's default (4096) can cut off a long resume; each
    # extra 2K tokens costs memory (~0.5GB on a 12B model), so don't overshoot.
    llm_num_ctx: int = 6144

    scoring_weights: ScoringWeights = ScoringWeights()
    # Raw cosine similarity is rescaled from [floor, ceiling] onto 0–1. Model
    # specific: measured on eval/ for bge-small (unrelated pairs ~0.45–0.6,
    # strong matches ~0.8). Re-tune with eval/run_eval.py if you change models.
    semantic_floor: float = 0.45
    semantic_ceiling: float = 0.85
    # Resume chunking for the embedding model. Without it the model truncates
    # each resume at ~512 tokens (about one page). Chunk scores are combined
    # with max, mean, or max_mean (half best chunk, half average). 0 disables.
    # Chosen on eval/: see eval/README.md.
    chunk_words: int = 250
    chunk_overlap_words: int = 50
    chunk_aggregation: Literal["max", "mean", "max_mean"] = "max_mean"

    # Uploads
    max_file_size_mb: int = 10
    max_files_per_upload: int = 20
    top_candidates_count: int = 10

    # Server
    log_level: str = "INFO"
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
    ]
    # Built React app, served by FastAPI when present (`npm run build`).
    frontend_dist: Path = REPO_ROOT / "frontend" / "dist"

    @model_validator(mode="after")
    def _hosted_model_named(self) -> Settings:
        if self.llm_provider != "ollama" and not self.resolved_llm_model:
            raise ValueError(f"LLM_PROVIDER={self.llm_provider} needs LLM_MODEL to be set")
        return self

    # --- Resolved LLM settings (explicit value, else provider default) ------

    @property
    def resolved_llm_model(self) -> str:
        if self.llm_model:
            return self.llm_model
        if self.llm_provider == "ollama":
            return self.ollama_model
        return LLM_PROVIDERS[self.llm_provider].model

    @property
    def resolved_llm_base_url(self) -> str:
        if self.llm_base_url:
            return self.llm_base_url
        if self.llm_provider == "ollama":
            return self.ollama_base_url
        return LLM_PROVIDERS[self.llm_provider].base_url

    @property
    def resolved_llm_api_key(self) -> str | None:
        key = self.llm_api_key or getattr(self, f"{self.llm_provider}_api_key", None)
        return key.get_secret_value() if key else None

    @property
    def resolved_llm_reasoning_effort(self) -> str | None:
        if self.llm_reasoning_effort:
            return self.llm_reasoning_effort
        if self.llm_model and self.llm_model != LLM_PROVIDERS[self.llm_provider].model:
            return None  # the default effort was chosen for the default model
        return LLM_PROVIDERS[self.llm_provider].reasoning_effort

    @property
    def resolved_llm_timeout(self) -> int:
        if self.llm_timeout:
            return self.llm_timeout
        return 180 if is_local_url(self.resolved_llm_base_url) else 60

    @property
    def resolved_llm_concurrency(self) -> int:
        if self.llm_concurrency:
            return max(1, self.llm_concurrency)
        if is_local_url(self.resolved_llm_base_url):
            # One local GPU: parallel requests mostly queue, and queued ones
            # can run past LLM_TIMEOUT.
            return 1
        return LLM_PROVIDERS[self.llm_provider].concurrency


@lru_cache
def get_settings() -> Settings:
    return Settings()


class Category(NamedTuple):
    min_pct: float
    label: str
    emoji: str
    color: str


# Candidate categories, best first. Thresholds are on the composite 0–100 scale.
CANDIDATE_CATEGORIES: tuple[Category, ...] = (
    Category(85, "Perfect Match", "🌟", "#00D26A"),
    Category(70, "Ideal Candidate", "⭐", "#4CAF50"),
    Category(50, "Good Candidate", "✅", "#FFA726"),
    Category(25, "Okay Candidate", "👍", "#FF9800"),
    Category(0, "Not Recommended", "❌", "#F44336"),
)

ALLOWED_EXTENSIONS = ("pdf", "docx", "txt")

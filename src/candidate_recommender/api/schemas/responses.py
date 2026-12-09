from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

Recommendation = Literal["Strong Yes", "Yes", "Maybe", "No"]
SummarySource = Literal["llm", "template", "pending"]


class ContactInfo(BaseModel):
    email: str | None = None
    phone: str | None = None
    linkedin: str | None = None
    github: str | None = None
    location: str | None = None
    website: str | None = None


class CandidateResult(BaseModel):
    rank: int
    candidate_name: str
    filename: str
    percentage_score: float
    composite_score: float
    similarity_score: float  # raw cosine similarity
    semantic_score: float  # calibrated 0–1 semantic match (what the composite uses)
    skill_coverage_score: float | None  # None: the job lists no recognisable skills
    experience_score: float | None  # None: the job states no years of experience
    category: str
    category_emoji: str
    category_color: str
    matching_skills: list[str]
    fit_summary: str
    strengths: list[str] = []
    gaps: list[str] = []
    evidence: list[str] = []
    recommendation: Recommendation | None = None
    # "pending": ranked, assessment not written yet (streaming only)
    summary_source: SummarySource = "template"
    summary_model: str | None = None  # "provider/model" when the LLM wrote it
    contact: ContactInfo


class AssessmentUpdate(BaseModel):
    """One candidate's finished assessment (`assessment` event on /rank/stream)."""

    rank: int
    fit_summary: str
    strengths: list[str]
    gaps: list[str]
    recommendation: Recommendation | None
    summary_source: SummarySource
    summary_model: str | None
    matching_skills: list[str]
    evidence: list[str] = []


class SkippedFile(BaseModel):
    """An upload that wasn't ranked, and why."""

    filename: str
    reason: str


class RankResponse(BaseModel):
    total_processed: int  # resumes ranked, after skipped files and duplicates
    total_duration_ms: int
    job_description: str
    candidates: list[CandidateResult]
    skipped_files: list[SkippedFile] = []


class ExtractResponse(BaseModel):
    candidate_name: str
    skills: list[str]
    contact: ContactInfo


class HealthResponse(BaseModel):
    status: str
    embedding_model: str
    embedding_device: str
    # "ollama", "local" (an OpenAI-compatible server on this machine), or the
    # hosted API used with your own key: "groq", "cerebras", "openai", or a
    # custom endpoint's host such as "openrouter.ai"
    llm_provider: str
    llm_model: str
    llm_available: bool
    summary_mode: Literal["llm", "template"]

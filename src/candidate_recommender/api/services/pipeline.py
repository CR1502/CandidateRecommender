"""
Main processing pipeline: files → text → embeddings → rank → (enrich → assess)
per candidate.

`run_ranking_pipeline` returns the finished result. `stream_ranking_pipeline`
(used by POST /api/rank/stream) yields the ranked list as soon as scoring is
done, then each candidate's assessment as it finishes, so the UI can show
results in about a second while the LLM writes notes.
"""

from __future__ import annotations

import asyncio
import heapq
import io
import re
import threading
import time
from collections.abc import AsyncIterator, Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from typing import Any

from fastapi import UploadFile
from loguru import logger

from candidate_recommender.api.schemas.responses import (
    AssessmentUpdate,
    CandidateResult,
    ContactInfo,
    ExtractResponse,
    RankResponse,
    SkippedFile,
)
from candidate_recommender.config import get_settings
from candidate_recommender.core.embeddings import EmbeddingEngine
from candidate_recommender.core.enricher import enrich_candidate
from candidate_recommender.core.file_processor import FileProcessor
from candidate_recommender.core.summarizer import CandidateSummarizer
from candidate_recommender.core.text_cleaner import TextCleaner

_settings = get_settings()
_file_processor = FileProcessor(max_file_size_mb=_settings.max_file_size_mb)
_text_cleaner = TextCleaner()
_HEARTBEAT_SECONDS = 15
# A file needs a few real words to rank; divider-only text cleans to nothing.
_WORD = re.compile(r"[^\W\d_]{2,}")
_MIN_WORDS = 5

# progress(stage, done, total). Stages, in order: extracting, ranking,
# assessing (which includes following each candidate's GitHub/portfolio links).
Progress = Callable[[str, int, int], None]


def _no_progress(stage: str, done: int, total: int) -> None:
    pass


def _ignore(_: Any) -> None:
    pass


def _run_ranking_sync(
    job_description: str,
    file_payloads: list[tuple[str, bytes]],
    embedding_engine: EmbeddingEngine,
    summarizer: CandidateSummarizer,
    top_k: int,
    progress: Progress = _no_progress,
    on_ranked: Callable[[RankResponse], None] = _ignore,
    on_assessed: Callable[[AssessmentUpdate], None] = _ignore,
    stop: threading.Event | None = None,
) -> RankResponse:
    """`stop`, once set (the client went away), cancels assessments not yet started."""
    start = time.time()

    # --- 1. Extract text; every file is ranked or skipped with a reason ---
    resumes: list[dict] = []
    skipped: list[SkippedFile] = []
    first_with_text: dict[str, str] = {}  # cleaned-text hash -> first filename

    def skip(filename: str, reason: str) -> None:
        logger.warning(f"Skipping {filename}: {reason}")
        skipped.append(SkippedFile(filename=filename, reason=reason))

    for i, (filename, content) in enumerate(file_payloads):
        progress("extracting", i, len(file_payloads))
        file_obj = io.BytesIO(content)
        is_valid, err = _file_processor.validate_file(file_obj, filename)
        if not is_valid:
            skip(filename, f"{err}.")
            continue
        try:
            file_obj.seek(0)
            raw_text, candidate_name = _file_processor.process_file(file_obj, filename)
        except Exception as e:
            logger.error(f"Failed to process {filename}: {e}")
            skip(filename, "Couldn't read the file. It may be damaged or password-protected.")
            continue
        text = _text_cleaner.prepare_for_embedding(raw_text or "")
        digest = EmbeddingEngine.text_hash(text)
        if not raw_text or len(raw_text.strip()) < 50:
            skip(
                filename, "Too little text to rank. Scanned PDFs (images of text) aren't supported."
            )
        elif len(_WORD.findall(text)) < _MIN_WORDS:
            skip(filename, "No readable words, only symbols or divider lines.")
        elif digest in first_with_text:
            skip(filename, f"Same text as {first_with_text[digest]}, so it was ranked once.")
        else:
            first_with_text[digest] = filename
            resumes.append(
                {
                    "filename": filename,
                    "candidate_name": candidate_name,
                    "raw_text": raw_text,
                    "text": text,
                }
            )
    progress("extracting", len(file_payloads), len(file_payloads))

    if not resumes:
        reasons = " ".join(f"{s.filename}: {s.reason}" for s in skipped)
        raise ValueError(f"No valid resume text could be extracted. {reasons}".strip())

    # --- 2. Rank ---
    progress("ranking", 0, 1)
    ranked = embedding_engine.rank_candidates(job_description, resumes, top_k=top_k)
    progress("ranking", 1, 1)

    # --- 3. Contact info and keyword skill matches (on raw text) ---
    jd_skills = {s.lower() for s in _text_cleaner.extract_key_skills(job_description)}
    for candidate in ranked:
        raw = candidate.get("raw_text", candidate["text"])
        candidate["contact"] = _text_cleaner.extract_contact_details(raw)
        candidate["matching_skills"] = [
            s for s in _text_cleaner.extract_key_skills(raw) if s.lower() in jd_skills
        ]

    def response(candidates: list[dict]) -> RankResponse:
        return RankResponse(
            total_processed=len(resumes),
            total_duration_ms=int((time.time() - start) * 1000),
            job_description=job_description,
            candidates=[_to_candidate_result(c) for c in candidates],
            skipped_files=skipped,
        )

    # The ranking is final here; assessments only add notes. Send it now.
    for candidate in ranked:
        candidate.setdefault("summary_source", "pending")
    on_ranked(response(ranked))
    if stop is not None and stop.is_set():
        return response(ranked)

    # --- 4. Per candidate: follow GitHub/portfolio links, then assess ---
    # Pipelined: a candidate can be assessed as soon as its own links are
    # fetched, not after everyone's. Each free assessment slot goes to the
    # best-ranked candidate that's ready, so notes arrive best first rather
    # than in whatever order the fetches finished. Enrichment only feeds the
    # LLM, so it's skipped when summaries come from the template.
    use_llm = summarizer.llm_available()
    total = len(ranked)
    progress("assessing", 0, total)
    done_count = 0

    def publish(candidate, assessment):
        nonlocal done_count
        summarizer.apply(candidate, assessment)
        done_count += 1
        on_assessed(_to_assessment_update(candidate))
        progress("assessing", done_count, total)

    def stopped() -> bool:
        return stop is not None and stop.is_set()

    if not use_llm:
        for candidate in ranked:
            if stopped():
                break
            publish(candidate, summarizer.assess_candidate(candidate, job_description, False))
        return response(ranked)

    enrich_pool = ThreadPoolExecutor(max_workers=4)
    pending: dict[Future, tuple[str, dict]] = (
        {enrich_pool.submit(_enrich, candidate): ("enrich", candidate) for candidate in ranked}
        if not stopped()
        else {}
    )
    ready: list[tuple[int, dict]] = []  # heap of (rank, candidate) with links fetched
    in_flight = 0

    def start_ready() -> None:
        nonlocal in_flight
        while ready and in_flight < summarizer.concurrency and not stopped():
            _, candidate = heapq.heappop(ready)
            job = summarizer.submit_assessment(candidate, job_description, stop)
            pending[job] = ("assess", candidate)
            in_flight += 1

    try:
        while pending and not stopped():
            finished, _ = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
            for future in finished:
                if stopped():
                    break
                kind, candidate = pending.pop(future)
                if kind == "enrich":
                    heapq.heappush(ready, (candidate["rank"], candidate))
                else:
                    in_flight -= 1
                    publish(candidate, future.result())
            start_ready()
    finally:
        for future in pending:
            future.cancel()
        enrich_pool.shutdown(wait=False, cancel_futures=True)

    return response(ranked)


def _enrich(candidate: dict[str, Any]) -> None:
    """Add context from the candidate's GitHub and portfolio links (best effort)."""
    raw = candidate.get("raw_text", candidate["text"])
    try:
        ctx = enrich_candidate(raw, candidate.get("contact", {}))
    except Exception as e:
        logger.warning(f"Enrichment failed for {candidate['filename']}: {e}")
        return
    if ctx:
        # Stored on the candidate itself: names (and filenames) can collide.
        candidate["enriched_context"] = ctx
        logger.info(
            f"Enriched {candidate['candidate_name']} ({len(ctx)} chars from online profiles)"
        )


async def _read_uploads(files: list[UploadFile]) -> list[tuple[str, bytes]]:
    return [(f.filename or "upload", await f.read()) for f in files]


async def run_ranking_pipeline(
    job_description: str,
    files: list[UploadFile],
    embedding_engine: EmbeddingEngine,
    summarizer: CandidateSummarizer,
    top_k: int = 10,
) -> RankResponse:
    file_payloads = await _read_uploads(files)
    stop = threading.Event()
    try:
        return await asyncio.to_thread(
            _run_ranking_sync,
            job_description,
            file_payloads,
            embedding_engine,
            summarizer,
            top_k,
            stop=stop,
        )
    finally:
        stop.set()


async def stream_ranking_pipeline(
    job_description: str,
    files: list[UploadFile],
    embedding_engine: EmbeddingEngine,
    summarizer: CandidateSummarizer,
    top_k: int = 10,
) -> AsyncIterator[dict[str, Any]]:
    """
    Run the pipeline in a worker thread, yielding as it goes:

    - {"event": "progress", "stage", "done", "total"}
    - {"event": "ranked", "data": RankResponse} once scoring is done; every
      candidate's summary_source is "pending"
    - {"event": "assessment", "data": AssessmentUpdate} per candidate
    - {"event": "result", "data": RankResponse} last, with everything

    or raising what the pipeline raised.
    """
    file_payloads = await _read_uploads(files)
    loop = asyncio.get_running_loop()
    events: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    stop = threading.Event()

    def emit(event: dict[str, Any]) -> None:
        if not stop.is_set():
            loop.call_soon_threadsafe(events.put_nowait, event)

    def progress(stage: str, done: int, total: int) -> None:
        emit({"event": "progress", "stage": stage, "done": done, "total": total})

    task = asyncio.create_task(
        asyncio.to_thread(
            _run_ranking_sync,
            job_description,
            file_payloads,
            embedding_engine,
            summarizer,
            top_k,
            progress,
            lambda ranked: emit({"event": "ranked", "data": ranked}),
            lambda update: emit({"event": "assessment", "data": update}),
            stop,
        )
    )
    getter = asyncio.create_task(events.get())
    try:
        while True:
            finished, _ = await asyncio.wait(
                {getter, task}, timeout=_HEARTBEAT_SECONDS, return_when=asyncio.FIRST_COMPLETED
            )
            if getter in finished:
                yield getter.result()
                getter = asyncio.create_task(events.get())
            if task in finished:
                getter.cancel()
                break
            if not finished:
                yield {"event": "heartbeat"}
        while not events.empty():
            yield events.get_nowait()
        yield {"event": "result", "data": task.result()}  # re-raises pipeline errors
    finally:
        # Runs when the client disconnects mid-stream (generator closed/cancelled)
        stop.set()
        getter.cancel()
        if not task.done():
            task.cancel()
        elif not task.cancelled():
            task.exception()


def _run_extract_sync(
    filename: str, content: bytes, summarizer: CandidateSummarizer
) -> ExtractResponse:
    file_obj = io.BytesIO(content)
    is_valid, err = _file_processor.validate_file(file_obj, filename)
    if not is_valid:
        raise ValueError(err)
    file_obj.seek(0)
    raw_text, candidate_name = _file_processor.process_file(file_obj, filename)
    return ExtractResponse(
        candidate_name=candidate_name,
        skills=summarizer.extract_skills(raw_text),
        contact=ContactInfo(**_text_cleaner.extract_contact_details(raw_text)),
    )


async def run_extract_pipeline(
    file: UploadFile, summarizer: CandidateSummarizer
) -> ExtractResponse:
    content = await file.read()
    return await asyncio.to_thread(
        _run_extract_sync, file.filename or "upload", content, summarizer
    )


def _to_candidate_result(c: dict) -> CandidateResult:
    raw_contact = c.get("contact", {})
    contact = ContactInfo(**raw_contact) if isinstance(raw_contact, dict) else ContactInfo()
    return CandidateResult(
        rank=c["rank"],
        candidate_name=c["candidate_name"],
        filename=c.get("filename", ""),
        percentage_score=c["percentage_score"],
        composite_score=c["composite_score"],
        similarity_score=c["similarity_score"],
        semantic_score=c["semantic_score"],
        skill_coverage_score=c["skill_coverage_score"],
        experience_score=c["experience_score"],
        category=c["category"],
        category_emoji=c["category_emoji"],
        category_color=c["category_color"],
        matching_skills=c.get("matching_skills", []),
        fit_summary=c.get("fit_summary", ""),
        strengths=c.get("strengths", []),
        gaps=c.get("gaps", []),
        evidence=c.get("evidence", []),
        recommendation=c.get("recommendation"),
        summary_source=c.get("summary_source", "template"),
        summary_model=c.get("summary_model"),
        contact=contact,
    )


def _to_assessment_update(c: dict) -> AssessmentUpdate:
    return AssessmentUpdate(
        rank=c["rank"],
        fit_summary=c.get("fit_summary", ""),
        strengths=c.get("strengths", []),
        gaps=c.get("gaps", []),
        evidence=c.get("evidence", []),
        recommendation=c.get("recommendation"),
        summary_source=c.get("summary_source", "template"),
        summary_model=c.get("summary_model"),
        matching_skills=c.get("matching_skills", []),
    )

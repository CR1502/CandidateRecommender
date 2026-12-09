"""
API tests for /rank, /rank/stream, /extract and /health with the ML model
mocked and the LLM unavailable (template summaries, dictionary skills),
except where a test supplies a fake LLM.
"""

import asyncio
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

import numpy as np
import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient

from candidate_recommender.api.dependencies import get_embedding_engine, get_summarizer
from candidate_recommender.api.main import app
from candidate_recommender.api.services.pipeline import _run_ranking_sync, stream_ranking_pipeline
from candidate_recommender.core.embeddings import EmbeddingEngine
from candidate_recommender.core.summarizer import CandidateSummarizer

from .conftest import FakeLLM

JOB = (
    "Senior Python developer. Requirements: 5+ years of Python, Docker, "
    "Kubernetes and REST APIs experience."
)


def _resume(name: str, body: str) -> bytes:
    return f"{name}\n{body}\n".encode() * 3  # comfortably above the 50-char minimum


def _engine() -> EmbeddingEngine:
    model = Mock()
    model.to.return_value = model
    model.max_seq_length = 512
    model.get_sentence_embedding_dimension.return_value = 4

    def encode(texts, **kwargs):
        rng = np.random.default_rng(0)
        shape = (len(texts), 4) if isinstance(texts, list) else (4,)
        vecs = rng.random(shape)
        return vecs / np.linalg.norm(vecs, axis=-1, keepdims=True)

    model.encode.side_effect = encode

    with patch("candidate_recommender.core.embeddings.SentenceTransformer", return_value=model):
        return EmbeddingEngine("test-model")


def _client_with(summarizer: CandidateSummarizer):
    engine = _engine()
    app.dependency_overrides[get_embedding_engine] = lambda: engine
    app.dependency_overrides[get_summarizer] = lambda: summarizer
    return TestClient(app)


@pytest.fixture
def client(offline_llm):
    yield _client_with(CandidateSummarizer(client=offline_llm))
    app.dependency_overrides.clear()


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["summary_mode"] == "template"
    assert body["llm_available"] is False
    assert body["llm_provider"] == "ollama" and body["llm_model"] == "fake-model"


def test_rank_reports_all_processed_files_not_just_top_k(client):
    files = [
        (
            "files",
            (
                f"candidate_{i}.txt",
                _resume(f"Person {i}", "Python and Docker, 6 years."),
                "text/plain",
            ),
        )
        for i in range(3)
    ]
    resp = client.post("/api/rank", data={"job_description": JOB, "top_k": 2}, files=files)

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["total_processed"] == 3
    assert len(body["candidates"]) == 2
    assert [c["rank"] for c in body["candidates"]] == [1, 2]
    assert "Python" in body["candidates"][0]["matching_skills"]


def test_rank_skips_unrankable_files_with_a_reason_for_each(client):
    readable = _resume("Jane Doe", "Python and Docker, 6 years.")
    files = [
        ("files", ("jane.txt", readable, "text/plain")),
        ("files", ("divider.txt", ("=" * 40 + "\n").encode() * 5, "text/plain")),
        ("files", ("dashes.txt", ("-" * 40 + "\n").encode() * 5, "text/plain")),
        ("files", ("jane_copy.txt", readable, "text/plain")),
        ("files", ("short.txt", b"too short", "text/plain")),
        ("files", ("blank.txt", b"", "text/plain")),
    ]
    resp = client.post("/api/rank", data={"job_description": JOB}, files=files)

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert [c["filename"] for c in body["candidates"]] == ["jane.txt"]
    assert body["total_processed"] == 1
    reasons = {f["filename"]: f["reason"] for f in body["skipped_files"]}
    assert set(reasons) == {"divider.txt", "dashes.txt", "jane_copy.txt", "short.txt", "blank.txt"}
    assert "divider" in reasons["divider.txt"] and "divider" in reasons["dashes.txt"]
    assert "jane.txt" in reasons["jane_copy.txt"]
    assert "Scanned" in reasons["short.txt"]
    assert "empty" in reasons["blank.txt"]


def test_rank_rejects_unsupported_extension(client):
    files = [("files", ("resume.exe", b"binary", "application/octet-stream"))]
    resp = client.post("/api/rank", data={"job_description": JOB}, files=files)
    assert resp.status_code == 415


def test_rank_with_only_unreadable_files_returns_422_detail(client):
    files = [("files", ("empty.txt", b"too short", "text/plain"))]
    resp = client.post("/api/rank", data={"job_description": JOB}, files=files)
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert "No valid resume text" in detail and "empty.txt: Too little text" in detail


def test_extract(client):
    content = b"Jane Doe\njane@example.com\nSkills: Python, Docker, Kubernetes\n"
    resp = client.post("/api/extract", files={"file": ("jane_doe.txt", content, "text/plain")})

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["contact"]["email"] == "jane@example.com"
    assert {"Python", "Docker", "Kubernetes"} <= set(body["skills"])


def test_rank_rejects_too_many_files(client):
    from candidate_recommender.config import get_settings

    limit = get_settings().max_files_per_upload
    files = [
        ("files", (f"r{i}.txt", _resume(f"Person {i}", "Python"), "text/plain"))
        for i in range(limit + 1)
    ]
    resp = client.post("/api/rank", data={"job_description": JOB}, files=files)
    assert resp.status_code == 413


def test_internal_errors_do_not_leak_details(client):
    with patch(
        "candidate_recommender.api.routers.rank.run_ranking_pipeline",
        side_effect=RuntimeError("secret internal path /opt/models"),
    ):
        files = [("files", ("a.txt", _resume("A", "Python"), "text/plain"))]
        resp = client.post("/api/rank", data={"job_description": JOB}, files=files)

    assert resp.status_code == 500
    assert "secret" not in resp.json()["detail"]


def test_spa_fallback_serves_index_for_client_routes(tmp_path):
    from fastapi import FastAPI

    from candidate_recommender.api.main import SPAStaticFiles

    (tmp_path / "index.html").write_text("<div id=root></div>")
    (tmp_path / "app.js").write_text("console.log(1)")
    spa = FastAPI()
    spa.mount("/", SPAStaticFiles(directory=tmp_path, html=True))
    web = TestClient(spa)

    assert web.get("/app.js").text == "console.log(1)"
    assert web.get("/results").text == "<div id=root></div>"  # client route
    assert web.get("/api/missing").status_code == 404  # API 404s stay 404s
    assert web.get("/assets/missing.js").status_code == 404  # missing files stay 404s


def _sse_events(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        if block.startswith(":"):
            continue
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def _stream_files(n: int = 3):
    return [
        (
            "files",
            (f"c{i}.txt", _resume(f"Person {i}", "Python and Docker, 6 years."), "text/plain"),
        )
        for i in range(n)
    ]


def test_rank_stream_sends_ranking_first_then_assessments_then_result(client):
    resp = client.post("/api/rank/stream", data={"job_description": JOB}, files=_stream_files())

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = _sse_events(resp.text)
    names = [name for name, _ in events]
    assert names[-1] == "result"
    assert names.count("ranked") == 1 and names.count("assessment") == 3
    first_assessment = names.index("assessment")
    assert names.index("ranked") < first_assessment

    stages = [data["stage"] for name, data in events if name == "progress"]
    assert stages.index("extracting") < stages.index("ranking") < stages.index("assessing")
    last_assess = [d for n, d in events if n == "progress" and d["stage"] == "assessing"][-1]
    assert last_assess["done"] == last_assess["total"] == 3

    ranked = next(d for n, d in events if n == "ranked")
    assert [c["rank"] for c in ranked["candidates"]] == [1, 2, 3]
    assert all(c["summary_source"] == "pending" for c in ranked["candidates"])

    updates = [d for n, d in events if n == "assessment"]
    assert sorted(u["rank"] for u in updates) == [1, 2, 3]
    assert all(u["summary_source"] == "template" and u["fit_summary"] for u in updates)

    result = events[-1][1]
    assert result["total_processed"] == 3
    assert all(c["summary_source"] == "template" for c in result["candidates"])
    # The final result agrees with the streamed updates
    by_rank = {u["rank"]: u["fit_summary"] for u in updates}
    assert all(c["fit_summary"] == by_rank[c["rank"]] for c in result["candidates"])


def _cited_reply():
    quote = "Python and Docker, 6 years."
    return {
        "summary": "The candidate built Python services with Docker.",
        "summary_quote": quote,
        "strengths": [{"text": "Python", "quote": quote}],
        "gaps": [],
        "matching_skills": ["Python"],
        "recommendation": "Yes",
        "recommendation_quote": quote,
    }


def test_rank_stream_labels_model_and_sends_keepalive_during_assessment():
    fake = FakeLLM(replies=[_cited_reply()] * 3)
    fake.provider = "groq"
    summarizer = CandidateSummarizer(client=fake, concurrency=3)
    generate = fake.generate_json

    def delayed(*args, **kwargs):
        time.sleep(0.05)
        return generate(*args, **kwargs)

    try:
        with (
            patch("candidate_recommender.api.services.pipeline.enrich_candidate", return_value=""),
            patch("candidate_recommender.api.services.pipeline._HEARTBEAT_SECONDS", 0.005),
            patch.object(fake, "generate_json", side_effect=delayed),
        ):
            client = _client_with(summarizer)
            resp = client.post(
                "/api/rank/stream", data={"job_description": JOB}, files=_stream_files()
            )
    finally:
        app.dependency_overrides.clear()
        summarizer.close()

    updates = [d for n, d in _sse_events(resp.text) if n == "assessment"]
    assert len(fake.calls) == 3
    assert all(u["summary_source"] == "llm" and u["recommendation"] == "Yes" for u in updates)
    assert all(u["summary_model"] == "groq/fake-model" for u in updates)
    assert all(u["evidence"] for u in updates)
    assert ": keep-alive\n\n" in resp.text


def test_rank_stream_reports_pipeline_errors_as_error_event(client):
    files = [("files", ("empty.txt", b"too short", "text/plain"))]
    resp = client.post("/api/rank/stream", data={"job_description": JOB}, files=files)
    assert resp.status_code == 200
    [(name, data)] = [e for e in _sse_events(resp.text) if e[0] != "progress"]
    assert name == "error" and "No valid resume text" in data["detail"]


def test_rank_stream_validates_before_streaming(client):
    files = [("files", ("resume.exe", b"binary", "application/octet-stream"))]
    resp = client.post("/api/rank/stream", data={"job_description": JOB}, files=files)
    assert resp.status_code == 415


def test_stopping_the_pipeline_skips_assessments_not_yet_started():
    stop = threading.Event()
    fake = FakeLLM(replies=[_cited_reply()] * 5)
    summarizer = CandidateSummarizer(client=fake, concurrency=1)
    generate = fake.generate_json

    def stop_after_call(*args, **kwargs):
        reply = generate(*args, **kwargs)
        stop.set()
        return reply

    payloads = [
        (f"c{i}.txt", _resume(f"Person {i}", "Python and Docker, 6 years.")) for i in range(5)
    ]
    with (
        patch("candidate_recommender.api.services.pipeline.enrich_candidate", return_value=""),
        patch.object(fake, "generate_json", side_effect=stop_after_call),
    ):
        _run_ranking_sync(JOB, payloads, _engine(), summarizer, top_k=5, stop=stop)
    summarizer.close()
    assert len(fake.calls) == 1


def test_free_assessment_slots_go_to_the_best_ready_candidate():
    # The top candidate's links finish last. The first candidate ready takes the
    # idle slot; once everyone is ready, the best-ranked waiting goes next.
    fake = FakeLLM(replies=[_cited_reply()] * 5)
    summarizer = CandidateSummarizer(client=fake, concurrency=1)
    generate = fake.generate_json
    first_call_started = threading.Event()
    all_enriched = threading.Event()
    enriched = []
    lock = threading.Lock()

    def first_call_waits_for_everyone(*args, **kwargs):
        if not fake.calls:
            first_call_started.set()
            all_enriched.wait(5)
            time.sleep(0.05)  # let the pipeline queue the last candidates
        return generate(*args, **kwargs)

    def enrich_top_candidate_last(candidate):
        if candidate["rank"] == 1:
            first_call_started.wait(5)
        with lock:
            enriched.append(candidate["rank"])
            if len(enriched) == 5:
                all_enriched.set()

    payloads = [
        (f"c{i}.txt", _resume(f"Person {i}", "Python and Docker, 6 years.")) for i in range(5)
    ]
    order = []
    with (
        patch("candidate_recommender.api.services.pipeline._enrich", enrich_top_candidate_last),
        patch.object(fake, "generate_json", side_effect=first_call_waits_for_everyone),
    ):
        _run_ranking_sync(
            JOB, payloads, _engine(), summarizer, top_k=5,
            on_assessed=lambda update: order.append(update.rank),
        )  # fmt: skip
    summarizer.close()
    assert sorted(order) == [1, 2, 3, 4, 5]
    assert order[0] != 1  # the idle slot didn't wait for the top candidate's links
    assert order[1:] == sorted(order[1:])  # then best first, not fetch-finish order


def test_two_rankings_share_one_assessment_slot():
    fake = FakeLLM(replies=[_cited_reply()] * 2)
    summarizer = CandidateSummarizer(client=fake, concurrency=1)
    both_submitted = threading.Event()
    first_started = threading.Event()
    release = threading.Event()
    generate = fake.generate_json
    submit = summarizer.submit_assessment
    submissions = []

    def hold_slot(*args, **kwargs):
        reply = generate(*args, **kwargs)
        first_started.set()
        assert release.wait(3)
        return reply

    def submit_and_signal(*args, **kwargs):
        future = submit(*args, **kwargs)
        submissions.append(future)
        if len(submissions) == 2:
            both_submitted.set()
        return future

    payloads = [("candidate.txt", _resume("Person", "Python and Docker, 6 years."))]
    with (
        patch("candidate_recommender.api.services.pipeline.enrich_candidate", return_value=""),
        patch.object(fake, "generate_json", side_effect=hold_slot),
        patch.object(summarizer, "submit_assessment", side_effect=submit_and_signal),
        ThreadPoolExecutor(max_workers=2) as callers,
    ):
        runs = [
            callers.submit(_run_ranking_sync, JOB, payloads, _engine(), summarizer, 1)
            for _ in range(2)
        ]
        try:
            assert both_submitted.wait(3) and first_started.wait(3)
            assert len(fake.calls) == 1
        finally:
            release.set()
        assert all(run.result(timeout=3).candidates[0].summary_source == "llm" for run in runs)
    summarizer.close()


def test_closing_stream_signals_assessment_worker():
    fake = FakeLLM()
    summarizer = CandidateSummarizer(client=fake, concurrency=1)
    started = threading.Event()
    cancelled = threading.Event()

    def wait_for_disconnect(*args, stop, **kwargs):
        started.set()
        if stop.wait(3):
            cancelled.set()
        return _cited_reply()

    async def disconnect():
        upload = UploadFile(
            io.BytesIO(_resume("Person", "Python and Docker, 6 years.")), filename="c.txt"
        )
        stream = stream_ranking_pipeline(JOB, [upload], _engine(), summarizer)
        async for event in stream:
            if event["event"] == "ranked":
                assert await asyncio.to_thread(started.wait, 3)
                await stream.aclose()
                assert await asyncio.to_thread(cancelled.wait, 3)
                break
        else:
            pytest.fail("ranked event was not delivered")

    try:
        with (
            patch("candidate_recommender.api.services.pipeline.enrich_candidate", return_value=""),
            patch.object(fake, "generate_json", side_effect=wait_for_disconnect),
        ):
            asyncio.run(disconnect())
    finally:
        summarizer.close()

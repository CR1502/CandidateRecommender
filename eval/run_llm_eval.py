"""
LLM assessment evaluation (needs a working LLM: Ollama, or LLM_PROVIDER + key).

For each job, ranks all eval resumes with the embedding engine, then has the
LLM assess the top N — the candidates a recruiter would actually read — and
compares its recommendations with the graded labels in data/qrels.json.

    uv run python eval/run_llm_eval.py                       # OLLAMA_MODEL from settings
    OLLAMA_MODEL=qwen3:8b uv run python eval/run_llm_eval.py --top 3
    LLM_PROVIDER=groq GROQ_API_KEY=... uv run python eval/run_llm_eval.py

Metrics
  Exact        recommendation matches the grade (Strong Yes=3, Yes=2, Maybe=1, No=0)
  Within 1     off by at most one step
  False yes    "Yes"/"Strong Yes" for a grade 0–1 resume (lower is better)
  Missed good  "No" for a grade 2–3 resume (lower is better)
  Evidence     verified source excerpts per LLM assessment
  Fallbacks    assessments that failed and used the template instead
  Latency      time from the shortlist appearing to each assessment and to batch completion

Slow: each assessment is one LLM call (~10–30s on a laptop GPU).
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import statistics
import sys
import time
from pathlib import Path

from fastapi import UploadFile
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))
from run_eval import load_dataset  # noqa: E402

from candidate_recommender.api.services.pipeline import stream_ranking_pipeline  # noqa: E402
from candidate_recommender.config import get_settings  # noqa: E402
from candidate_recommender.core.embeddings import EmbeddingEngine  # noqa: E402
from candidate_recommender.core.summarizer import CandidateSummarizer  # noqa: E402

REC_VALUE = {"Strong Yes": 3, "Yes": 2, "Maybe": 1, "No": 0}


async def run() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--top", type=int, choices=range(1, 51), metavar="1–50", default=5)
    parser.add_argument("--json", type=Path, help="also write full results to this file")
    args = parser.parse_args()
    logger.remove()
    logger.add(sys.stderr, level="WARNING")

    settings = get_settings()
    summarizer = CandidateSummarizer.from_settings(settings)
    if not summarizer.llm_available():
        sys.exit(
            f"{settings.llm_provider} model '{settings.resolved_llm_model}' is not available "
            f"at {settings.resolved_llm_base_url}"
        )

    engine = EmbeddingEngine.from_settings(settings)
    jobs, resumes, qrels = load_dataset()
    rows = []
    batches = []
    try:
        for job_id, jd in jobs.items():
            files = [
                UploadFile(io.BytesIO(text.encode()), filename=f"{name}.txt")
                for name, text in resumes.items()
            ]
            # Use the app's streaming pipeline, including enrichment, the shared
            # assessment pool and provider rate limits. This bypasses HTTP so the
            # full eval corpus can be scored in one batch.
            started = time.perf_counter()
            async for event in stream_ranking_pipeline(jd, files, engine, summarizer, args.top):
                now = time.perf_counter()
                if event["event"] == "ranked":
                    ranked_at = now
                    ranked = {c.rank: c for c in event["data"].candidates}
                elif event["event"] == "assessment":
                    update = event["data"]
                    candidate = ranked[update.rank]
                    name = Path(candidate.filename).stem
                    row = {
                        "job": job_id,
                        "resume": name,
                        "grade": qrels.get(job_id, {}).get(name, 0),
                        "score": candidate.percentage_score,
                        "recommendation": update.recommendation,
                        "source": update.summary_source,
                        "seconds": round(now - ranked_at, 1),
                        "summary": update.fit_summary,
                        "gaps": update.gaps,
                        "evidence": update.evidence,
                    }
                    rows.append(row)
                    print(f"{job_id:<18} g{row['grade']} {row['score']:5.1f}% -> {str(row['recommendation']):<10} "
                          f"{row['seconds']:5.1f}s  {name}", flush=True)  # fmt: skip
                elif event["event"] == "result":
                    batches.append(
                        {
                            "job": job_id,
                            "ranked_seconds": round(ranked_at - started, 1),
                            "completed_seconds": round(now - started, 1),
                        }
                    )
    finally:
        summarizer.close()

    llm_rows = [r for r in rows if r["source"] == "llm"]
    diffs = [abs(REC_VALUE[r["recommendation"]] - r["grade"]) for r in llm_rows]
    times = sorted(r["seconds"] for r in rows)
    summary = {
        "model": f"{settings.llm_provider}/{settings.resolved_llm_model}",
        "assessments": len(rows),
        "exact": sum(d == 0 for d in diffs) / max(len(diffs), 1),
        "within_1": sum(d <= 1 for d in diffs) / max(len(diffs), 1),
        "false_yes": sum(r["grade"] <= 1 and REC_VALUE[r["recommendation"]] >= 2 for r in llm_rows),
        "missed_good": sum(r["grade"] >= 2 and r["recommendation"] == "No" for r in llm_rows),
        "evidence_per_llm_assessment": sum(len(r["evidence"]) for r in llm_rows)
        / max(len(llm_rows), 1),
        "fallbacks": len(rows) - len(llm_rows),
        "seconds_p50": statistics.median(times),
        "seconds_p90": times[int(0.9 * (len(times) - 1))],
    }
    print(f"\nModel {summary['model']}: {summary['assessments']} assessments")
    print(f"  exact {summary['exact']:.0%}  within 1 {summary['within_1']:.0%}  "
          f"false yes {summary['false_yes']}  missed good {summary['missed_good']}")  # fmt: skip
    print(
        f"  evidence per LLM assessment {summary['evidence_per_llm_assessment']:.1f}  "
        f"fallbacks {summary['fallbacks']}"
    )
    print(f"  after shortlist p50 {summary['seconds_p50']:.1f}s  p90 {summary['seconds_p90']:.1f}s")
    for batch in batches:
        print(
            f"  {batch['job']:<18} shortlist {batch['ranked_seconds']:.1f}s  complete {batch['completed_seconds']:.1f}s"
        )
    if args.json:
        args.json.write_text(
            json.dumps({"summary": summary, "batches": batches, "rows": rows}, indent=2)
        )


if __name__ == "__main__":
    asyncio.run(run())

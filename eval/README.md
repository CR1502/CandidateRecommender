# Ranking evaluation

A small labelled dataset and a script that measure how well the engine ranks
resumes, so scoring changes are judged by numbers rather than by eye.

```bash
uv run python eval/run_eval.py                      # report
uv run python eval/run_eval.py --min-ndcg 0.93      # fail below a threshold (CI does this)
EMBEDDING_MODEL=BAAI/bge-base-en-v1.5 SEMANTIC_FLOOR=0.5 uv run python eval/run_eval.py
uv run python eval/run_eval.py --data eval/data/heldout                     # held-out set only
uv run python eval/run_eval.py --data eval/data --data eval/data/heldout    # both, ranked as one pool
```

CI also uses `--check-regressions` to require every job to reach 0.80 NDCG@5. It keeps the keyword-stuffed resume fifth or later and the long backend resume third or earlier. The report still shows the more ambitious targets for both cases.

Any setting in `src/candidate_recommender/config.py` can be overridden with an
environment variable for an experiment.

## Dataset

- `data/jobs/`: 6 job descriptions (backend, ML, frontend, SRE, data engineering, marketing).
- `data/resumes/`: 29 synthetic resumes. Contact details are fake, and every link uses the reserved `example.com` domain, so enrichment never looks up a real person.
- `data/qrels.json`: a grade for every job/resume pair. 3 = would interview,
  2 = plausible with gaps, 1 = related but weak, 0 = not relevant (the default for
  unlisted pairs). Grades were set before running any model.

The resumes include deliberate hard cases:

| Resume | Tests |
|---|---|
| `r24_keyword_stuffer_retail` | A retail manager with a long buzzword skills list and no technical work |
| `r25_long_manager_skills_at_end` | A strong backend engineer whose hands-on experience starts past the model's ~512-token window |
| `r02_mid_django_dates_only` | Experience given only as date ranges, never "N years" |
| `r03_java_spring_backend` | A near miss: a strong backend engineer in the wrong language |
| `r27`–`r29` | Long, realistic resumes (one relevant, one with key experience late, one irrelevant) |

### Held-out set

`data/heldout/` has 18 more resumes (`h01`–`h18`), graded against the same six
jobs. They were written and graded in a separate Claude session that wasn't told
what was being tested and saw no model scores; grades were fixed before any
ranking ran. Ten are long multi-role resumes, and the set includes near misses
(Vue instead of React, Rails instead of Python, computer vision instead of NLP),
career changers, relevant experience that is early or buried mid-resume, and
unrelated fields. `data/heldout/NOTES.md` gives a reason for every non-zero grade.

It has been used once, to decide the chunk aggregation below. Treat it as a
check, not a target: a change tuned until the held-out numbers improve makes it
one more training set. With only 2–3 relevant resumes per job in an 18-resume
pool, P@5 tops out at 0.40–0.60 there.

**Limitations.** The dataset is small, synthetic, and the main set was written by the same
person who tuned the scoring, so it risks overfitting. The held-out set was graded by a model, not by
people who hire for these roles. Differences below about
0.01 NDCG are noise. The most valuable next step is adding real, anonymised
resumes graded by the people who hire for those roles.

## Metrics

- **NDCG@5 / NDCG@10**: ranking quality using the graded labels (1.0 is perfect).
- **MRR**: 1 / rank of the first top-graded resume.
- **P@5**: share of the top 5 with grade ≥ 2.
- **Junk@5**: share of the top 5 with grade 0 (lower is better).
- **Calibration**: the mean score for each grade, and how many grade-0 pairs
  score in the "Good Candidate" tier (≥ 50%) or higher. NDCG ignores absolute
  scores, but recruiters read them.

## Results (Phase 3, September 2026)

All runs use the final 29-resume dataset.

| Configuration | NDCG@5 | NDCG@10 | Junk@5 | Grade-0 pairs ≥ Good | Mean score, g0 / g3 |
|---|---|---|---|---|---|
| Original scoring (`main` before Phase 3) | 0.908 | 0.907 | 0.27 | 45 / 138 | 46.1 / 81.8 |
| + calibrated semantic score, missing components renormalised, relevance-gated experience | 0.935 | 0.932 | 0.20 | 3 / 138 | 24.5 / 84.2 |
| + resume chunking (250 words, `max_mean`) | 0.943 | 0.944 | 0.20 | 3 / 138 | 25.1 / 85.8 |
| + experience from employment dates, skill evidence and nice-to-have weighting | 0.948 | 0.957 | 0.20 | 2 / 138 | 25.4 / 86.3 |
| Same scoring, after Phase 4 replaced the resumes' links with `example.com` (**current**) | **0.944** | **0.953** | **0.20** | **3 / 138** | **25.4 / 86.1** |

### Tried and not adopted

| Variant | NDCG@5 | Why not |
|---|---|---|
| `BAAI/bge-base-en-v1.5` (+ chunking) | 0.945 | No better than `bge-small`, 2.5× slower, 3× larger |
| `BAAI/bge-m3` (8k context, no chunking) | 0.924 | Worse, about 16× slower, 2.2GB, and ranked the keyword stuffer #2 |
| Dense + BM25 (20% weight) | 0.952 | Within noise. BM25 is normalised within the uploaded batch, so a single resume always scores 1.0 |
| `bge-reranker-base` cross-encoder, 50/50 with dense | 0.953 | Within noise, 1.1GB, about 3s per job on CPU. On its own it scored 26 grade-0 pairs as Good or better |
| `bge-reranker-v2-m3` cross-encoder, 50/50 with dense | 0.954 | Within noise, 2.2GB, about 4s per job on CPU |
| `CHUNK_AGGREGATION=max` (December 2026) | 0.960 | Won on the main set but lost on the held-out set (see below) |

Semantic calibration was swept over floor ∈ {0.40, 0.45, 0.50, 0.55} and ceiling
∈ {0.80, 0.85, 0.90} on the first 26 resumes, before chunking. NDCG stayed flat (0.906–0.935). 0.45 / 0.85 gave the
cleanest tier separation without pushing any grade-3 pair below "Good".
Changing the embedding model changes its cosine range, so re-sweep these values
(`SEMANTIC_FLOOR`, `SEMANTIC_CEILING`) when you switch models.

### Chunk aggregation, checked on the held-out set (December 2026)

`max` scores a resume by its best-matching 250-word chunk; `max_mean` (the
default) averages that with the mean of all chunks.

| Data | `max_mean` NDCG@5 / @10 | `max` NDCG@5 / @10 |
|---|---|---|
| Main set (29 resumes) | 0.944 / 0.953 | 0.960 / 0.960 |
| Held-out set (18) | **0.971 / 0.969** | 0.957 / 0.968 |
| Both pooled (47) | 0.963 / 0.964 | 0.976 / 0.968 |

On the main set `max` helped every weak job and both traps (`r25` to #2 for
backend, the keyword stuffer to #6). On the held-out set it let one matching
chunk lift long resumes into the wrong job's top 5: the ex-SRE platform director
into backend, and the streaming data engineer into marketing. Calibration was
the same under both (grade-0 pairs ≥ Good: 3/138 main, 1/87 held-out). The
pooled gain comes from the main set it was chosen on, so `max_mean` stays.

### Known remaining errors

- The keyword stuffer still ranks #5 for the data engineering job (score 44, "Okay").
- For the ML job, the MLOps engineer (grade 1) ranks #2, ahead of the NLP data scientist (grade 2).
- `r25` ranks #3 for the backend job, behind a grade-2 Go engineer.
- Held-out: for the SRE job, the platform director whose hands-on SRE work ended
  in 2020 (grade 2) ranks above the current SRE (grade 3). Scoring doesn't weight
  how recent the relevant experience is.
- Held-out: the four-year FastAPI developer (grade 0 for SRE) scores 53, "Good", for the SRE job.

## LLM assessments

`run_llm_eval.py` ranks every resume per job, has the LLM assess the top 5 (what
a recruiter reads), and compares its recommendation (Strong Yes = 3 … No = 0)
with the grades. It runs the same streamed ranking and assessment pipeline as the app, including enrichment and configured parallelism. It reports time to the shortlist, time to each assessment, and time to finish the batch. Use a configured Ollama or hosted model.

```bash
uv run python eval/run_llm_eval.py                     # OLLAMA_MODEL from settings
OLLAMA_MODEL=qwen3:8b uv run python eval/run_llm_eval.py
```

### Historical baseline (September 2026)

These results came from the earlier serial evaluator, before source excerpts were required.

| Model | Exact | Within 1 | False "Yes" (grade 0–1) | Missed good ("No" for grade 2–3) | Ungrounded skills | Fallbacks | Latency p50 / p90 |
|---|---|---|---|---|---|---|---|
| `gemma4:12b` (default) | 63% | 100% | 2 / 30 | 0 / 30 | 3% (dropped) | 0 | 18s / 22s |

Measured on an 18GB M3 Pro with `LLM_CONCURRENCY=1` and `LLM_NUM_CTX=6144`.
The two false "Yes" answers were backend engineers with Kubernetes and Terraform
experience for the SRE job, which is arguably defensible.

The LLM catches cases the ranking misses: it said "No" to the keyword-stuffed
retail resume everywhere (including where it ranked #5), and "Strong Yes" to
`r25`, whose hands-on experience the ranking under-weights.

Memory matters more than the model. With `LLM_CONCURRENCY=2` and an 8K context,
on the same machine with other apps open, macOS swapped heavily and generation
fell from ~16 to 1–3 tokens a second (65–175s per candidate). With one request
at a time and a 6K context, it held at 18s.

Not yet compared: `qwen3:8b` (~5GB, faster and lighter). Run the command above
once it's pulled.

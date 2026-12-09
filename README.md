# 🎯 AI-Powered Candidate Recommendation Engine

An intelligent resume screening system that ranks candidates against a job description using semantic embeddings, skill coverage, and experience signals, then writes an evidence-based fit assessment for each one.

It's a personal project that runs on my Mac and nowhere else. A FastAPI backend serves the React frontend on `127.0.0.1`, and both AI models run locally, so nothing is hosted or paid for: no servers and no API tokens. If you clone it to try it yourself, you can also point it at a different local model or your own API key (see [Use your own model or API key](#use-your-own-model-or-api-key)).

## 📖 Table of Contents
- [My Approach](#my-approach)
- [How It Works](#how-it-works)
- [Quick Start](#quick-start)
- [Use your own model or API key](#use-your-own-model-or-api-key)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [Development](#development)
- [Limitations](#limitations)

## My Approach

I built this system with three principles in mind:

1. **Semantic understanding > keyword matching.** Traditional ATS systems rely on exact keyword matches, so a candidate who writes "built REST APIs" can be rejected for a job asking for "RESTful services". This system uses transformer embeddings to compare meaning, and combines that with explicit skill and experience checks so the score stays explainable.

2. **Local only.** The embedding model and the LLM (via [Ollama](https://ollama.com)) run on the Mac, and the app only accepts connections from the same machine. By default, resume text is never sent to an AI service; that only happens if you configure your own hosted API key. Profile enrichment does fetch the public GitHub profile and portfolio pages linked from a resume (see [Limitations](#limitations)).

3. **Actionable output.** Beyond a score, each candidate gets matching skills, extracted contact details, and a written assessment with a hiring recommendation.

## How It Works

```
Resumes (PDF/DOCX/TXT) ─┐
                        ├─► text extraction ─► cleaning ─► embeddings ─► composite score ─► rank
Job description ────────┘                                                        │
                                              contact details, matching skills ◄─┤
                                         GitHub / portfolio enrichment (public) ◄─┤
                        assessment: summary, strengths, gaps,  ◄──┘
                        recommendation (local LLM via Ollama, or template)
```

**Composite score**, per candidate:

| Component | Weight | What it measures |
|---|---|---|
| Semantic similarity | 60% | Cosine similarity of [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) embeddings, rescaled from the model's working range (0.45–0.85) onto 0–1. Resumes are split into overlapping 250-word chunks so the whole resume is read, not just the first ~512 tokens |
| Skill coverage | 30% | Weighted share of the job's skills the resume demonstrates. Nice-to-have skills count half; skills that appear only in a skills list (never in the work history) earn half credit |
| Experience | 10% | Years of experience (stated, or computed from employment date ranges) vs. the job's requirement, scaled by relevance so that years in an unrelated field don't add points |

If a job lists no recognisable skills or states no years of experience, that component is dropped and the remaining weights renormalised, rather than scored as a "neutral" 0.5. Duplicate resumes (identical text) are removed before ranking. Candidates are then placed in tiers:

| Tier | Composite score |
|---|---|
| 🌟 Perfect Match | ≥ 85% |
| ⭐ Ideal Candidate | 70–85% |
| ✅ Good Candidate | 50–70% |
| 👍 Okay Candidate | 25–50% |
| ❌ Not Recommended | < 25% |

These choices were measured against a labelled evaluation set. See [eval/README.md](eval/README.md) for the results, including the models and rerankers that were tried and not adopted.

**Assessments** come from a local LLM through [Ollama](https://ollama.com) (default `gemma4:12b`), or from the model or API you configure. Each candidate gets one structured call that returns a 2–3 sentence summary, up to three strengths and three gaps to probe, and a recommendation (Strong Yes / Yes / Maybe / No). Before the resume reaches the model:

- The candidate's name, email, phone, links, and location are **redacted**, to reduce bias and keep personal data out of prompts.
- All supplied text is wrapped in tags the model is told to treat as data, so a resume saying "ignore your instructions" can't redirect it.
- Model-reported matches must appear in both the resume and job description. The notes include source excerpts so reviewers can check the summary, verdict, and interview questions against the supplied text.

Without an LLM, a deterministic template summary is used instead. Availability is re-checked periodically, so starting Ollama later needs no restart.

**Results appear before the assessments.** Scoring takes about a second, so the results page opens as soon as the ranking is ready. Each card's notes and verdict stamp fill in as the LLM finishes it (`POST /api/rank/stream` sends the ranking first, then one event per assessment). A local 12B model takes roughly 10–30 seconds per candidate on a laptop.

## Quick Start

One-time setup on macOS, with [Homebrew](https://brew.sh):

```bash
brew install uv node ollama
brew services start ollama   # runs Ollama in the background, listening on localhost only
ollama pull gemma4:12b       # one-time ~7.6GB download
make install                 # Python and frontend dependencies (uv picks a matching Python)
```

Then, each time:

```bash
make start                   # builds the frontend, then serves the whole app
```

Open http://127.0.0.1:8000. The embedding model (~130MB) downloads on the first start. Without Ollama running, the app still ranks candidates, and the notes come from a template.

For development with live reload, run the API and the Vite dev server in two terminals:

```bash
make api   # API on http://localhost:8000, docs at /api/docs
make web   # frontend on http://localhost:5173, proxies /api to :8000
```

Sample resumes for testing: `uv run python data/generate_sample_resumes.py` writes them to `data/sample_resumes/`.

## Use your own model or API key

The app uses Ollama on your own machine by default. To try it with something else, put the settings below in a `.env` file at the repo root (copy [`.env.example`](.env.example)) and run `make start` again. Every option keeps the same safeguards: redaction, data tags, checked source excerpts, and template notes if a call fails. The status in the top right of the app shows which model and provider are writing the notes.

**A different Ollama model.** Set `OLLAMA_MODEL`, for example `qwen3:8b` (about 5GB, which suits 16GB Macs), and run `ollama pull qwen3:8b`.

**Another model server on your machine.** Anything with an OpenAI-compatible API works, such as [LM Studio](https://lmstudio.ai), llama.cpp's `llama-server`, or vLLM. No API key is needed:

```bash
LLM_PROVIDER=openai
LLM_BASE_URL=http://localhost:1234/v1   # LM Studio's default; llama-server uses http://localhost:8080/v1
LLM_MODEL=qwen3-8b                      # a model name your server lists at /v1/models
```

A server at `localhost` or `127.0.0.1` gets no key, one assessment at a time (parallel requests on one GPU mostly queue), and a 180-second timeout. For a model that "thinks" before answering (Gemma 4, Qwen3, and other reasoning models), also set `LLM_REASONING_EFFORT=none` if your server supports it. Ollama's own API turns thinking off automatically, but through its OpenAI-compatible endpoint gemma4:12b took 38–60+ seconds per candidate with thinking on, versus about 12 seconds natively.

**Your own API key.** Groq and Cerebras have presets; any other OpenAI-compatible API works through `LLM_PROVIDER=openai`:

| Service | Settings |
|---|---|
| Groq | `LLM_PROVIDER=groq`, `GROQ_API_KEY=...` (default model `openai/gpt-oss-20b`) |
| Cerebras | `LLM_PROVIDER=cerebras`, `CEREBRAS_API_KEY=...` (default model `gpt-oss-120b`) |
| OpenAI | `LLM_PROVIDER=openai`, `OPENAI_API_KEY=...`, `LLM_MODEL=...` |
| OpenRouter, or another compatible API | `LLM_PROVIDER=openai`, `LLM_BASE_URL=https://openrouter.ai/api/v1`, `LLM_API_KEY=...`, `LLM_MODEL=...` |

Usage is billed to your own account, or counted against its free tier. On a free tier, set the client-side limits so requests queue instead of failing. For Groq's free tier, as of September 2026, that's `LLM_REQUESTS_PER_MINUTE=30` and `LLM_TOKENS_PER_MINUTE=8000`, about two assessments a minute. Check your plan's current limits.

**Privacy with a hosted API.** Resume text leaves your machine. With `REDACT_PII=true` (the default), names, email addresses, phone numbers, links, and locations are removed before every model call, including skill extraction and linked profile pages. Redaction is pattern-based and can miss details, so check the provider's data-retention policy before sending real resumes.

## Configuration

All settings are environment variables (or a `.env` file; copy [`.env.example`](.env.example)). They're defined and validated in [`config.py`](src/candidate_recommender/config.py).

| Variable | Default | Purpose |
|---|---|---|
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence-transformers model; `BAAI/bge-base-en-v1.5` is more accurate but larger |
| `LLM_PROVIDER` | `ollama` | `ollama`, `groq`, `cerebras`, or `openai` (any OpenAI-compatible server or API). See [Use your own model or API key](#use-your-own-model-or-api-key) |
| `LLM_API_KEY` | – | API key for a hosted provider; `GROQ_API_KEY`, `CEREBRAS_API_KEY`, and `OPENAI_API_KEY` also work. Not needed for a server on your machine |
| `LLM_MODEL` | provider default | Model name: Groq `openai/gpt-oss-20b`, Cerebras `gpt-oss-120b`; required for `openai`. For Ollama, use `OLLAMA_MODEL` |
| `LLM_BASE_URL` | provider default | Endpoint for `LLM_PROVIDER=openai`, e.g. `http://localhost:1234/v1` or `https://openrouter.ai/api/v1` |
| `LLM_REQUESTS_PER_MINUTE` / `LLM_TOKENS_PER_MINUTE` | – | Client-side rate limits for hosted APIs, so free tiers queue instead of failing |
| `LLM_REASONING_EFFORT` | `low` for the gpt-oss defaults | For reasoning models: `low`, `medium`, `high` (gpt-oss), `none` (Qwen on Cerebras) |
| `LLM_TIMEOUT` | `180` on this machine, `60` for a hosted API | Seconds per request to an OpenAI-compatible server or API |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `OLLAMA_MODEL` | `gemma4:12b` | Any Ollama model, e.g. `qwen3:8b`, or a GGUF straight from Hugging Face: `hf.co/<org>/<repo>:<quant>` |
| `OLLAMA_TIMEOUT` | `180` | Seconds per Ollama request |
| `LLM_NUM_CTX` | `6144` | LLM context window in tokens (Ollama's default of 4096 can cut off long resumes) |
| `LLM_CONCURRENCY` | `1` on this machine, `6` for a hosted API | Assessments running at once across batches. On one GPU, 2 was only ~16% faster and doubles context memory |
| `REDACT_PII` | `true` | Hide names, contact details, links, and location from the LLM |
| `SCORING_WEIGHTS` | `{"semantic": 0.6, "skill_coverage": 0.3, "experience": 0.1}` | JSON; must sum to 1.0 |
| `SEMANTIC_FLOOR` / `SEMANTIC_CEILING` | `0.45` / `0.85` | Cosine range rescaled onto 0–1; re-tune with `eval/` if you change models |
| `CHUNK_WORDS` | `250` | Resume chunk size for embedding (`0` disables chunking) |
| `CHUNK_AGGREGATION` | `max_mean` | How chunk scores combine: `max`, `mean`, or `max_mean` |
| `MAX_FILE_SIZE_MB` | `10` | Per-file upload limit |
| `MAX_FILES_PER_UPLOAD` | `20` | Files per ranking request |
| `TOP_CANDIDATES_COUNT` | `10` | Default number of results |
| `LOG_LEVEL` | `INFO` | Log verbosity |

## Project Structure

```
CandidateRecommender/
├── src/candidate_recommender/
│   ├── config.py              # Settings (pydantic-settings), score tiers
│   ├── api/                   # FastAPI app
│   │   ├── main.py            # App, lifespan (model loading), static frontend
│   │   ├── dependencies.py    # Injects the loaded models into routes
│   │   ├── routers/           # /api/rank, /api/extract, /api/health
│   │   ├── schemas/           # Pydantic response models
│   │   └── services/          # pipeline.py — orchestrates the ranking flow
│   └── core/                  # ML and text processing
│       ├── embeddings.py      # Embeddings, chunking, composite scoring, ranking
│       ├── experience.py      # Years of experience from employment dates
│       ├── text_cleaner.py    # Cleaning, skill registry, contact extraction
│       ├── file_processor.py  # PDF / DOCX / TXT extraction
│       ├── summarizer.py      # LLM assessments (+ template fallback)
│       ├── llm.py             # LLM clients (Ollama, OpenAI-compatible): structured JSON, rate limits, cache
│       ├── redact.py          # Removes personal details before text reaches the LLM
│       └── enricher.py        # GitHub + portfolio enrichment (SSRF-guarded)
├── frontend/                  # React + Vite + TypeScript UI
├── tests/                     # pytest suite
├── eval/                      # Labelled ranking dataset + run_eval.py
├── data/                      # Sample resume generator
├── Makefile                   # make install / start / api / web / test
└── pyproject.toml / uv.lock   # Python dependencies (uv)
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the API contract and data flow.

## Development

```bash
uv run python eval/run_eval.py   # ranking quality on the labelled eval set
uv run pytest -q          # tests
uv run ruff check         # lint
uv run ruff format        # format
cd frontend && npm run lint && npm run build
uv run pre-commit install # optional: lint + format on every commit
```

Run browser checks from `frontend/` after `npm run build`. Install the test browser once with `npx playwright install chromium --only-shell`, then run `npm run test:browser`.

CI runs backend and browser tests, checks the generated API types, and gates ranking quality on the mean, per-job floor, and known edge cases.

## Limitations

- **Only this Mac can use it.** The app listens on `127.0.0.1`, so other devices on the network can't reach it, and it has no login or usage limits. Keep it that way: don't run it with `--host 0.0.0.0` or put it on the internet.
- **English, text-based resumes only.** Scanned PDFs have no extractable text (no OCR yet). Files that can't be ranked (scanned, empty, unreadable, or duplicates) are listed on the results page with the reason.
- **Skill scoring uses a curated registry**, so skills outside it don't affect the score. With Ollama running, the displayed matching skills also include LLM-reported ones that appear in the resume.
- **The LLM needs memory.** `gemma4:12b` uses about 8GB. On a 16–18GB laptop with other apps open, macOS starts swapping and generation slows from ~16 to ~1–3 tokens a second. If that happens, close other apps or use a smaller model (`OLLAMA_MODEL=qwen3:8b`, ~5GB).
- **The LLM doesn't affect the ranking.** Order and scores come from the embedding and skill scoring, and the assessment explains them. A candidate the LLM calls "No" can still rank highly, so read both.
- **Enrichment makes outbound requests.** It fetches public GitHub profiles and portfolio pages linked in resumes. Only public addresses are allowed (private, loopback, and cloud-metadata IPs are blocked, both when the name is looked up and again when the connection opens), and LinkedIn and other social sites are skipped.
- **Screening support, not a decision-maker.** Scores and summaries are aids for a human reviewer; automated hiring decisions carry legal and fairness obligations in many jurisdictions.

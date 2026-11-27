# TubeQA

Multilingual question answering over YouTube videos. Ask a question in English, Spanish, Hindi, French, German or Portuguese and get an answer in that language, with clickable timestamps into the video. TubeQA declines when the video doesn't cover the question. Retrieval combines pgvector dense search with Postgres full-text search through reciprocal rank fusion. Quality is measured on a hand-labeled eval set with bootstrap confidence intervals, and every request is logged to Postgres for a Power BI "Model Health" report.

Runs fully on localhost with Docker.

## Architecture

```
Streamlit UI ──HTTP──▶ FastAPI ──▶ pipeline.ask()
(:8501)                (:8000)      detect language → (translate, v1) → dense top 20 + FTS top 20
                                    → RRF top 5 → refuse if similarity < threshold → LLM JSON answer → log
YouTube ──▶ ingest (transcript cache, 60 s / 15 s windows, embeddings) ──▶ Postgres 16 + pgvector ──▶ Power BI
```

| Folder | What's in it |
|---|---|
| `tubeqa/` | core package: config, ingest, retrieval, generation, pipeline, request logging |
| `api/` | FastAPI: `/health /projects /videos /ingest /ask /discover /feedback /summary /eval/latest` |
| `app/` | Streamlit UI (Ask, Discover, Project); talks to the API over HTTP only |
| `eval/` | eval set, metrics, LLM judge, bootstrap stats, `run` and `compare` |
| `scripts/` | seed the demo library, simulate traffic, export CSVs |
| `configs/` | `v1_translate` (translate question first), `v2_multilingual` (retrieve directly) |
| `db/init.sql`, `db/migrations/` | tables and the Power BI views; migrations are idempotent and run on API start |

## Projects and Discover

- **Projects** work like Claude projects. Each one has its own video library and its own instructions (who you are, what to focus on, how long answers should be), which are added to the answer prompt. A video is indexed once and can belong to several projects. Questions can be asked about the open video or across the whole project; project answers cite the video and timestamp, and clicking a source opens that video at that moment.
- **Discover** takes a learning goal ("how does backpropagation work, with a worked example"). The helper LLM turns it into two YouTube search queries, yt-dlp runs the search (no API key), and each result's caption tracks are checked so only videos TubeQA can index are shown, with the chosen caption language first (English by default). Tick the videos you want and they are indexed into the current project. When a question is declined as not covered, the Ask page offers to search for videos on it.

## Quick start

Prerequisites: Docker Desktop (8 GB RAM) and a free Groq API key from https://console.groq.com.

| Job | Model | Where it runs |
|---|---|---|
| Answers, summaries | `openai/gpt-oss-120b` | Groq |
| Question translation (v1), paraphrases, question drafts | `openai/gpt-oss-20b` | Groq |
| Eval judge (`JUDGE_MODEL`) | `qwen/qwen3.8-27b` | Groq (a different model family from the answer model) |
| Embeddings | `BAAI/bge-m3` | locally on CPU in the api container (weights ~2.3 GB, downloaded on the first `make seed`) |

Groq's free tier allows 8,000 tokens per minute and 1,000 requests per day for each model. A question uses about 1,500 tokens, so expect roughly 5 questions per minute. The `make eval`, `make draft` and `make simulate` targets wait out the per-minute limit automatically. OpenAI models still work: add `OPENAI_API_KEY` and set `llm_model` in a config.

```bash
cp .env.example .env        # add GROQ_API_KEY; change API_PORT/UI_PORT/DB_PORT if they clash
make up                     # db + api + ui
make seed                   # pre-ingest the demo library (run from your laptop: YouTube blocks many cloud IPs)
```

- App: http://localhost:8501
- API docs: http://localhost:8000/docs (or your `API_PORT`)
- Health: http://localhost:8000/health
- Postgres: `localhost:5432`, db/user/password `tubeqa`

## Commands

```
make up / down / logs
make seed                               # ingest scripts/seed_videos.py
make draft                              # LLM-draft eval questions -> eval/questions_draft.jsonl (review by hand!)
make eval CONFIG=v1_translate           # run eval set -> eval_runs / eval_items
make eval CONFIG=v2_multilingual
make compare A=v1_translate B=v2_multilingual   # paired bootstrap -> eval/results.md
make simulate                           # 21 days of backfilled traffic with a planted regression
make export                             # tables + views -> exports/*.csv for Power BI
make test / lint
make reset-db                           # wipe all data and re-run db/init.sql
```

All Python targets run inside the `api` container, so no local Python is needed. The repo is mounted into the containers, so outputs such as `eval/results.md` and `exports/` appear on your machine.

## Evaluation

`eval/questions.jsonl` holds the hand-reviewed questions (see `eval/questions.example.jsonl` for the format): about 60 same-language, 25 cross-language and 15 unanswerable. The metrics are Recall@5 and MRR against a gold time range, timestamp hit (a citation within ±30 s), refusal accuracy, and answer accuracy from an LLM judge (`JUDGE_MODEL`, default `groq/qwen/qwen3.8-27b`). Judge agreement with human labels is reported as % agreement and Cohen's κ. Confidence intervals come from 1,000 bootstrap resamples, with a paired bootstrap for v1 vs. v2. Every result is broken down by question language × video language.

Results: *pending, run `make compare` once the eval set is in place.*

## Tests

`make test` runs the unit tests (chunking, RRF, metrics) and an API happy-path test against Postgres. The tests use the offline `test_fake` config (deterministic fake embeddings and LLM), so they need no API key.

## Limitations and next steps

- Simulated traffic is synthetic; the eval set is small (~100 questions).
- YouTube blocks transcript requests from many cloud IPs. The subtitle-upload fallback covers this case.
- Out of scope for now: user accounts and auth, rate limiting, playlists, streaming responses, deployment.

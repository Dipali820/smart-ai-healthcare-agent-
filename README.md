# AI Healthcare Assistant – Multi-Agent System

A healthcare **information** assistant built from six cooperating agents (LangGraph), retrieval-augmented generation over trusted public-health PDFs (ChromaDB + Sentence-Transformers), deterministic emergency handling, and a validation agent that checks every answer against its sources before it is shown.

> ⚠️ Educational use only. It does not diagnose, prescribe or recommend doses, and is not a substitute for a qualified healthcare professional. In an emergency in India call **112**.

## Features

* **6 agents**: Supervisor · Triage & Safety · Medical Research · Knowledge Retrieval · Medical Analysis · Response Validation.
* **Emergency bypass**: rule-based detection (cardiac, breathing, stroke, bleeding, self-harm, …) returns 112 guidance immediately — no retrieval, no LLM.
* **Grounded answers**: every sentence must cite a retrieved source; uncited / unsupported / contradicting / unsafe (dose, prescription, diagnosis) sentences trigger one bounded revision or are removed.
* **RAG pipeline**: PDF → clean → chunk → embed → ChromaDB with duplicate detection, safe updates, deletion, empty/corrupted-PDF handling and prompt-injection stripping.
* **Pluggable LLM**: Gemini, any OpenAI-compatible free API (Groq, OpenRouter, Ollama…), or **extractive mode** (no LLM; verbatim cited excerpts).
* **Resource-aware**: one cached model per process, batched ingestion, query-embedding cache, concurrency limit, CPU/RAM/latency monitoring (`/api/metrics`).
* **UIs**: Next.js + Tailwind chat (live agent progress, citations, emergency UI) and an optional Streamlit dev UI.

## Quick start (local)

Requirements: Python **3.11**, Node **20+**.

```bash
# 1. Backend environment
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

# 2. Configuration
cp .env.example .env
#   set GOOGLE_API_KEY=...   (or LLM_PROVIDER=extractive to run without any API key)

# 3. Knowledge base (public-domain CDC/NIH PDFs, not bundled)
python scripts/download_sample_documents.py
python scripts/ingest_documents.py

# 4. API  → http://localhost:8000/docs
cd backend && uvicorn app.main:app --reload --port 8000

# 5. Frontend (new terminal) → http://localhost:3000
cd frontend && cp .env.example .env.local && npm install && npm run dev

# Optional dev UI
streamlit run development_ui/streamlit_app.py
```

The first start downloads the embedding model (~90 MB) from Hugging Face.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Status, LLM mode, chunk count, CPU/RAM snapshot |
| POST | `/api/chat` | `{ "message": "..." }` → answer, safety, sources, validation, agent trace |
| POST | `/api/chat/stream` | Same, streamed as NDJSON agent events + final result |
| GET | `/api/documents` | Documents in the knowledge base |
| POST | `/api/documents/ingest` | Multipart `files=@x.pdf` and/or `?from_directory=true` |
| DELETE | `/api/documents/{document_id}` | Delete a document and its chunks |
| GET | `/api/metrics` | Latency percentiles per agent + resources |

Ingest/delete require the `X-Admin-Token` header when `DOCUMENTS_ADMIN_TOKEN` is set. Swagger UI: `/docs`.

## Tests & evaluation

```bash
cd backend && pytest                       # no network, no API key, no model download
RUN_MODEL_TESTS=1 pytest -k real_sentence  # optional: real embedding model
python scripts/evaluate_rag.py --provider extractive
python scripts/benchmark_resources.py
python scripts/health_check.py --url http://localhost:8000
```

The unit/integration suite uses a mocked LLM and a hashing embedder, so it is deterministic and free. Passing tests do **not** establish clinical safety.

## Project layout

```
backend/app/      agents/ graph/ rag/ tools/ safety/ api/ config/ models/ utils/  main.py container.py
backend/tests/    safety, RAG, agents, workflow, API tests
frontend/         Next.js app (app/, components/, lib/)
development_ui/   Streamlit dev UI
scripts/          ingest, download samples, evaluate, benchmark, health check
deployment/       docker-compose.yml, render.yaml, deployment_guide.md (Vercel config: frontend/vercel.json)
docs/             PROJECT_DOCUMENTATION.pdf, architecture_diagrams/
data/             medical_documents/ (sources.json manifest), processed/ (reports)
```

## Deployment

Frontend → **Vercel** (root directory `frontend`, env `NEXT_PUBLIC_API_BASE_URL`). Backend → any **Docker host with a persistent disk** for ChromaDB (Render blueprint included). See [deployment/deployment_guide.md](deployment/deployment_guide.md).

## Known limitations

See section 18 of `docs/PROJECT_DOCUMENTATION.pdf`. In short: rule-based emergency detection is English-only and keyword-based; lexical grounding checks can miss paraphrased errors; sample documents are dated demonstration material; the Docker images were not built in the authoring environment.

## Sample data licence

The sample PDFs are U.S. Government works (CDC, NIH/NHLBI) in the public domain, downloaded from their official URLs by `scripts/download_sample_documents.py`. They are not bundled. Check the publishers for current editions.

# Deployment Guide

Target architecture:

| Part | Platform | Why |
|---|---|---|
| Frontend (Next.js) | **Vercel** | Static/SSR Next.js hosting, global CDN, preview deployments |
| Backend (FastAPI + LangGraph + embeddings) | **Docker host with a persistent disk** (Render, Railway, Fly.io, a VM) | Needs ~1–1.5 GB RAM, a long-lived process holding the embedding model, and a disk that survives restarts for ChromaDB |
| Vector DB | **ChromaDB persistent volume** mounted at `/data` | Embedded Chroma writes to local disk; that disk must be persistent |
| LLM | Gemini API (or any OpenAI-compatible free API, or no LLM) | Configured with environment variables only |

## Why the backend is not deployed on Vercel

* Vercel Python Functions have a 250 MB uncompressed bundle limit (500 MB in some Python configurations). PyTorch + sentence-transformers + ChromaDB exceed this.
* Vercel's **container runtime for Services** can run Docker images, but container instances are scale-to-zero compute without a documented persistent volume, so an embedded ChromaDB written to the container filesystem would be lost.
* It would become viable only if the vector store moved to an external service (e.g. a separately hosted Chroma server). That is listed as a future improvement; it is **not** implemented or verified here.

## 1. Backend on Render (example)

1. Push the repository to GitHub (the `.gitignore` already excludes `.env`, `.venv`, `node_modules`, `data/chroma`, PDFs).
2. In Render: **New → Blueprint**, select the repo, and point it to `deployment/render.yaml` (or copy it to the repo root).
3. Set secret environment variables in the dashboard:
   * `GOOGLE_API_KEY` – from Google AI Studio (free tier available, subject to Google's rate limits).
   * `CORS_ORIGINS` – your Vercel URL, e.g. `https://ai-healthcare-assistant.vercel.app`.
   * `DOCUMENTS_ADMIN_TOKEN` is generated automatically; copy it for ingestion.
4. Deploy. The image pre-downloads the embedding model, runs as a non-root user and exposes `GET /health` (used by Render's health check).
5. Load documents (the disk starts empty):
   ```bash
   curl -X POST "https://<backend>/api/documents/ingest" \
        -H "X-Admin-Token: <token>" \
        -F "files=@data/medical_documents/nhlbi_dash_eating_plan.pdf" \
        -F "files=@data/medical_documents/cdc_treating_influenza.pdf"
   ```
6. Verify: `python scripts/health_check.py --url https://<backend>`.

Railway / Fly.io work the same way: build `backend/Dockerfile`, attach a volume at `/data`, set the same env vars, expose port `8000` (the container honours `$PORT`).

## 2. Frontend on Vercel

Dashboard:
1. **Add New → Project**, import the repo.
2. **Root Directory:** `frontend` (Vercel picks up `frontend/vercel.json`, framework Next.js).
3. Environment variable: `NEXT_PUBLIC_API_BASE_URL = https://<your-backend-host>` (Production + Preview).
4. Deploy, then add the Vercel URL to the backend's `CORS_ORIGINS`.

CLI alternative:
```bash
cd frontend
npx vercel login            # interactive; sign in yourself
npx vercel link
npx vercel env add NEXT_PUBLIC_API_BASE_URL production
npx vercel deploy --prod
```

## 3. Single host with Docker Compose

```bash
cp .env.example .env        # add GOOGLE_API_KEY or set LLM_PROVIDER=extractive
python scripts/download_sample_documents.py
cd deployment && docker compose up --build -d
curl -X POST "http://localhost:8000/api/documents/ingest?from_directory=true"
open http://localhost:3000
```
ChromaDB is stored in the named volume `chroma_data`; it survives `docker compose down` (but not `down -v`).

## Security checklist

* No API keys in images, source or the ZIP – environment variables only.
* Set `DOCUMENTS_ADMIN_TOKEN` in any internet-facing deployment.
* Restrict `CORS_ORIGINS` to the real frontend origin.
* Logs contain request ids and query hashes, never query text.
* Put the backend behind HTTPS (Render/Railway/Fly provide it).

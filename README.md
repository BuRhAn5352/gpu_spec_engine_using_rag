# Self-Correcting GPU & AI Hardware Spec RAG

A production-minded Retrieval-Augmented Generation service for NVIDIA and AMD architecture papers. It pairs local FAISS semantic search with BM25 exact-match search, then uses Cloudflare Workers AI to balance multi-GPU comparisons, validate relevance, retry poor searches once, and generate cited answers.

## Architecture

```mermaid
flowchart LR
  PDFs[Vendor PDFs] --> Parse[pymupdf4llm\nMarkdown + page metadata]
  Parse --> F[FAISS dense index]
  Parse --> B[BM25 lexical index]
  Q[Hardware question] --> D[Query decomposition\nLlama 3.1 8B]
  D --> R[Entity-balanced Hybrid RRF]
  F --> R
  B --> R
  R --> G[Single-call batch grading\nLlama 3.1 8B]
  G -->|no relevant chunks, once| W[Corrective rewrite]
  W --> D
  G -->|grounded context| S[Cited synthesis\nQwen 27B]
  G -->|still no context| X[Accurate refusal]
```

## Tech stack

- **API:** FastAPI + Pydantic
- **Orchestration:** LangGraph
- **Retrieval:** FAISS, `rank-bm25`, Reciprocal Rank Fusion
- **Models:** Cloudflare Workers AI via OpenAI-compatible `langchain-openai`
- **Document ingestion:** `pymupdf4llm`
- **UI:** Tailwind CSS + vanilla JavaScript

## Quickstart

1. Install dependencies with the repository’s existing lockfile:

   ```powershell
   uv sync
   ```

2. Create your local credential file. It is ignored by Git:

   ```powershell
   Copy-Item .env.example .env
   ```

   Set `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` in `.env`. The token needs Cloudflare Workers AI access.

3. Build (or rebuild) the local indexes from `data/raw_pdfs/`:

   ```powershell
   uv run python src/ingest.py
   ```

4. Start the application:

   ```powershell
   uv run uvicorn src.api:app --reload --host 127.0.0.1 --port 8000
   ```

Open `http://127.0.0.1:8000`; `GET /health` reports index readiness, chunk count, and active model IDs.

## Engineering highlights

- **Entity-balanced multi-query retrieval:** Comparison questions are decomposed into up to three targeted queries. Each receives hybrid FAISS + BM25 RRF retrieval before a round-robin merge prevents one GPU from crowding out another.
- **Single-call batch relevance grading:** The fast model selects useful chunk indices in one request. Malformed model JSON safely falls back to the RRF results.
- **Grounded refusal guardrail:** The system only refuses after zero chunks survive relevance grading and one corrective rewrite retry has been exhausted.
- **Citation-aware comparison tables:** The final model is instructed to keep citations compact and to explicitly label unsupported individual metrics as `Not specified in datasheets`.
- **Inspectable evidence:** The browser UI has an agent trace and source-chunk slide-over inspector for every returned citation.

## Verification

Run the repeatable smoke checks:

```powershell
uv run python scripts/verify.py
```

It compiles all source files, loads the persisted FAISS/BM25 artifacts and exercises hybrid RRF offline with a deterministic embedding, then checks `GET /`, `GET /health`, and—when `.env` is configured—`POST /query`. Live rate limiting is reported as HTTP 429 rather than treated as a crash.

## Index artifacts and Git policy

`data/index/faiss.index`, `data/index/bm25.pkl`, and `data/index/chunks.pkl` are intentionally kept in the repository working tree as small, reproducible local artifacts (about 1.5 MB total). They can be regenerated at any time with `uv run python src/ingest.py`. Only create indexes from the included/trusted PDFs; BM25 and chunk metadata use Python pickle files and should never be accepted from an untrusted source.

## Models

| Stage | Cloudflare Workers AI model |
|---|---|
| Embeddings | `@cf/qwen/qwen3-embedding-0.6b` |
| Decomposition, grading, rewriting | `@cf/meta/llama-3.1-8b-instruct-fp8-fast` |
| Final cited synthesis | `@cf/qwen/qwen3.8-27b` |

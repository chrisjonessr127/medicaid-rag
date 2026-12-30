# Maryland LTC Medicaid RAG Assistant v2

A fully local, air-gapped Retrieval-Augmented Generation (RAG) and deterministic calculation workspace for exploring **public Maryland Long-Term Care (LTC) Medicaid rules (`COMAR 10.09.24` / `DHR/FIA 9709`)** and **Federal Medicare/Medigap SNF benefits**.

> **Disclaimer:** Educational software and public-domain regulatory summaries — **not** legal, financial, healthcare, insurance, or eligibility advice. The public repository contains **no employer, facility, or patient records** on `main` (local private documents live in gitignored `data/`). Always verify current thresholds with Maryland MDH and your local DSS.

## Architecture & Stack
- **Frontend (`chat_ui.py`):** 4-tab Streamlit UI with optional `hmac.compare_digest` passcode gate, quick prompts, SSN (`XXX-XX-XXXX`) input blocker, live retrieval scores, and local document uploader.
- **Hybrid Search Engine (`rag_core.py`):** Single-query PostgreSQL **Reciprocal Rank Fusion (RRF)** combining:
  - **Dense Vector Search:** `pgvector` HNSW cosine similarity (`nomic-embed-text`, 768-dim)
  - **Lexical Full-Text Search:** PostgreSQL `tsvector` + GIN index preserving exact codes (`COMAR 10.09.24.08-1`, `DHR/FIA 9709`, `Form 3871`, `QMB`, `SLMB`) and Medigap plan letters
  - **Authority Weighting:** Prioritizes `COMAR` > `MDH_Guidance`/`CMS_Federal` > `Facility_SOP` > `Web_Sync`
- **Multi-Format Ingestion (`ingest.py`):** Contextual chunking with document/section/authority/effective-date headers across `.txt`, `.md`, `.pdf` (`pypdf`), and `.docx` (`python-docx`, including tables), loaded via atomic zero-downtime blue/green table swap with generation IDs. Automatically ingests local gitignored `data/` if populated, otherwise falls back to public `reference_corpus/`.
- **Web Sync (`sync_official.py`):** Strips page chrome, saves SHA-256-tracked snapshots into `data/synced/`, and triggers unified `ingest.py` so synced rules are never wiped.
- **Deterministic Calculators (`calculators.py` + `constants_2026.json`):** Zero-LLM-math tools for 2026 spend-down/CSRA (`$2,500` single, `$32,532`–`$162,660` CSRA, `$1,500` whole-life face-value threshold, `$752,000` MD home equity limit), `$109` PNA patient liability, 60-month look-back penalty (`$12,501/mo` / `$411/day`), SNF Days 1–100+ copays (`$217/day`) with 60-day break-in-service check and Medigap Plans A–N, and downloadable checklist builder.
- **Database (`compose.yaml`):** Rootless Podman or Docker `pgvector/pgvector:pg16` bound strictly to `127.0.0.1:5432` with credentials in ignored `.env`.
- **LLM Inference:** Local Ollama (`temperature=0.0`, `num_ctx=8192`, `think=False` auto-enabled for `qwen3*` models).

## Quick Start (Air-Gapped Local Mode)
1. Copy `.env.example` to `.env` and set strong random values for `POSTGRES_PASSWORD` and `APP_ACCESS_PASSCODE`.
2. Create a Python virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```
3. Start the database and ingest either the bundled public `reference_corpus/` (default when `data/` is empty) or your own local documents placed in gitignored `data/` (or generate synthetic demo files via `python generate_demo_data.py`):
   ```bash
   podman-compose up -d   # or: docker compose up -d
   python ingest.py       # optional: --data-dir reference_corpus
   ```
4. Launch locally (stays in the foreground so WSL2 stays alive; no public tunnel opened):
   ```bash
   ./start_manual.sh
   ```
   Open `http://localhost:8501`. Press `Ctrl+C` or run `./stop_manual.sh` to stop.

### Optional Notes
- **AMD Radeon iGPU on Windows + Ollama `0.40+`:** Ollama may log a benign ROCm probe warning and drop integrated Vulkan GPUs unless User env vars `OLLAMA_IGPU_ENABLE=1` and `OLLAMA_VULKAN=1` are set before starting Ollama.
- **Passcode-Gated Remote / LAN Modes:**
  - `./start_manual.sh --lan` — binds to `0.0.0.0:8501` with `REQUIRE_AUTH=true`.
  - `./start_manual.sh --tunnel` — named Cloudflare Zero Trust tunnel using `CLOUDFLARE_TUNNEL_TOKEN` with `REQUIRE_AUTH=true`.
  - `./start_manual.sh --quick-tunnel` — temporary opt-in `trycloudflare.com` URL with `REQUIRE_AUTH=true` unconditionally enforced.

## CLI, Testing & Evaluation
```bash
# CLI query (supports --json, --top-k, --model, --source-type)
python query.py "What is the 2026 Maryland minimum and maximum CSRA?"

# Unit tests (calculators, PDF/DOCX parsing, SSN guard, auth, demo checks)
python -m unittest discover -s tests -v

# 25-question golden RAG evaluation suite (writes eval/latest_report.md)
python eval.py
```

## Security & Privacy
- Never commit `.env`, `/data/`, `*.log`, `*.pid`, or real patient/employer records.
- Raw SSNs (`XXX-XX-XXXX`) are blocked in both `query.py` and `chat_ui.py`.
- Older Git history may still retain files removed in earlier commits; editing files on `main` does not rewrite past history.

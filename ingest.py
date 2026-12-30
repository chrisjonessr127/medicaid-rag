"""Zero-downtime blue/green ingestion pipeline for Maryland LTC Medicaid RAG v2."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from rag_core import (
    BASE_DIR,
    DATA_DIR,
    SUPPORTED_EXTENSIONS,
    get_db_connection,
    get_ollama_client,
    load_and_chunk_corpus,
    load_settings,
)

REFERENCE_CORPUS_DIR = BASE_DIR / "reference_corpus"


def resolve_default_data_dir() -> Path:
    """Use local gitignored data/ if populated; otherwise fall back to public reference_corpus/."""
    if DATA_DIR.exists():
        has_docs = any(
            p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            for p in DATA_DIR.rglob("*")
            if not any(part.startswith(".") for part in p.relative_to(DATA_DIR).parts)
        )
        if has_docs:
            return DATA_DIR
    return REFERENCE_CORPUS_DIR


def run_ingestion(data_dir: str | Path | None = None, batch_size: int = 32) -> dict:
    cfg = load_settings()
    generation_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    target_dir = Path(data_dir) if data_dir is not None else resolve_default_data_dir()

    chunks = load_and_chunk_corpus(target_dir)
    if not chunks:
        raise ValueError(f"No supported documents (.txt, .md, .pdf, .docx) found in {target_dir}")

    print(f"Parsed {len(chunks)} contextual chunks from {len({c.filename for c in chunks})} files in {target_dir}.")
    print(f"Connecting to Ollama at {cfg.ollama_host} ({cfg.embed_model})...")
    client = get_ollama_client(cfg)

    embeddings: list[list[float]] = []
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        inputs = [f"search_document: {c.contextual_text}" for c in batch]
        resp = client.embed(model=cfg.embed_model, input=inputs)
        embeddings.extend(resp.embeddings)

    if len(embeddings) != len(chunks):
        raise RuntimeError(f"Embedding count mismatch: {len(embeddings)} != {len(chunks)}")

    print(f"Connecting to PostgreSQL at {cfg.pg_host}:{cfg.pg_port}/{cfg.pg_db}...")
    with get_db_connection(cfg, autocommit=False) as conn:
        conn.execute("DROP TABLE IF EXISTS comar_rules_staging CASCADE")
        conn.execute(
            """
            CREATE TABLE comar_rules_staging (
                id bigserial PRIMARY KEY,
                filename text NOT NULL,
                doc_title text NOT NULL,
                section_title text NOT NULL,
                source_type text NOT NULL,
                authority_rank smallint NOT NULL,
                effective_date text NOT NULL,
                chunk_index integer NOT NULL,
                content text NOT NULL,
                contextual_text text NOT NULL,
                tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', contextual_text)) STORED,
                embedding vector(768) NOT NULL,
                content_hash text NOT NULL,
                generation_id text NOT NULL
            )
            """
        )

        with conn.cursor() as cur:
            copy_sql = (
                "COPY comar_rules_staging ("
                "filename, doc_title, section_title, source_type, authority_rank, "
                "effective_date, chunk_index, content, contextual_text, "
                "embedding, content_hash, generation_id"
                ") FROM STDIN WITH (FORMAT BINARY)"
            )
            with cur.copy(copy_sql) as copy:
                copy.set_types(
                    [
                        "text",
                        "text",
                        "text",
                        "text",
                        "int2",
                        "text",
                        "int4",
                        "text",
                        "text",
                        "vector",
                        "text",
                        "text",
                    ]
                )
                for c, emb in zip(chunks, embeddings):
                    copy.write_row(
                        [
                            c.filename,
                            c.doc_title,
                            c.section_title,
                            c.source_type,
                            c.authority_rank,
                            c.effective_date,
                            c.chunk_index,
                            c.content,
                            c.contextual_text,
                            emb,
                            c.content_hash,
                            generation_id,
                        ]
                    )

        print("Building HNSW vector, GIN full-text, and metadata indexes on staging table...")
        conn.execute(
            f"CREATE INDEX idx_comar_hnsw_{generation_id} "
            "ON comar_rules_staging USING hnsw (embedding vector_cosine_ops)"
        )
        conn.execute(
            f"CREATE INDEX idx_comar_tsv_{generation_id} "
            "ON comar_rules_staging USING gin (tsv)"
        )
        conn.execute(
            f"CREATE INDEX idx_comar_meta_{generation_id} "
            "ON comar_rules_staging (source_type, filename)"
        )
        conn.commit()

        print("Executing zero-downtime blue/green table swap...")
        with conn.transaction():
            conn.execute("DROP TABLE IF EXISTS comar_rules_backup CASCADE")
            conn.execute("ALTER TABLE IF EXISTS comar_rules RENAME TO comar_rules_backup")
            conn.execute("ALTER TABLE comar_rules_staging RENAME TO comar_rules")

    summary = {
        "generation_id": generation_id,
        "data_dir": str(target_dir),
        "documents": len({c.filename for c in chunks}),
        "chunks": len(chunks),
        "embed_model": cfg.embed_model,
    }
    print(
        f"Ingestion successful! Generation {generation_id} is active "
        f"({summary['documents']} documents, {summary['chunks']} chunks)."
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents into PostgreSQL pgvector + FTS.")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Optional directory to ingest (defaults to data/ if populated, else reference_corpus/).",
    )
    args = parser.parse_args()
    run_ingestion(data_dir=args.data_dir)

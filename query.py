"""CLI interface for Maryland LTC Medicaid RAG v2."""
from __future__ import annotations

import argparse
import json
import sys

from rag_core import (
    contains_ssn_warning,
    generate_answer,
    get_db_connection,
    get_ollama_client,
    load_settings,
    retrieve_chunks,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Query the Maryland LTC Medicaid RAG v2 database.")
    parser.add_argument("question", help="Regulatory or operational question")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    parser.add_argument("--model", default=None, help="Override Ollama chat model")
    parser.add_argument("--source-type", action="append", help="Filter by source_type (repeatable)")
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    args = parser.parse_args()

    if contains_ssn_warning(args.question):
        print("Blocked: potential Social Security Number (XXX-XX-XXXX) detected in query.", file=sys.stderr)
        return 2

    cfg = load_settings()
    model = args.model or cfg.chat_model
    client = get_ollama_client(cfg)

    with get_db_connection(cfg, autocommit=True) as conn:
        chunks = retrieve_chunks(
            conn=conn,
            client=client,
            query=args.question,
            top_k=args.top_k,
            source_types=args.source_type,
            settings=cfg,
        )

    answer = generate_answer(client=client, chunks=chunks, query=args.question, model=model)

    if args.json:
        payload = {
            "question": args.question,
            "model": model,
            "answer": answer,
            "sources": [
                {
                    "filename": c.filename,
                    "section_title": c.section_title,
                    "source_type": c.source_type,
                    "effective_date": c.effective_date,
                    "cosine_sim": round(c.cosine_sim, 4),
                    "fts_score": round(c.fts_score, 4),
                    "rrf_score": round(c.rrf_score, 5),
                }
                for c in chunks
            ],
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(f"=== MODEL: {model} | RETRIEVED: {len(chunks)} CHUNKS ===")
    for i, c in enumerate(chunks, start=1):
        print(
            f"  [{i}] {c.filename} | {c.section_title} "
            f"({c.source_type}, cos={c.cosine_sim:.3f}, fts={c.fts_score:.3f}, rrf={c.rrf_score:.4f})"
        )
    print("\n=== EXPERT RESPONSE ===")
    print(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

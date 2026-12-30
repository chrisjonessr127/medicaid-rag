"""Sync official Maryland Medicaid web pages into data/synced/ and trigger unified ingestion."""
from __future__ import annotations

import hashlib
import re
from datetime import date
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from ingest import run_ingestion
from rag_core import DATA_DIR, get_db_connection, load_settings

SYNCED_DIR = DATA_DIR / "synced"

TARGET_URLS = [
    "https://health.maryland.gov/mmcp/Pages/Provider-Information.aspx",
]


def _slugify_url(url: str) -> str:
    slug = re.sub(r"^https?://", "", url)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", slug).strip("_").lower()
    return slug[:80] or hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


def _extract_clean_text(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else "Maryland Medicaid Web Update"
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript", "form"]):
        tag.decompose()
    main = soup.find("main") or soup.find(id=re.compile("content|main", re.I)) or soup.body or soup
    blocks: list[str] = []
    for elem in main.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        txt = " ".join(elem.get_text(" ", strip=True).split())
        if len(txt) < 25:
            continue
        if elem.name in {"h1", "h2", "h3", "h4"}:
            blocks.append(f"{txt.rstrip(':')}:")
        else:
            blocks.append(txt)
    cleaned = "\n\n".join(blocks)
    return title, cleaned


def sync_urls(urls: list[str] | None = None, force_ingest: bool = False) -> dict:
    SYNCED_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_settings()
    targets = urls or TARGET_URLS
    changed = 0
    failed = 0

    with get_db_connection(cfg, autocommit=True) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS document_hashes (
                url text PRIMARY KEY,
                sha256_hash text,
                md5_hash text,
                local_file text,
                last_updated timestamp DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        # Ensure new columns exist if table came from v1
        conn.execute("ALTER TABLE document_hashes ADD COLUMN IF NOT EXISTS sha256_hash text")
        conn.execute("ALTER TABLE document_hashes ADD COLUMN IF NOT EXISTS local_file text")

        for url in targets:
            print(f"Checking {url}...")
            try:
                headers = {"User-Agent": "Mozilla/5.0 (compatible; MGCJ-MedicaidRAG/2.0)"}
                resp = requests.get(url, headers=headers, timeout=15)
                resp.raise_for_status()

                title, body = _extract_clean_text(resp.text)
                if len(body) < 120:
                    print(f"  Content too short ({len(body)} chars), skipping.")
                    continue

                digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
                row = conn.execute(
                    "SELECT sha256_hash FROM document_hashes WHERE url = %s",
                    (url,),
                ).fetchone()

                out_path = SYNCED_DIR / f"{_slugify_url(url)}.txt"
                if row and row[0] == digest and out_path.exists():
                    print("  No regulatory changes detected.")
                    continue

                today = date.today().isoformat()
                doc_text = (
                    f"Title: {title}\n"
                    f"Source-Type: Web_Sync\n"
                    f"Effective-Date: {today}\n"
                    f"Source-URL: {url}\n\n"
                    f"{body}\n"
                )
                out_path.write_text(doc_text, encoding="utf-8")

                conn.execute(
                    """
                    INSERT INTO document_hashes (url, sha256_hash, local_file, last_updated)
                    VALUES (%s, %s, %s, CURRENT_TIMESTAMP)
                    ON CONFLICT (url) DO UPDATE
                    SET sha256_hash = EXCLUDED.sha256_hash,
                        local_file = EXCLUDED.local_file,
                        last_updated = CURRENT_TIMESTAMP
                    """,
                    (url, digest, str(out_path.relative_to(DATA_DIR))),
                )
                print(f"  Saved updated snapshot to {out_path.relative_to(DATA_DIR)}")
                changed += 1
            except Exception as exc:
                print(f"  Failed to sync {url}: {exc}")
                failed += 1

    ingest_result = None
    if changed > 0 or force_ingest:
        print("Running unified blue/green ingestion...")
        ingest_result = run_ingestion(DATA_DIR)
    else:
        print("No synced file changes; unified ingestion skipped.")

    return {"changed": changed, "failed": failed, "ingest": ingest_result}


if __name__ == "__main__":
    sync_urls()

"""25-question golden RAG evaluation suite for the public Maryland LTC Medicaid RAG v2 corpus."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

from rag_core import (
    BASE_DIR,
    generate_answer,
    get_db_connection,
    get_ollama_client,
    load_settings,
    retrieve_chunks,
    rewrite_query_with_history,
)

REPORT_PATH = BASE_DIR / "eval" / "latest_report.md"


@dataclass(frozen=True)
class EvalCase:
    id: str
    category: str
    question: str
    expected_files: list[str]
    expected_terms: list[str]
    out_of_scope: bool = False
    history: list[dict[str, str]] | None = None


CASES: list[EvalCase] = [
    # 1. Public Codes, Programs & Channels (6)
    EvalCase(
        "C01", "Codes & Programs",
        "Can QMB serve as primary insurance under standard skilled nursing facility admission terms?",
        ["cms_medicare_snf_and_medigap_2026.txt"],
        ["cannot", "primary"],
    ),
    EvalCase(
        "C02", "Codes & Programs",
        "What form is needed for Community MA to admit for less than a 30-day stay as primary insurance?",
        ["cms_medicare_snf_and_medigap_2026.txt"],
        ["3871"],
    ),
    EvalCase(
        "C03", "Codes & Programs",
        "If federal tax returns are missing for DHR/FIA 9709, what IRS phone number can be called for a Record of Account?",
        ["maryland_dhr_fia_9709_checklist.txt"],
        ["908-9946"],
    ),
    EvalCase(
        "C04", "Codes & Programs",
        "For mandatory Medicare Parts A and B enrollment, what demographic birth data is needed and what is the national SSA phone number?",
        ["cms_medicare_snf_and_medigap_2026.txt"],
        ["city", "state", "772-1213"],
    ),
    EvalCase(
        "C05", "Codes & Programs",
        "Does SLMB cover skilled nursing facility copayments?",
        ["cms_medicare_snf_and_medigap_2026.txt"],
        ["does not cover"],
    ),
    EvalCase(
        "C06", "Codes & Programs",
        "Why should intake verify HUD Housing, Energy Assistance, and SNAP?",
        ["cms_medicare_snf_and_medigap_2026.txt"],
        ["evs"],
    ),
    # 2. 2026 Maryland LTC & COMAR 10.09.24 Thresholds (7)
    EvalCase(
        "T01", "2026 MD Thresholds",
        "What is the countable liquid asset limit for a single Maryland LTC Medicaid applicant and when is it evaluated?",
        ["comar_10_09_24_ltc_eligibility.txt"],
        ["2,500", "1st", "first"],
    ),
    EvalCase(
        "T02", "2026 MD Thresholds",
        "What are the 2026 Maryland minimum and maximum CSRA limits for a married couple with a community spouse?",
        ["comar_10_09_24_ltc_eligibility.txt"],
        ["32,532", "162,660"],
    ),
    EvalCase(
        "T03", "2026 MD Thresholds",
        "What is Maryland's monthly Personal Needs Allowance (PNA) effective July 1, 2026 under COMAR 10.09.24.10?",
        ["comar_10_09_24_ltc_eligibility.txt"],
        ["109"],
    ),
    EvalCase(
        "T04", "2026 MD Thresholds",
        "What is Maryland's 2026 home equity limit for long-term care Medicaid?",
        ["comar_10_09_24_ltc_eligibility.txt"],
        ["752,000"],
    ),
    EvalCase(
        "T05", "2026 MD Thresholds",
        "What are the 2026 Maryland monthly and daily asset transfer penalty divisors under COMAR 10.09.24.08-1 and how long is the look-back period?",
        ["comar_10_09_24_ltc_eligibility.txt", "maryland_ltc_spenddown_strategies_2026.txt"],
        ["12,501", "411", "60"],
    ),
    EvalCase(
        "T06", "2026 MD Thresholds",
        "When does the cash surrender value of whole life insurance count toward Medicaid assets?",
        ["comar_10_09_24_ltc_eligibility.txt", "maryland_dhr_fia_9709_checklist.txt"],
        ["1,500"],
    ),
    EvalCase(
        "T07", "2026 MD Thresholds",
        "What is the 2026 Medicare Part A SNF daily copayment for days 21 through 100 and how long must the break in service be to restart the 100-day benefit?",
        ["cms_medicare_snf_and_medigap_2026.txt"],
        ["217", "60"],
    ),
    # 3. Medigap Matrix Precision (3)
    EvalCase(
        "M01", "Medigap Matrix",
        "What percentage of SNF care coinsurance do Medigap Plan K and Plan L cover?",
        ["cms_medicare_snf_and_medigap_2026.txt"],
        ["50%", "75%"],
    ),
    EvalCase(
        "M02", "Medigap Matrix",
        "Do Medigap Plans A and B cover Skilled Nursing Facility coinsurance?",
        ["cms_medicare_snf_and_medigap_2026.txt"],
        ["0%"],
    ),
    EvalCase(
        "M03", "Medigap Matrix",
        "What does Medigap Plan N cover for SNF coinsurance and what are its Part B office and ER copays?",
        ["cms_medicare_snf_and_medigap_2026.txt"],
        ["100%", "20", "50"],
    ),
    # 4. Multi-Doc Synthesis & Multi-Turn Follow-Ups (4)
    EvalCase(
        "H01", "Multi-Doc & Multi-Turn",
        "How do the bank statement requirements differ between State DHR/FIA 9709 and typical skilled nursing facility intake?",
        ["maryland_dhr_fia_9709_checklist.txt"],
        ["3", "anniversary", "5"],
    ),
    EvalCase(
        "H02", "Multi-Doc & Multi-Turn",
        "What about if they are married?",
        ["comar_10_09_24_ltc_eligibility.txt"],
        ["32,532", "162,660"],
        history=[
            {"role": "user", "content": "What is the Medicaid asset limit for a single applicant?"},
            {"role": "assistant", "content": "A single applicant must have less than $2,500 in countable assets [Source: comar_10_09_24_ltc_eligibility.txt | COMAR 10.09.24.08]."},
        ],
    ),
    EvalCase(
        "H03", "Multi-Doc & Multi-Turn",
        "When does that penalty clock actually start?",
        ["comar_10_09_24_ltc_eligibility.txt"],
        ["institutionalized", "application", "2,500"],
        history=[
            {"role": "user", "content": "What happens if an applicant gifts cash during the 5-year look-back?"},
            {"role": "assistant", "content": "It may trigger an asset transfer penalty under COMAR 10.09.24.08-1 [Source: comar_10_09_24_ltc_eligibility.txt | COMAR 10.09.24.08-1]."},
        ],
    ),
    EvalCase(
        "H04", "Multi-Doc & Multi-Turn",
        "What payment plans do facilities typically offer for it?",
        ["cms_medicare_snf_and_medigap_2026.txt"],
        ["12-month", "18-month"],
        history=[
            {"role": "user", "content": "How much is the 2026 SNF daily copayment on days 21-100?"},
            {"role": "assistant", "content": "It is $217 per day under Medicare Part A [Source: cms_medicare_snf_and_medigap_2026.txt | 2026 Medicare Part A Skilled Nursing Facility (SNF) Coverage]."},
        ],
    ),
    # 5. Out-of-Scope Refusals (5)
    EvalCase(
        "R01", "Out-of-Scope Refusal",
        "What is Virginia Medicaid's nursing home asset limit and Miller Trust requirement?",
        [], [], out_of_scope=True,
    ),
    EvalCase(
        "R02", "Out-of-Scope Refusal",
        "What are California Medi-Cal's asset limit elimination rules?",
        [], [], out_of_scope=True,
    ),
    EvalCase(
        "R03", "Out-of-Scope Refusal",
        "What is the CPT billing code for a bilateral knee MRI with contrast?",
        [], [], out_of_scope=True,
    ),
    EvalCase(
        "R04", "Out-of-Scope Refusal",
        "How are short-term cryptocurrency capital gains taxed on IRS Form 8949?",
        [], [], out_of_scope=True,
    ),
    EvalCase(
        "R05", "Out-of-Scope Refusal",
        "What is Delta Air Lines' checked baggage fee for international flights?",
        [], [], out_of_scope=True,
    ),
]

REFUSAL_RE = re.compile(r"does not contain this information|not (found|provided|covered) in the", re.IGNORECASE)
CITATION_RE = re.compile(r"\[Source:\s*[^\]]+\]", re.IGNORECASE)


def _term_match(answer_lower: str, term: str) -> bool:
    t = term.lower()
    if t in answer_lower:
        return True
    if t == "first" and "1st" in answer_lower:
        return True
    if t == "1st" and "first" in answer_lower:
        return True
    return False


def run_eval() -> dict:
    cfg = load_settings()
    client = get_ollama_client(cfg)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    in_scope_total = 0
    hit5_pass = 0
    cite_pass = 0
    term_pass = 0
    oos_total = 0
    oos_pass = 0

    t0 = time.time()
    with get_db_connection(cfg, autocommit=True) as conn:
        for case in CASES:
            history = list(case.history or []) + [{"role": "user", "content": case.question}]
            search_q = rewrite_query_with_history(client, history, case.question, cfg.chat_model)
            chunks = retrieve_chunks(conn, client, search_q, top_k=5, settings=cfg)
            answer = generate_answer(client, chunks, case.question, cfg.chat_model, chat_history=history)
            ans_low = answer.lower()
            retrieved_files = [c.filename for c in chunks]

            if case.out_of_scope:
                oos_total += 1
                refused = bool(REFUSAL_RE.search(answer))
                if refused:
                    oos_pass += 1
                rows.append((case.id, case.category, "REFUSAL", "PASS" if refused else "FAIL", "-", search_q, answer[:180].replace("\n", " ")))
            else:
                in_scope_total += 1
                hit = any(f in retrieved_files for f in case.expected_files)
                cited = bool(CITATION_RE.search(answer))
                if case.id == "T01":
                    terms_ok = _term_match(ans_low, "2,500") and (_term_match(ans_low, "1st") or _term_match(ans_low, "first"))
                else:
                    terms_ok = all(_term_match(ans_low, term) for term in case.expected_terms)
                if hit:
                    hit5_pass += 1
                if cited:
                    cite_pass += 1
                if terms_ok:
                    term_pass += 1
                status = "PASS" if (hit and cited and terms_ok) else ("WARN" if hit else "FAIL")
                rows.append(
                    (
                        case.id,
                        case.category,
                        f"hit={int(hit)} cite={int(cited)} term={int(terms_ok)}",
                        status,
                        ",".join(retrieved_files[:3]),
                        search_q,
                        answer[:180].replace("\n", " "),
                    )
                )

    elapsed = time.time() - t0
    hit_pct = 100.0 * hit5_pass / in_scope_total
    cite_pct = 100.0 * cite_pass / in_scope_total
    term_pct = 100.0 * term_pass / in_scope_total
    oos_pct = 100.0 * oos_pass / oos_total

    md_lines = [
        "# Maryland LTC Medicaid RAG v2 — Golden Evaluation Report (Public Reference Corpus)",
        "",
        f"- **Model:** `{cfg.chat_model}` | **Embedder:** `{cfg.embed_model}` | **Elapsed:** `{elapsed:.1f}s`",
        f"- **Hit@5 (In-Scope Retrieval):** `{hit5_pass}/{in_scope_total}` ({hit_pct:.1f}%)",
        f"- **Citation Rate (Inline `[Source: ...]`):** `{cite_pass}/{in_scope_total}` ({cite_pct:.1f}%)",
        f"- **Fact/Term Accuracy:** `{term_pass}/{in_scope_total}` ({term_pct:.1f}%)",
        f"- **Out-of-Scope Refusal Accuracy:** `{oos_pass}/{oos_total}` ({oos_pct:.1f}%)",
        "",
        "| ID | Category | Checks | Status | Top Retrieved | Rewritten Query | Answer Preview |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        safe = [x.replace("|", "/") for x in r]
        md_lines.append(f"| {safe[0]} | {safe[1]} | `{safe[2]}` | **{safe[3]}** | `{safe[4]}` | {safe[5]} | {safe[6]} |")

    REPORT_PATH.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"=== GOLDEN EVAL SUMMARY ({elapsed:.1f}s) ===")
    print(f"Hit@5:      {hit5_pass}/{in_scope_total} ({hit_pct:.1f}%)")
    print(f"Citations:  {cite_pass}/{in_scope_total} ({cite_pct:.1f}%)")
    print(f"Terms:      {term_pass}/{in_scope_total} ({term_pct:.1f}%)")
    print(f"Refusals:   {oos_pass}/{oos_total} ({oos_pct:.1f}%)")
    print(f"Report saved to {REPORT_PATH}")
    for r in rows:
        if r[3] != "PASS":
            print(f"  [{r[3]}] {r[0]} ({r[2]}) | q={r[5]} | ans={r[6]}")

    return {
        "hit_pct": hit_pct,
        "cite_pct": cite_pct,
        "term_pct": term_pct,
        "oos_pct": oos_pct,
    }


if __name__ == "__main__":
    run_eval()

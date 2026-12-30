"""Unified 4-tab Streamlit UI for Maryland LTC Medicaid & Billing Assistant v2."""
from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from calculators import (
    calculate_lookback_penalty,
    calculate_patient_liability,
    calculate_snf_copay,
    calculate_spend_down,
    checklist_to_markdown,
    generate_application_checklist,
    load_constants,
)
from ingest import run_ingestion
from rag_core import (
    DATA_DIR,
    SUPPORTED_EXTENSIONS,
    contains_ssn_warning,
    get_corpus_stats,
    get_db_connection,
    get_ollama_client,
    list_chat_models,
    load_settings,
    retrieve_chunks,
    rewrite_query_with_history,
    stream_answer,
    verify_passcode,
)

st.set_page_config(
    page_title="Maryland LTC Medicaid & SNF Assistant",
    page_icon="⚖️",
    layout="wide",
)

SETTINGS = load_settings()
CONSTANTS = load_constants()
REQUIRE_AUTH = os.getenv("REQUIRE_AUTH", "false").lower() == "true" or SETTINGS.require_auth_local


@st.cache_resource
def cached_ollama_client():
    return get_ollama_client(SETTINGS)


@st.cache_resource
def cached_chat_models():
    return list_chat_models(cached_ollama_client(), fallback=SETTINGS.chat_model)


@st.cache_data(ttl=15)
def cached_corpus_stats():
    try:
        with get_db_connection(SETTINGS, autocommit=True) as conn:
            return get_corpus_stats(conn)
    except Exception as exc:
        return {"exists": False, "chunks": 0, "documents": 0, "generation_id": f"error: {exc}"}


def _sanitize_filename(name: str) -> str:
    stem = Path(name).stem
    ext = Path(name).suffix.lower()
    safe_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem).strip("._-") or "uploaded_doc"
    return f"{safe_stem}{ext}"


def render_auth_gate() -> bool:
    if not REQUIRE_AUTH:
        return True
    if st.session_state.get("authenticated"):
        return True

    st.title("🔒 Protected Access — Maryland LTC Medicaid Assistant")
    st.info(
        "Authentication is enforced for LAN / remote tunnel access. "
        "Enter the `APP_ACCESS_PASSCODE` configured in `.env`."
    )
    with st.form("login_form"):
        entered = st.text_input("Access Passcode", type="password")
        submitted = st.form_submit_button("Unlock Assistant")
    if submitted:
        if verify_passcode(entered, SETTINGS.app_access_passcode):
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Invalid passcode.")
    return False


if not render_auth_gate():
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
stats = cached_corpus_stats()
chat_models = cached_chat_models()

with st.sidebar:
    st.header("⚙️ Assistant Settings")
    if stats.get("exists"):
        st.success(
            f"**DB Active** · Gen `{stats['generation_id']}`\n\n"
            f"{stats['documents']} docs · {stats['chunks']} contextual chunks"
        )
    else:
        st.warning("Database table `comar_rules` not ingested yet. Run `ingest.py` or upload a document below.")

    selected_model = st.selectbox("Local Ollama Model", options=chat_models, index=0)
    source_filter = st.multiselect(
        "Filter Source Authority",
        options=["COMAR", "MDH_Guidance", "CMS_Federal", "Facility_SOP", "Web_Sync"],
        default=[],
        help="Leave empty to search all regulatory & facility sources.",
    )
    top_k = st.slider("Retrieved Chunks (Top-K)", min_value=3, max_value=8, value=5)

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    with st.expander("📤 Ingest Local Document"):
        st.caption("Adds `.pdf`, `.docx`, `.txt`, or `.md` to `data/` and runs a zero-downtime blue/green rebuild.")
        uploaded = st.file_uploader(
            "Choose file",
            type=[ext.lstrip(".") for ext in sorted(SUPPORTED_EXTENSIONS)],
            key="doc_uploader",
        )
        if uploaded is not None and st.button("Save & Rebuild Index", use_container_width=True):
            safe_name = _sanitize_filename(uploaded.name)
            dest = DATA_DIR / safe_name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(uploaded.getvalue())
            with st.spinner(f"Ingesting `{safe_name}` and rebuilding HNSW + GIN indexes..."):
                try:
                    summary = run_ingestion(DATA_DIR)
                    cached_corpus_stats.clear()
                    st.success(
                        f"Active generation `{summary['generation_id']}` "
                        f"({summary['documents']} docs, {summary['chunks']} chunks)."
                    )
                except Exception as exc:
                    st.error(f"Ingestion failed: {exc}")

    st.divider()
    st.caption(
        "🛡️ **Privacy Notice:** Do **not** paste resident names or SSNs (`XXX-XX-XXXX`). "
        "All retrieval and inference run locally via Ollama + pgvector."
    )
    if REQUIRE_AUTH:
        st.caption("🔐 Passcode gate: **Enabled**")

# ---------------------------------------------------------------------------
# Main Header & 4 Tabs
# ---------------------------------------------------------------------------
st.title("Maryland LTC Medicaid & Billing Assistant v2")
st.caption(
    f"Hybrid pgvector HNSW + PostgreSQL Full-Text RRF Search · 2026 MD Constants (Effective {CONSTANTS['effective_date']})"
)

tab_chat, tab_calc, tab_snf, tab_checklist = st.tabs(
    [
        "💬 Regulatory Assistant",
        "💰 LTC Spend-Down & Penalty Tools",
        "🏥 SNF Copay & Medigap Matrix",
        "📋 Application Checklist Builder",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1: Hybrid RAG Chat Assistant
# ---------------------------------------------------------------------------
with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    st.markdown("**Quick Questions:**")
    q_cols = st.columns(4)
    quick_prompts = [
        "What is the 2026 CSRA and single asset limit?",
        "When does the 60-month transfer penalty clock start?",
        "What percentage of SNF coinsurance do Medigap Plans K and L cover?",
        "Does SLMB cover skilled nursing facility copayments?",
    ]
    clicked_prompt = None
    for col, qp in zip(q_cols, quick_prompts):
        if col.button(qp, use_container_width=True):
            clicked_prompt = qp

    for msg in st.session_state.messages:
        avatar = "🧑‍💼" if msg["role"] == "user" else "🩺"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask a Maryland Medicaid, COMAR 10.09.24, Medigap, or SNF billing question...")
    prompt = clicked_prompt or user_input

    if prompt:
        if contains_ssn_warning(prompt):
            st.error(
                "Blocked: Your message appears to contain a Social Security Number (`XXX-XX-XXXX`). "
                "Remove any resident identifiers before asking."
            )
        else:
            with st.chat_message("user", avatar="🧑‍💼"):
                st.markdown(prompt)
            st.session_state.messages.append({"role": "user", "content": prompt})

            with st.chat_message("assistant", avatar="🩺"):
                try:
                    client = cached_ollama_client()
                    with st.spinner("Searching COMAR, MDH, CMS & Facility SOPs..."):
                        search_query = rewrite_query_with_history(
                            client=client,
                            messages=st.session_state.messages,
                            latest_query=prompt,
                            model=selected_model,
                        )
                        with get_db_connection(SETTINGS, autocommit=True) as conn:
                            chunks = retrieve_chunks(
                                conn=conn,
                                client=client,
                                query=search_query,
                                top_k=top_k,
                                source_types=source_filter or None,
                                settings=SETTINGS,
                            )

                    if search_query.strip().lower() != prompt.strip().lower():
                        st.caption(f"🔎 Rewritten search query: `{search_query}`")

                    if chunks:
                        with st.expander(f"View Retrieved Sources ({len(chunks)} matches)"):
                            for i, c in enumerate(chunks, start=1):
                                st.markdown(
                                    f"**[{i}] `{c.filename}` — {c.section_title}**  \n"
                                    f"`{c.source_type}` · Effective `{c.effective_date}` · "
                                    f"Cosine `{c.cosine_sim:.3f}` · FTS `{c.fts_score:.3f}` · RRF `{c.rrf_score:.4f}`\n> {c.content}"
                                )
                    else:
                        st.info("No chunks met the relevance threshold.")

                    full_response = st.write_stream(
                        stream_answer(
                            client=client,
                            chunks=chunks,
                            chat_history=st.session_state.messages,
                            model=selected_model,
                        )
                    )
                    st.session_state.messages.append({"role": "assistant", "content": full_response})
                except Exception as exc:
                    st.error(f"Database or Ollama Error: {exc}")

# ---------------------------------------------------------------------------
# Tab 2: Deterministic LTC Spend-Down, Patient Liability & Penalty Tools
# ---------------------------------------------------------------------------
with tab_calc:
    st.subheader("Countable Resource & Spend-Down Estimator (2026 Maryland)")
    st.caption("Deterministic Python math backed by `constants_2026.json` — zero LLM arithmetic.")

    c1, c2 = st.columns(2)
    with c1:
        sd_marital = st.radio(
            "Applicant Marital Status",
            options=["single", "married_community_spouse"],
            format_func=lambda x: "Single Applicant ($2,500 limit)" if x == "single" else "Married w/ Community Spouse ($2,500 + CSRA)",
            horizontal=True,
        )
        checking = st.number_input("Checking / Savings / Money Market ($)", min_value=0.0, value=8000.0, step=500.0)
        investments = st.number_input("Investments / CDs / Stocks / Countable IRAs ($)", min_value=0.0, value=0.0, step=500.0)
        sec_prop = st.number_input("Secondary Real Estate Equity ($)", min_value=0.0, value=0.0, step=1000.0)
    with c2:
        wl_face = st.number_input("Whole Life Combined Face Value ($)", min_value=0.0, value=0.0, step=500.0)
        wl_cash = st.number_input("Whole Life Combined Cash Surrender Value ($)", min_value=0.0, value=0.0, step=250.0)
        rev_burial = st.number_input("Revocable Burial Fund ($)", min_value=0.0, value=0.0, step=250.0)
        home_eq = st.number_input("Primary Residence Home Equity ($)", min_value=0.0, value=0.0, step=10000.0)
        exempt_home = st.checkbox("Community spouse, minor child, or blind/disabled child lives in home", value=(sd_marital == "married_community_spouse"))

    sd = calculate_spend_down(
        marital_status=sd_marital,
        checking_savings=checking,
        investments_retirement=investments,
        secondary_property=sec_prop,
        whole_life_total_face_value=wl_face,
        whole_life_total_cash_value=wl_cash,
        revocable_burial_funds=rev_burial,
        home_equity=home_eq,
        spouse_or_exempt_dependent_in_home=exempt_home,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Countable Assets", f"${sd['total_countable_assets']:,.2f}")
    m2.metric("Protected CSRA (Spouse)", f"${sd['community_spouse_csra']:,.2f}")
    m3.metric("Total Protected Cap", f"${sd['total_protected_assets']:,.2f}")
    m4.metric("Excess to Spend Down", f"${sd['excess_to_spend_down']:,.2f}")

    st.info(f"**Whole Life Rule:** {sd['whole_life_note']}  \n**Home Equity:** {sd['home_equity_note']}")
    if sd["eligible_on_resources"]:
        st.success("✅ Within 2026 Maryland LTC Medicaid resource limits.")
    else:
        st.warning(f"⚠️ Over threshold. {sd['reminder']}")

    st.divider()
    col_pl, col_pen = st.columns(2)

    with col_pl:
        st.subheader("Monthly Patient Liability Estimator")
        gross_inc = st.number_input("Resident Gross Monthly Income ($)", min_value=0.0, value=2100.0, step=50.0)
        ins_prem = st.number_input("Monthly Medicare / Medigap / Health Premiums ($)", min_value=0.0, value=185.0, step=10.0)
        uncov_med = st.number_input("Uncovered Necessary Medical Expenses ($)", min_value=0.0, value=0.0, step=25.0)
        has_cs = st.checkbox("Redirect income to Community Spouse (MMMNA)", value=False)
        cs_inc = st.number_input("Community Spouse Monthly Income ($)", min_value=0.0, value=1800.0, step=50.0, disabled=not has_cs)
        mmmna_in = st.number_input(
            "Approved MMMNA (2026 range $2,705.00 – $4,066.50)",
            min_value=float(CONSTANTS["mmmna_min"]),
            max_value=float(CONSTANTS["mmmna_max"]),
            value=float(CONSTANTS["mmmna_min"]),
            step=50.0,
            disabled=not has_cs,
        )
        pl = calculate_patient_liability(
            gross_monthly_income=gross_inc,
            health_insurance_premiums=ins_prem,
            has_community_spouse=has_cs,
            community_spouse_monthly_income=cs_inc,
            approved_mmmna=mmmna_in if has_cs else None,
            uncovered_medical_expenses=uncov_med,
        )
        st.metric("Estimated Monthly Patient Liability (Paid to Facility)", f"${pl['monthly_patient_liability']:,.2f}")
        st.caption(
            f"PNA retained: **${pl['pna_deduction']:,.2f}** · Premiums: **${pl['health_insurance_premiums']:,.2f}** · "
            f"Spousal allowance: **${pl['spousal_income_allowance']:,.2f}**"
        )

    with col_pen:
        st.subheader("60-Month Look-Back Transfer Penalty")
        transfer_amt = st.number_input("Total Uncompensated Transfer Value ($)", min_value=0.0, value=25000.0, step=1000.0)
        pen = calculate_lookback_penalty(transfer_amt)
        st.metric(
            "Estimated Ineligibility Penalty",
            f"{pen['penalty_months']} mo, {pen['penalty_remaining_days']} day(s)",
            delta=f"Divisor: ${pen['monthly_divisor']:,.0f}/mo | ${pen['daily_divisor']:,.0f}/day",
        )
        st.warning(pen["clock_warning"])

# ---------------------------------------------------------------------------
# Tab 3: SNF Copay & Medigap Matrix
# ---------------------------------------------------------------------------
with tab_snf:
    st.subheader("2026 SNF Copay & 60-Day Break-in-Service Calculator")
    s1, s2, s3 = st.columns(3)
    with s1:
        stay_days = st.number_input("Projected Current SNF Stay (Days)", min_value=0, max_value=365, value=45, step=5)
        payer = st.selectbox(
            "Primary / Secondary Payer Scenario",
            options=["Original Medicare Part A", "Medicare Advantage", "QMB", "Community MA", "SLMB"],
        )
    with s2:
        medigap = st.selectbox("Medigap Plan (if Original Medicare)", options=list(CONSTANTS["medigap_snf_coverage_pct"].keys()))
        had_prior = st.checkbox("Resident had a prior Medicare SNF stay", value=False)
    with s3:
        gap_days = st.number_input("Days since prior SNF discharge", min_value=0, max_value=365, value=30, disabled=not had_prior)
        prior_used = st.number_input("Prior benefit-period days already used", min_value=0, max_value=100, value=20, disabled=not had_prior)

    snf = calculate_snf_copay(
        stay_days=stay_days,
        prior_snf_gap_days=gap_days if had_prior else None,
        prior_days_used=prior_used if had_prior else 0,
        payer_type=payer,
        medigap_plan=medigap,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Days 1–20 ($0)", snf["days_1_20_zero_copay"])
    k2.metric(f"Days 21–100 (${CONSTANTS['snf_daily_copay_2026']:.0f}/day)", snf["days_21_100_copay"])
    k3.metric("Gross Copay Total", f"${snf['gross_copay_total']:,.2f}")
    k4.metric("Est. Resident Out-of-Pocket", f"${snf['estimated_resident_oop']:,.2f}")

    if snf["estimated_resident_oop"] > 0:
        st.caption(
            f"Facility Payment Plans — **12-month:** `${snf['payment_plans']['12_month']:,.2f}/mo` · "
            f"**18-month:** `${snf['payment_plans']['18_month']:,.2f}/mo`"
        )
    for w in snf["warnings"]:
        st.warning(w)

    st.divider()
    st.subheader("Standard Medigap SNF Coinsurance Matrix")
    matrix_rows = [
        {"Plan": plan, "SNF Coinsurance (Days 21–100)": f"{int(pct * 100)}%", "Est. Daily O/O/P (2026)": f"${CONSTANTS['snf_daily_copay_2026'] * (1.0 - pct):,.2f}"}
        for plan, pct in CONSTANTS["medigap_snf_coverage_pct"].items()
    ]
    st.dataframe(pd.DataFrame(matrix_rows), hide_index=True, use_container_width=True)

# ---------------------------------------------------------------------------
# Tab 4: Dynamic Application Checklist Builder
# ---------------------------------------------------------------------------
with tab_checklist:
    st.subheader("Dynamic Maryland LTC Medicaid Checklist Builder")
    st.caption("Harmonizes standard facility intake items, State `DHR/FIA 9709` look-back docs, and Medicare Part A/B pursuit requirements.")

    b1, b2, b3 = st.columns(3)
    with b1:
        ck_mode = st.selectbox(
            "Checklist Scope",
            options=["combined", "facility_intake_only", "state_dhr9709_only"],
            format_func=lambda m: {
                "combined": "Combined (Facility Intake + State DHR/FIA 9709)",
                "facility_intake_only": "Facility Intake Only",
                "state_dhr9709_only": "State Look-Back Only (DHR/FIA 9709)",
            }[m],
        )
        ck_marital = st.radio("Marital Status", ["single", "married_community_spouse"], key="ck_marital", horizontal=True)
    with b2:
        ck_medicare = st.checkbox("Has Medicare Part A/B", value=True)
        ck_real_estate = st.checkbox("Owns Real Estate", value=False)
        ck_investments = st.checkbox("Has Stocks / Bonds / CDs / IRAs", value=False)
    with b3:
        ck_life = st.checkbox("Has Life Insurance Policies", value=False)
        ck_burial = st.checkbox("Has Burial / Funeral Assets", value=False)
        ck_transfers = st.checkbox("Asset Transfers in Last 5 Years", value=False)
        ck_poa = st.checkbox("Needs POA / Guardianship Docs", value=True)

    sections = generate_application_checklist(
        marital_status=ck_marital,
        has_medicare=ck_medicare,
        owns_real_estate=ck_real_estate,
        has_investments=ck_investments,
        has_life_insurance=ck_life,
        has_burial_assets=ck_burial,
        transfers_last_5_years=ck_transfers,
        needs_poa_or_guardianship=ck_poa,
        mode=ck_mode,
    )

    for sec in sections:
        st.markdown(f"**{sec['title']}**")
        for i, item in enumerate(sec["items"]):
            st.checkbox(item, key=f"ck_{ck_mode}_{sec['title']}_{i}")

    md_text = checklist_to_markdown(sections, mode=ck_mode)
    st.download_button(
        label="⬇️ Download Checklist as Markdown",
        data=md_text,
        file_name="Maryland_LTC_Medicaid_Checklist.md",
        mime="text/markdown",
        use_container_width=True,
    )

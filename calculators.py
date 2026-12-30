"""Deterministic 2026 Maryland LTC Medicaid & Medicare SNF calculators."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

CONSTANTS_PATH = Path(__file__).resolve().parent / "constants_2026.json"


def load_constants(path: Path | None = None) -> dict[str, Any]:
    with open(path or CONSTANTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def calculate_spend_down(
    marital_status: str,
    checking_savings: float = 0.0,
    investments_retirement: float = 0.0,
    secondary_property: float = 0.0,
    whole_life_total_face_value: float = 0.0,
    whole_life_total_cash_value: float = 0.0,
    revocable_burial_funds: float = 0.0,
    home_equity: float = 0.0,
    spouse_or_exempt_dependent_in_home: bool = False,
    constants: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Calculate countable assets, CSRA, home equity check, and spend-down gap."""
    c = constants or load_constants()
    single_limit = float(c["single_asset_limit"])
    csra_min = float(c["csra_min"])
    csra_max = float(c["csra_max"])
    wl_cap = float(c["whole_life_face_value_exemption_cap"])
    burial_cap = float(c["revocable_burial_fund_cap"])
    home_cap = float(c["home_equity_limit_md"])

    # Whole life policy rule (COMAR 10.09.24.08):
    # Exempt if combined face value <= $1,500; otherwise ENTIRE cash surrender value counts.
    if whole_life_total_face_value > wl_cap:
        countable_whole_life = max(0.0, whole_life_total_cash_value)
        whole_life_note = (
            f"Combined whole-life face value (${whole_life_total_face_value:,.2f}) exceeds "
            f"${wl_cap:,.0f}; full cash surrender value (${countable_whole_life:,.2f}) is countable."
        )
    else:
        countable_whole_life = 0.0
        whole_life_note = (
            f"Combined whole-life face value (${whole_life_total_face_value:,.2f}) is at or below "
            f"${wl_cap:,.0f}; cash surrender value is excluded."
        )

    # Revocable burial fund up to $1,500 (reduced by excluded whole-life face value)
    excluded_wl_face = whole_life_total_face_value if whole_life_total_face_value <= wl_cap else 0.0
    effective_burial_exemption = max(0.0, burial_cap - excluded_wl_face)
    countable_burial = max(0.0, revocable_burial_funds - effective_burial_exemption)

    total_countable = round(
        max(0.0, checking_savings)
        + max(0.0, investments_retirement)
        + max(0.0, secondary_property)
        + countable_whole_life
        + countable_burial,
        2,
    )

    if marital_status == "married_community_spouse":
        raw_half = total_countable / 2.0
        csra = round(min(max(raw_half, csra_min), csra_max), 2)
        protected_total = round(single_limit + csra, 2)
    else:
        csra = 0.0
        protected_total = single_limit

    excess_to_spend_down = round(max(0.0, total_countable - protected_total), 2)

    home_eligible = spouse_or_exempt_dependent_in_home or home_equity <= home_cap
    if spouse_or_exempt_dependent_in_home:
        home_note = "Primary residence equity is exempt while a community spouse, minor child, or blind/disabled child resides there."
    elif home_equity <= home_cap:
        home_note = f"Home equity (${home_equity:,.2f}) is within Maryland's ${home_cap:,.0f} limit."
    else:
        home_note = (
            f"ALERT: Home equity (${home_equity:,.2f}) exceeds Maryland's ${home_cap:,.0f} limit "
            f"by ${home_equity - home_cap:,.2f} (disqualifies LTC unless an exempt relative resides in the home)."
        )

    return {
        "marital_status": marital_status,
        "countable_whole_life_csv": round(countable_whole_life, 2),
        "whole_life_note": whole_life_note,
        "effective_burial_exemption": round(effective_burial_exemption, 2),
        "countable_burial": round(countable_burial, 2),
        "total_countable_assets": total_countable,
        "applicant_asset_limit": single_limit,
        "community_spouse_csra": csra,
        "total_protected_assets": protected_total,
        "excess_to_spend_down": excess_to_spend_down,
        "eligible_on_resources": excess_to_spend_down == 0.0 and home_eligible,
        "home_equity_eligible": home_eligible,
        "home_equity_note": home_note,
        "reminder": "Balances are verified at 12:01 AM on the 1st day of the application month. Spend down via fair-market-value debts, care, medical needs, home repairs, or irrevocable burial contracts—never uncompensated gifts.",
    }


def calculate_patient_liability(
    gross_monthly_income: float,
    health_insurance_premiums: float = 0.0,
    has_community_spouse: bool = False,
    community_spouse_monthly_income: float = 0.0,
    approved_mmmna: float | None = None,
    uncovered_medical_expenses: float = 0.0,
    constants: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Calculate monthly institutional share of cost (patient liability) under COMAR 10.09.24.10."""
    c = constants or load_constants()
    pna = float(c["pna_monthly_single"])
    mmmna_min = float(c["mmmna_min"])
    mmmna_max = float(c["mmmna_max"])

    gross = max(0.0, gross_monthly_income)
    premiums = max(0.0, health_insurance_premiums)
    uncovered = max(0.0, uncovered_medical_expenses)

    if has_community_spouse:
        target_mmmna = mmmna_min if approved_mmmna is None else min(max(approved_mmmna, mmmna_min), mmmna_max)
        spousal_shortfall = max(0.0, target_mmmna - max(0.0, community_spouse_monthly_income))
    else:
        target_mmmna = 0.0
        spousal_shortfall = 0.0

    max_after_pna_and_ins = max(0.0, gross - pna - premiums - uncovered)
    spousal_allowance = round(min(spousal_shortfall, max_after_pna_and_ins), 2)
    patient_liability = round(max(0.0, gross - pna - premiums - uncovered - spousal_allowance), 2)

    return {
        "gross_monthly_income": round(gross, 2),
        "pna_deduction": round(pna, 2),
        "health_insurance_premiums": round(premiums, 2),
        "uncovered_medical_expenses": round(uncovered, 2),
        "effective_mmmna": round(target_mmmna, 2),
        "spousal_income_allowance": spousal_allowance,
        "monthly_patient_liability": patient_liability,
        "total_resident_and_spouse_retained": round(gross - patient_liability, 2),
    }


def calculate_lookback_penalty(
    uncompensated_transfer_total: float,
    custom_monthly_divisor: float | None = None,
    constants: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Calculate Maryland 60-month look-back transfer penalty duration (COMAR 10.09.24.08-1)."""
    c = constants or load_constants()
    monthly_div = float(custom_monthly_divisor or c["penalty_divisor_monthly"])
    daily_div = float(c["penalty_divisor_daily"])
    total = max(0.0, uncompensated_transfer_total)

    if total == 0.0 or monthly_div <= 0:
        return {
            "uncompensated_transfer_total": round(total, 2),
            "monthly_divisor": monthly_div,
            "daily_divisor": daily_div,
            "penalty_months": 0,
            "penalty_remaining_days": 0,
            "approximate_total_days": 0,
            "clock_warning": "No penalty applies when uncompensated transfers equal $0.",
        }

    full_months = int(math.floor(total / monthly_div))
    remainder = round(total - (full_months * monthly_div), 2)
    remaining_days = int(math.ceil(remainder / daily_div)) if remainder > 0 else 0
    approx_days = int(math.ceil(total / daily_div))

    return {
        "uncompensated_transfer_total": round(total, 2),
        "monthly_divisor": monthly_div,
        "daily_divisor": daily_div,
        "penalty_months": full_months,
        "penalty_remaining_days": remaining_days,
        "approximate_total_days": approx_days,
        "clock_warning": (
            "CRITICAL (COMAR 10.09.24.08-1): The penalty clock does NOT start on the gift date. "
            "It begins only when the applicant is institutionalized in a SNF, otherwise resource-eligible "
            f"(below ${c['single_asset_limit']:,.0f}), AND has submitted an LTC Medicaid application."
        ),
    }


def calculate_snf_copay(
    stay_days: int,
    prior_snf_gap_days: int | None = None,
    prior_days_used: int = 0,
    payer_type: str = "Original Medicare Part A",
    medigap_plan: str = "None",
    constants: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Calculate Days 1-20, 21-100, and >100 SNF copays with 60-day break-in-service check."""
    c = constants or load_constants()
    free_limit = int(c["snf_medicare_free_days"])
    max_covered_day = int(c["snf_medicare_copay_end_day"])
    daily_copay = float(c["snf_daily_copay_2026"])
    break_req = int(c["snf_break_in_service_days"])
    medigap_map: dict[str, float] = c["medigap_snf_coverage_pct"]
    plan_months: list[int] = c.get("facility_payment_plan_months", [12, 18])

    stay = max(0, int(stay_days))
    used_before = 0
    benefit_restarted = True
    warnings: list[str] = []

    if prior_snf_gap_days is not None and prior_snf_gap_days < break_req:
        used_before = max(0, min(int(prior_days_used), max_covered_day))
        benefit_restarted = False
        warnings.append(
            f"60-Day Break Rule NOT met ({prior_snf_gap_days} days < {break_req} days). "
            f"Continuing benefit period from day {used_before + 1} (only {max(0, max_covered_day - used_before)} Medicare days remain)."
        )

    day_start = used_before + 1
    day_end = used_before + stay

    days_1_20 = 0
    days_21_100 = 0
    days_over_100 = 0
    for d in range(day_start, day_end + 1):
        if d <= free_limit:
            days_1_20 += 1
        elif d <= max_covered_day:
            days_21_100 += 1
        else:
            days_over_100 += 1

    gross_copay = round(days_21_100 * daily_copay, 2)
    coverage_pct = float(medigap_map.get(medigap_plan, 0.0))

    if payer_type == "QMB":
        coverage_pct = 1.0
        warnings.append(
            "QMB covers Medicare SNF copays, but cannot serve as primary insurance under standard SNF admission terms."
        )
    elif payer_type == "Community MA":
        coverage_pct = 1.0
        warnings.append(
            "Community MA helps cover SNF copays; can admit for < 30 days as primary insurance with approved level / Form 3871."
        )
    elif payer_type == "SLMB":
        warnings.append(
            "SLMB pays Medicare Part B & D premiums ONLY — it does NOT cover SNF copayments. "
            "A full LTC Medicaid application is required for copayment assistance."
        )
    elif payer_type == "Medicare Advantage":
        warnings.append(
            "Medicare Advantage copays vary by plan (up to $217/day for Days 21–100). Verify exact daily rate with the plan."
        )

    if medigap_plan == "High-Deductible F" and coverage_pct > 0:
        warnings.append("High-Deductible Plan F requires meeting the annual deductible before SNF coinsurance pays 100%.")
    if days_over_100 > 0:
        warnings.append(
            f"{days_over_100} day(s) exceed Medicare's 100-day limit — stay converts to LTC Medicaid or private pay."
        )

    est_oop = round(gross_copay * (1.0 - coverage_pct), 2)
    installments = {f"{m}_month": round(est_oop / m, 2) for m in plan_months}

    return {
        "payer_type": payer_type,
        "medigap_plan": medigap_plan,
        "benefit_period_restarted": benefit_restarted,
        "days_1_20_zero_copay": days_1_20,
        "days_21_100_copay": days_21_100,
        "days_over_100_uncovered": days_over_100,
        "daily_copay_rate": daily_copay,
        "gross_copay_total": gross_copay,
        "secondary_coverage_pct": coverage_pct,
        "estimated_resident_oop": est_oop,
        "payment_plans": installments,
        "warnings": warnings,
    }


def generate_application_checklist(
    marital_status: str = "single",
    has_medicare: bool = True,
    owns_real_estate: bool = False,
    has_investments: bool = False,
    has_life_insurance: bool = False,
    has_burial_assets: bool = False,
    transfers_last_5_years: bool = False,
    needs_poa_or_guardianship: bool = False,
    mode: str = "combined",
) -> list[dict[str, Any]]:
    """Build tailored LTC Medicaid document checklist combining facility intake & State DHR/FIA 9709."""
    sections: list[dict[str, Any]] = []
    include_fc = mode in {"combined", "facility_intake_only", "facility_only"}
    include_state = mode in {"combined", "state_dhr9709_only"}

    id_items = ["Social Security Card."]
    if has_medicare:
        id_items.insert(0, "Medicare Card (front & back).")
    else:
        id_items.extend([
            "Copy of Birth Certificate and Photo ID.",
            "Pending Social Security Disability Benefits application receipt.",
            "Mandatory Medicare Part A/B Pursuit (if age 65+ or 24+ mo disabled): apply via www.medicare.gov or SSA (800) 772-1213.",
        ])
    sections.append({"title": "1. Identification & Medicare Enrollment", "items": id_items})

    if include_fc:
        sections.append({
            "title": "2. Health Insurance & Gross Monthly Income",
            "items": [
                "Front and back copies of all health insurance cards and proof of premium amounts.",
                "SSA Award Letter, OPM/Civil Service, VA benefits, pension & annuity verification statements (resident and spouse if married).",
            ],
        })

    if marital_status == "married_community_spouse":
        sections.append({
            "title": "3. Marital & Vital Statistics",
            "items": [
                "Spouse's Social Security Number and Date of Birth.",
                "Marriage Certificate (or Divorce Decree / Death Certificate if previously married).",
                "One current month of shelter & utility bills (mortgage/rent, insurance, property tax, condo fees, gas, electric, water) for MMMNA calculation.",
            ],
        })
    elif include_fc:
        sections.append({
            "title": "3. Vital Statistics & Shelter Expenses",
            "items": [
                "Divorce Decree or Death Certificate of deceased spouse (if applicable).",
                "One current month of shelter & utility bills (if maintaining a residence).",
            ],
        })

    bank_items = [
        "Mandatory 1st-of-month balance proof as of 12:01 AM on the application month.",
    ]
    if include_fc:
        bank_items.extend([
            "[Facility Intake] Month of application + 3 full prior months for all checking, savings, and money market accounts.",
            "[Facility Intake] Transaction history printout from the last statement date through today.",
        ])
    if include_state:
        bank_items.extend([
            "[DHR/FIA 9709] Current month, previous month, AND the anniversary month statement for each of the past 5 years (all owned & co-owned accounts).",
        ])
    sections.append({"title": "4. Bank & Financial Statements", "items": bank_items})

    if include_state:
        sections.append({
            "title": "5. Federal Tax Returns (DHR/FIA 9709)",
            "items": [
                "Federal tax returns for the current year and preceding 4 years (all forms & schedules).",
                "If missing, request a free Record of Account from the IRS at 1-800-908-9946.",
            ],
        })

    if owns_real_estate:
        sections.append({
            "title": "6. Real Estate Property",
            "items": [
                "Deed and current property tax assessment for all real property owned.",
                "Confirm home equity vs. Maryland's $752,000 limit (or spouse/minor/disabled child exemption).",
            ],
        })

    if has_investments:
        sections.append({
            "title": "7. Liquid & Investment Assets",
            "items": [
                "Current official statements for stocks, bonds, CDs, brokerage accounts, IRAs, and 401(k)s.",
            ],
        })

    if has_life_insurance:
        sections.append({
            "title": "8. Life Insurance Policies",
            "items": [
                "Current annual verification letter from carrier stating BOTH Face Value and Cash Surrender Value for every policy (cash value counts if combined whole-life face value > $1,500).",
            ],
        })

    if has_burial_assets:
        sections.append({
            "title": "9. Burial & Funeral Assets",
            "items": [
                "Irrevocable burial trust, prepaid funeral contract, or dedicated burial account statement.",
            ],
        })

    if transfers_last_5_years and include_state:
        sections.append({
            "title": "10. Five-Year Asset Transfer Proof (60-Month Look-Back)",
            "items": [
                "For any asset sold, traded, gifted, or disposed of in the past 5 years: type of asset, reason for transfer, fair market value, recipient name, and amount received.",
            ],
        })

    if needs_poa_or_guardianship:
        sections.append({
            "title": "11. Legal Authority",
            "items": [
                "Executed Power of Attorney (POA) or Court-Ordered Legal Guardianship documents.",
            ],
        })

    return sections


def checklist_to_markdown(sections: list[dict[str, Any]], mode: str = "combined") -> str:
    lines = [
        "# Maryland LTC Medicaid Application Checklist (2026)",
        f"_Mode: {mode} | Generated by MGCJ Medicaid RAG v2_",
        "",
    ]
    for sec in sections:
        lines.append(f"## {sec['title']}")
        for item in sec["items"]:
            lines.append(f"- [ ] {item}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"

"""Unit tests for Maryland LTC Medicaid RAG v2 calculators, parsers, and guards."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from docx import Document

from calculators import (
    calculate_lookback_penalty,
    calculate_patient_liability,
    calculate_snf_copay,
    calculate_spend_down,
    checklist_to_markdown,
    generate_application_checklist,
)
from rag_core import build_fts_query, contains_ssn_warning, load_and_chunk_corpus, verify_passcode


def _build_minimal_pdf(text: str) -> bytes:
    """Create a valid minimal single-page PDF containing readable ASCII text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /MediaBox [0 0 612 792] /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        b"5 0 obj\n<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for o in objs:
        offsets.append(len(out))
        out.extend(o)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


class TestCalculators(unittest.TestCase):
    def test_single_spend_down_and_whole_life_boundary(self):
        # Face value == $1,500 -> cash value EXCLUDED
        res_exempt = calculate_spend_down(
            marital_status="single",
            checking_savings=2000.0,
            whole_life_total_face_value=1500.0,
            whole_life_total_cash_value=1200.0,
        )
        self.assertEqual(res_exempt["countable_whole_life_csv"], 0.0)
        self.assertEqual(res_exempt["total_countable_assets"], 2000.0)
        self.assertEqual(res_exempt["excess_to_spend_down"], 0.0)
        self.assertTrue(res_exempt["eligible_on_resources"])

        # Face value == $1,501 -> ENTIRE cash value COUNTABLE
        res_count = calculate_spend_down(
            marital_status="single",
            checking_savings=2000.0,
            whole_life_total_face_value=1501.0,
            whole_life_total_cash_value=1200.0,
        )
        self.assertEqual(res_count["countable_whole_life_csv"], 1200.0)
        self.assertEqual(res_count["total_countable_assets"], 3200.0)
        self.assertEqual(res_count["excess_to_spend_down"], 700.0)
        self.assertFalse(res_count["eligible_on_resources"])

    def test_married_csra_floor_and_ceiling(self):
        # Low assets -> CSRA floor $32,532 + applicant $2,500 = $35,032
        low = calculate_spend_down(
            marital_status="married_community_spouse",
            checking_savings=50000.0,
            spouse_or_exempt_dependent_in_home=True,
        )
        self.assertEqual(low["community_spouse_csra"], 32532.0)
        self.assertEqual(low["total_protected_assets"], 35032.0)
        self.assertEqual(low["excess_to_spend_down"], 14968.0)

        # High assets -> CSRA ceiling $162,660 + applicant $2,500 = $165,160
        high = calculate_spend_down(
            marital_status="married_community_spouse",
            checking_savings=400000.0,
            spouse_or_exempt_dependent_in_home=True,
        )
        self.assertEqual(high["community_spouse_csra"], 162660.0)
        self.assertEqual(high["total_protected_assets"], 165160.0)
        self.assertEqual(high["excess_to_spend_down"], 234840.0)

    def test_home_equity_cap_and_spouse_exemption(self):
        over = calculate_spend_down(
            marital_status="single",
            checking_savings=1000.0,
            home_equity=800000.0,
            spouse_or_exempt_dependent_in_home=False,
        )
        self.assertFalse(over["home_equity_eligible"])
        self.assertFalse(over["eligible_on_resources"])

        exempt = calculate_spend_down(
            marital_status="single",
            checking_savings=1000.0,
            home_equity=800000.0,
            spouse_or_exempt_dependent_in_home=True,
        )
        self.assertTrue(exempt["home_equity_eligible"])
        self.assertTrue(exempt["eligible_on_resources"])

    def test_patient_liability_pna_and_mmmna(self):
        single = calculate_patient_liability(gross_monthly_income=2000.0, health_insurance_premiums=185.0)
        self.assertEqual(single["pna_deduction"], 109.0)
        self.assertEqual(single["monthly_patient_liability"], 1706.0)

        married = calculate_patient_liability(
            gross_monthly_income=2500.0,
            health_insurance_premiums=191.0,
            has_community_spouse=True,
            community_spouse_monthly_income=1705.0,
        )
        # Shortfall to $2,705 MMMNA = $1,000
        self.assertEqual(married["spousal_income_allowance"], 1000.0)
        self.assertEqual(married["monthly_patient_liability"], 1200.0)

    def test_lookback_penalty(self):
        res = calculate_lookback_penalty(25002.0)
        self.assertEqual(res["penalty_months"], 2)
        self.assertEqual(res["penalty_remaining_days"], 0)

        res2 = calculate_lookback_penalty(26000.0)
        self.assertEqual(res2["penalty_months"], 2)
        self.assertGreater(res2["penalty_remaining_days"], 0)

    def test_snf_copay_medigap_and_60_day_break(self):
        none_plan = calculate_snf_copay(stay_days=30, medigap_plan="None")
        self.assertEqual(none_plan["days_1_20_zero_copay"], 20)
        self.assertEqual(none_plan["days_21_100_copay"], 10)
        self.assertEqual(none_plan["gross_copay_total"], 2170.0)
        self.assertEqual(none_plan["estimated_resident_oop"], 2170.0)

        plan_k = calculate_snf_copay(stay_days=30, medigap_plan="K")
        self.assertEqual(plan_k["estimated_resident_oop"], 1085.0)

        plan_l = calculate_snf_copay(stay_days=30, medigap_plan="L")
        self.assertEqual(plan_l["estimated_resident_oop"], 542.5)

        plan_g = calculate_snf_copay(stay_days=30, medigap_plan="G")
        self.assertEqual(plan_g["estimated_resident_oop"], 0.0)

        # Readmitted after only 30 days (<60) with 20 days already used
        cont = calculate_snf_copay(stay_days=10, prior_snf_gap_days=30, prior_days_used=20, medigap_plan="None")
        self.assertFalse(cont["benefit_period_restarted"])
        self.assertEqual(cont["days_1_20_zero_copay"], 0)
        self.assertEqual(cont["days_21_100_copay"], 10)
        self.assertEqual(cont["estimated_resident_oop"], 2170.0)

        # SLMB pays $0 toward SNF copays
        slmb = calculate_snf_copay(stay_days=25, payer_type="SLMB")
        self.assertEqual(slmb["estimated_resident_oop"], 1085.0)
        self.assertTrue(any("SLMB" in w for w in slmb["warnings"]))

    def test_checklist_modes(self):
        combined = generate_application_checklist(
            marital_status="married_community_spouse",
            has_medicare=False,
            transfers_last_5_years=True,
            mode="combined",
        )
        md = checklist_to_markdown(combined, mode="combined")
        self.assertIn("[Facility Intake]", md)
        self.assertIn("DHR/FIA 9709", md)
        self.assertIn("800) 772-1213", md)
        self.assertIn("1-800-908-9946", md)

        fac_only = checklist_to_markdown(generate_application_checklist(mode="facility_intake_only"), mode="facility_intake_only")
        self.assertIn("[Facility Intake]", fac_only)
        self.assertNotIn("Federal Tax Returns", fac_only)


class TestParsersAndSecurity(unittest.TestCase):
    def test_multiformat_pdf_and_docx_chunking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf_path = root / "comar_sample.pdf"
            pdf_path.write_bytes(_build_minimal_pdf("COMAR 10.09.24.08 single applicant limit is $2,500 in Maryland."))

            docx_path = root / "sample_facility_sop.docx"
            doc = Document()
            doc.add_paragraph("Sample Harborview SNF Rule: QMB covers Medicare copays but cannot be primary insurance.")
            table = doc.add_table(rows=2, cols=2)
            table.cell(0, 0).text = "Form"
            table.cell(0, 1).text = "Purpose"
            table.cell(1, 0).text = "Form 3871"
            table.cell(1, 1).text = "Community MA stays under 30 days"
            doc.save(str(docx_path))

            chunks = load_and_chunk_corpus(root)
            texts = "\n".join(c.contextual_text for c in chunks)
            self.assertIn("COMAR 10.09.24.08", texts)
            self.assertIn("$2,500", texts)
            self.assertIn("Sample Harborview", texts)
            self.assertIn("Form 3871", texts)
            self.assertIn("Authority: COMAR", texts)

    def test_fts_query_preserves_codes_and_medigap_letters(self):
        q = build_fts_query("What does Medigap Plan K cover under COMAR 10.09.24.08-1 and Form 3871?")
        self.assertIn("10.09.24.08-1", q)
        self.assertIn("3871", q)
        self.assertIn("k", q.split(" | "))

    def test_ssn_warning_and_passcode_verify(self):
        self.assertTrue(contains_ssn_warning("Resident SSN is 123-45-6789"))
        self.assertFalse(contains_ssn_warning("Phone is (800) 772-1213"))
        self.assertTrue(verify_passcode("super-secret-123", "super-secret-123"))
        self.assertFalse(verify_passcode("wrong", "super-secret-123"))
        self.assertFalse(verify_passcode("CHANGE_ME", "CHANGE_ME"))


if __name__ == "__main__":
    unittest.main()

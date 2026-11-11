"""
LawLingo Integrated Pipeline Inference CLI.

Executes end-to-end legal intelligence on input judgments:
- Extracts legal entities via fine-tuned LegalNER
- Classifies judgment discourse via fine-tuned Rhetorical Role sequence classifier
- Extracts and normalizes statutory citations and case references
- Stores predictions with confidence scores, paragraph positions, and exact character offsets
- Features structured logging and error handling

Usage:
    # Run inference on sample judgments:
    python3 scripts/run_pipeline_inference.py --sample

    # Run inference on custom text:
    python3 scripts/run_pipeline_inference.py --text "The Supreme Court of India allowed appeal under Section 302 IPC."

    # Run inference on a file and export JSON:
    python3 scripts/run_pipeline_inference.py --file path/to/judgment.txt --output_json predictions.json
"""

import os
import sys
import json
import logging
import argparse
from typing import Dict, Any

sys.path.insert(0, os.path.abspath("."))
from src.pipeline import LawLingoPipeline


# ==============================================================================
# SAMPLE JUDGMENT TEST FIXTURES
# ==============================================================================

SAMPLE_JUDGMENT_1 = """IN THE SUPREME COURT OF INDIA
CRIMINAL APPELLATE JURISDICTION
Criminal Appeal No. 1204 of 2024
(Arising out of SLP (Crl.) No. 8921 of 2023)

[HON'BLE MR. JUSTICE SANJAY KISHAN KAUL AND HON'BLE MR. JUSTICE SUDHANSHU DHULIA, JJ.]
Appearances:
Mr. Kapil Sibal, Senior Advocate, for the Appellant.
Mr. Tushar Mehta, Solicitor General, for the Respondent State of Maharashtra.

The factual background of the case is that on 14 August 2018, the Central Bureau of Investigation registered FIR under Section 120B r/w Section 420 of the Indian Penal Code against the appellant. The allegations pertain to alleged financial irregularities in the allocation of government contracts at Mumbai.

The central issue for determination before this Court is whether the High Court of Bombay was justified in declining pre-arrest bail under Section 438 of the Code of Criminal Procedure, having regard to the principles governing personal liberty under Article 21 of the Constitution of India.

Learned Senior Counsel appearing for the appellant vehemently argued that the entire case is based on documentary evidence which is already in the custody of the investigating agency. It was further submitted that the appellant has cooperated with the investigation on every occasion and there is no risk of flight.

PW-1 in his cross-examination categorically conceded that the payments were authorized by the departmental committee and there is no evidence of kickbacks. The forensic audit report Exhibit P-15 also does not attribute any forged signature to the appellant.

It is well settled law as laid down in 2023 INSC 1004 and AIR 1973 SC 1461 that the power to grant anticipatory bail is an instrument of personal liberty and must not be exercised in an arbitrary manner. When custodial interrogation is not required, incarceration prior to conviction works as an unwarranted punishment.

Held: In the result, the criminal appeal is allowed. The impugned judgment passed by the High Court is set aside. The appellant is directed to be released on anticipatory bail on furnishing a personal bond of Rs. 50,000 with two sureties of like amount.
"""

SAMPLE_JUDGMENT_2 = """IN THE SUPREME COURT OF INDIA
CIVIL APPELLATE JURISDICTION
Civil Appeal No. 4502 of 2023

[HON'BLE DR. JUSTICE D.Y. CHANDRACHUD, CHIEF JUSTICE OF INDIA AND HON'BLE MR. JUSTICE J.B. PARDIWALA, JJ.]

The Reserve Bank of India issued circular notifications under Section 35A of the Banking Regulation Act, 1949 directing scheduled commercial banks to enforce mandatory disclosures. The State Bank of India challenged the circular before the High Court of Delhi at New Delhi.

The question of law is whether the regulatory directions issued by the Reserve Bank of India violate the fundamental rights guaranteed under Article 19(1)(g) of the Constitution of India.

Counsel for the petitioner contended that the directions impose an unreasonable restriction on commercial autonomy. On the other hand, Senior Counsel appearing for the Union of India submitted that the directions were framed in public interest to safeguard financial stability.

The data presented by the central bank in Exhibit R-1 demonstrates that non-performing assets decreased significantly following the adoption of the regulatory framework.

An economic regulatory policy formulated by an expert statutory body like the central bank is entitled to judicial deference unless shown to be palpably arbitrary or unconstitutional.

Operative Order: Accordingly, the civil appeal stands dismissed with no order as to costs. The judgment and order of the High Court is affirmed.
"""


def render_terminal_analysis(result: Dict[str, Any]):
    """Pretty-prints the analysis results to stdout."""
    doc_id = result.get("document_id", "Unknown")
    total_p = result.get("total_paragraphs", 0)
    entities = result.get("entities", [])
    citations = result.get("citations", [])
    exec_time = result.get("processing_time_ms", 0.0)
    role_counts = result.get("role_distribution_summary", {})

    print("\n" + "=" * 80)
    print(f"LAW LINGO — INTEGRATED PIPELINE ANALYSIS REPORT: {doc_id}")
    print("=" * 80)
    print(f"Total Paragraphs:  {total_p}")
    print(f"Entities Found:    {len(entities)}")
    print(f"Citations Found:   {len(citations)}")
    print(f"Execution Time:    {exec_time} ms")
    print("-" * 80)

    print("\n[1] RHETORICAL DISCOURSE STRUCTURE:")
    for role, count in sorted(role_counts.items(), key=lambda x: -x[1]):
        pct = (count / total_p * 100) if total_p > 0 else 0.0
        bar = "█" * int(pct / 5)
        print(f"  {role:<15} : {count:>2} paragraphs ({pct:>5.1f}%) {bar}")

    print("\n[2] PARAGRAPH-BY-PARAGRAPH CLASSIFICATION:")
    for p in result.get("paragraphs", []):
        idx = p["paragraph_index"]
        role = p["rhetorical_role"]["primary_role"]
        conf = p["rhetorical_role"]["confidence"]
        text_snip = p["text"][:110].replace("\n", " ") + "..."
        print(f"  P{idx:02d} [{role:<11}] (conf={conf:.2f}): \"{text_snip}\"")

    print("\n[3] EXTRACTED LEGAL ENTITIES & CONFIDENCE SCORES:")
    if not entities:
        print("  (No entities detected)")
    else:
        for ent in entities:
            lbl = ent["label"]
            txt = ent["text"]
            conf = ent["confidence"]
            src = ent["source"]
            s, e = ent["start_char"], ent["end_char"]
            print(f"  • {lbl:<15} : \"{txt}\" (chars {s}:{e}, conf={conf:.2f}, source={src})")

    print("\n[4] STATUTES & CITATIONS EXTRACTED:")
    if not citations:
        print("  (No citations detected)")
    else:
        for c in citations:
            ctype = c["citation_type"]
            matched = c["matched_text"]
            norm = c["normalized_text"]
            status = c["match_status"]
            print(f"  • {ctype:<15} : \"{matched}\" -> normalized: \"{norm}\" ({status})")

    if result.get("decision_paragraphs"):
        print("\n[5] OPERATIVE DECISION SUMMARY:")
        for dp in result["decision_paragraphs"]:
            print(f"  Paragraph {dp['paragraph_index']}: {dp['text']}")

    print("=" * 80 + "\n")


def main():
    parser = argparse.ArgumentParser(description="LawLingo Integrated Pipeline Inference CLI")
    parser.add_argument("--text", type=str, help="Raw legal text to analyze")
    parser.add_argument("--file", type=str, help="Path to judgment text file")
    parser.add_argument("--sample", action="store_true", help="Run end-to-end inference on built-in sample judgments")
    parser.add_argument("--output_json", type=str, help="Path to write output JSON")
    parser.add_argument("--log_level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    # Configure logging
    numeric_level = getattr(logging, args.log_level.upper(), logging.INFO)
    logging.basicConfig(level=numeric_level, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    print("=" * 70)
    print("LAWLINGO INTEGRATED INFERENCE ENGINE")
    print("=" * 70)

    # Initialize Pipeline
    pipeline = LawLingoPipeline(
        ner_model_path="models/legal_ner_inlegalbert/best_tuned_checkpoint",
        rhetorical_model_path="models/rhetorical_roles_inlegalbert/best_tuned_checkpoint",
        auto_load_models=True,
    )

    all_results = []

    if args.sample:
        print("\n>>> Running End-to-End Inference on Sample Judgment 1 (Criminal Appeal)...")
        res1 = pipeline.analyze_text(
            text=SAMPLE_JUDGMENT_1,
            document_id="2024_INSC_CRIMINAL_APPEAL_1204",
            metadata={"year": 2024, "type": "Criminal Appeal", "jurisdiction": "Supreme Court of India"},
        )
        render_terminal_analysis(res1)
        all_results.append(res1)

        print("\n>>> Running End-to-End Inference on Sample Judgment 2 (Civil Appeal / Banking Regulation)...")
        res2 = pipeline.analyze_text(
            text=SAMPLE_JUDGMENT_2,
            document_id="2023_INSC_CIVIL_APPEAL_4502",
            metadata={"year": 2023, "type": "Civil Appeal", "jurisdiction": "Supreme Court of India"},
        )
        render_terminal_analysis(res2)
        all_results.append(res2)

    elif args.file:
        if not os.path.exists(args.file):
            print(f"Error: File '{args.file}' not found.")
            sys.exit(1)
        with open(args.file, "r", encoding="utf-8") as f:
            content = f.read()
        doc_id = os.path.basename(args.file).replace(".txt", "")
        res = pipeline.analyze_text(text=content, document_id=doc_id)
        render_terminal_analysis(res)
        all_results.append(res)

    elif args.text:
        res = pipeline.analyze_text(text=args.text, document_id="custom_text_input")
        render_terminal_analysis(res)
        all_results.append(res)

    else:
        print("No input provided. Use --sample to test built-in cases, or pass --text or --file.")
        sys.exit(0)

    if args.output_json:
        os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(all_results if len(all_results) > 1 else all_results[0], f, indent=2)
        print(f"Inference predictions exported to: {args.output_json}")


if __name__ == "__main__":
    main()


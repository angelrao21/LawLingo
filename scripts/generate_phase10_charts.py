"""
scripts/generate_phase10_charts.py - Generate publication-grade SVG evaluation charts for Phase 10.
"""

import json
import os


def write_bar_chart_svg(title: str, subtitle: str, rows: list[tuple[str, float, str]], out_path: str, max_val: float = 0.30):
    width, height = 760, 64 + len(rows) * 34 + 30
    left_margin, right_margin = 240, 75
    bar_max_w = width - left_margin - right_margin

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FDFBF7" rx="10"/>',
        f'<text x="20" y="28" font-family="Georgia, serif" font-size="16" font-weight="bold" fill="#0B192C">{title}</text>',
        f'<text x="20" y="46" font-family="sans-serif" font-size="11" fill="#486581">{subtitle}</text>',
    ]
    for idx, (label, val, color) in enumerate(rows):
        y = 66 + idx * 34
        bw = max(2.0, min(bar_max_w, (val / max_val) * bar_max_w)) if max_val > 0 else 2.0
        lines.append(f'<text x="20" y="{y + 15}" font-family="sans-serif" font-size="11" fill="#102A43">{label}</text>')
        lines.append(f'<rect x="{left_margin}" y="{y + 2}" width="{bar_max_w}" height="18" rx="4" fill="#F3ECE0"/>')
        lines.append(f'<rect x="{left_margin}" y="{y + 2}" width="{bw:.1f}" height="18" rx="4" fill="{color}"/>')
        lines.append(f'<text x="{left_margin + bw + 8:.1f}" y="{y + 15}" font-family="monospace" font-size="11" font-weight="bold" fill="#0B192C">{val:.4f}</text>')
    lines.append("</svg>")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ret_path = "data/reports/retrieval_evaluation/phase10_retrieval_validation.json"
    if os.path.exists(ret_path):
        with open(ret_path, "r", encoding="utf-8") as f:
            ret = json.load(f)
        rows = []
        for r in ret.get("held_out_test_comparison", []):
            color = "#0D9488" if "Phase 7" in r["method"] else ("#C59B27" if "v2" in r["method"] else "#243B53")
            rows.append((r["method"], float(r["ndcg_at_10"]), color))
        write_bar_chart_svg(
            "Phase 10 Precedent Retrieval Comparison (NDCG@10)",
            "10 Query-Disjoint Held-Out Test Queries (Deduplicated, NDCG <= 1.0)",
            rows,
            "data/reports/retrieval_evaluation/phase10_retrieval_ndcg10.svg",
            max_val=0.25,
        )

    mod_path = "data/reports/model_evaluation/phase10_model_improvements.json"
    if os.path.exists(mod_path):
        with open(mod_path, "r", encoding="utf-8") as f:
            mod = json.load(f)
        mrows = [
            ("Classical RR LogReg (Orig)", 0.6346, "#486581"),
            ("Classical RR Tuned (Phase 10)", float(mod["classical_rhetorical_tuned"]["test_evaluation"]["accuracy"]), "#C59B27"),
            ("Transformer RR MiniLM (8k Orig)", 0.6716, "#486581"),
            ("Transformer RR MiniLM (25.4k P10)", float(mod["rhetorical_roles_phase10"]["test_evaluation"]["accuracy"]), "#0D9488"),
            ("LegalNER MiniLM (sqrt Orig F1)", 0.6201, "#486581"),
            ("LegalNER MiniLM (unweighted P10 F1)", float(mod["legal_ner_phase10"]["test_evaluation"]["overall_f1"]), "#0D9488"),
        ]
        write_bar_chart_svg(
            "Phase 10 Before vs. After Model Performance",
            "Held-Out LegalEval Test Splits (Accuracy for RR, Micro-F1 for LegalNER)",
            mrows,
            "data/reports/model_evaluation/phase10_model_comparison.svg",
            max_val=0.80,
        )
    print("Generated Phase 10 SVG evaluation charts.")


if __name__ == "__main__":
    main()

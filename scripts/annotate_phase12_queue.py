"""
scripts/annotate_phase12_queue.py - Interactive Human Verification Workflow for Unjudged Candidates.

Allows a domain expert to review data/evaluation/phase10_human_annotation_queue.csv
and record verified grades (0=Irrelevant, 1=Partially Relevant, 2=Highly Relevant) into
data/evaluation/phase12_verified_human_additions.csv without ever auto-labeling unverified rows.
"""

import csv
import os
import sys

QUEUE_PATH = "data/evaluation/phase10_human_annotation_queue.csv"
OUT_PATH = "data/evaluation/phase12_verified_human_additions.csv"


def main():
    if not os.path.exists(QUEUE_PATH):
        print(f"Queue not found at {QUEUE_PATH}")
        sys.exit(1)

    with open(QUEUE_PATH, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"Loaded {len(rows)} UNVERIFIED candidate pairs from {QUEUE_PATH}.")
    print("Enter grade: 0 (Non-relevant), 1 (Related), 2 (Highly relevant), s (Skip), q (Quit & Save)\n")

    verified = []
    for idx, r in enumerate(rows, start=1):
        print(f"[{idx}/{len(rows)}] {r['query_id']}: {r['query_text']}")
        print(f"  Candidate: {r['candidate_document_key']} — {r['candidate_case_name']} (RRF rank {r['candidate_rank_rrf']})")
        print(f"  Excerpt:   {r['snippet'][:220]}...")
        ans = input("  Grade [0/1/2/s/q]: ").strip().lower()
        if ans == "q":
            break
        if ans in ("0", "1", "2"):
            r_out = dict(r)
            r_out["human_relevance_grade"] = ans
            r_out["annotation_status"] = "HUMAN_VERIFIED"
            verified.append(r_out)

    if verified:
        write_header = not os.path.exists(OUT_PATH)
        with open(OUT_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(verified[0].keys()))
            if write_header:
                writer.writeheader()
            writer.writerows(verified)
        print(f"Saved {len(verified)} human-verified annotations to {OUT_PATH}.")
    else:
        print("No annotations recorded.")


if __name__ == "__main__":
    main()

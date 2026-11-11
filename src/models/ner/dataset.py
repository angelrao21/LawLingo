"""
LawLingo LegalNER PyTorch Dataset.

Converts verified human annotations into token-classification PyTorch tensors
with fast tokenizer offset mappings, special token masking (-100), and class weight computation.
Strictly rejects unverified or provisional records when in verified-only mode.
"""

import json
from typing import List, Dict, Any, Optional, Tuple
import torch
from torch.utils.data import Dataset
import pyarrow.parquet as pq

from src.annotation.ner_bio_converter import (
    convert_spans_to_bio,
    build_bio_label_maps,
    VALID_ENTITY_CLASSES,
)

LABEL2ID, ID2LABEL = build_bio_label_maps(VALID_ENTITY_CLASSES)

VERIFIED_STATUSES = {
    "ACCEPTED_AS_SUGGESTED",
    "CORRECTED_SPANS",
    "ADDED_NEW_ENTITIES",
    "VERIFIED_VALID",
    "VERIFIED_EMPTY",
}


class PrerequisiteError(Exception):
    """Raised when training is attempted without verified human annotations."""
    pass


class LegalNERDataset(Dataset):
    def __init__(
        self,
        records: List[Dict[str, Any]],
        tokenizer: Any,
        label2id: Optional[Dict[str, int]] = None,
        max_length: int = 512,
        strict_verified_only: bool = True,
    ):
        self.tokenizer = tokenizer
        self.label2id = label2id or LABEL2ID
        self.max_length = max_length
        self.strict_verified_only = strict_verified_only

        # Filter for verified records
        self.verified_records = []
        for r in records:
            status = r.get("review_status", "")
            # Check if this record has been verified by a human
            if status in VERIFIED_STATUSES:
                self.verified_records.append(r)

        if self.strict_verified_only and len(self.verified_records) == 0:
            raise PrerequisiteError(
                "PREREQUISITE CHECK FAILED: Found 0 human-verified annotations in the dataset! "
                "Per project requirements, models must NEVER be trained on provisional heuristics "
                "or unlabelled text. Human verification under data/annotation/ner/ must be completed first."
            )

        # Use verified records if strict; else fallback for unit testing
        self.active_records = self.verified_records if self.strict_verified_only else records
        self.features = self._prepare_features()

    def _prepare_features(self) -> List[Dict[str, torch.Tensor]]:
        features = []
        for r in self.active_records:
            text = r.get("text", "")
            # Prefer verified_entity_spans, fallback to suggested_spans only if not strict
            spans_raw = r.get("verified_entity_spans")
            if (not spans_raw or spans_raw == "[]") and not self.strict_verified_only:
                spans_raw = r.get("suggested_spans") or r.get("entity_spans") or "[]"

            if isinstance(spans_raw, str):
                try:
                    spans = json.loads(spans_raw)
                except Exception:
                    spans = []
            elif isinstance(spans_raw, list):
                spans = spans_raw
            else:
                spans = []

            bio_res = convert_spans_to_bio(
                text=text,
                spans=spans,
                tokenizer=self.tokenizer,
                label2id=self.label2id,
                max_length=self.max_length,
                ignore_special_tokens=True,  # sets CLS/SEP/PAD to -100
            )

            input_ids = torch.tensor(bio_res["input_ids"], dtype=torch.long)
            attention_mask = torch.tensor(bio_res["attention_mask"], dtype=torch.long)
            labels = torch.tensor(bio_res["bio_ids"], dtype=torch.long)

            features.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
                "example_id": r.get("example_id", ""),
                "tokens": bio_res["tokens"],
                "gold_bio_tags": bio_res["bio_tags"],
            })

        return features

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.features[idx]

    def compute_class_weights(self, mode: str = "sqrt") -> torch.Tensor:
        """
        Computes inverse frequency class weights to address the severe imbalance
        where 'O' background tokens vastly outnumber entity tokens.
        Modes:
          - 'sqrt': Square root smoothed inverse frequency (default)
          - 'linear': Normalized inverse frequency with upper cap
          - 'none': Uniform weights (1.0 for all classes)
        """
        if mode == "none":
            return torch.ones(len(self.label2id), dtype=torch.float)

        counts = torch.zeros(len(self.label2id), dtype=torch.float)
        for item in self.features:
            labels = item["labels"]
            valid_labels = labels[labels != -100]
            for lbl in valid_labels:
                counts[lbl.item()] += 1.0

        # Smooth and invert
        total_tokens = counts.sum().item()
        weights = torch.ones(len(self.label2id), dtype=torch.float)
        num_classes = len(self.label2id)

        for i in range(len(counts)):
            if counts[i] > 0:
                if mode == "sqrt":
                    weights[i] = (total_tokens / (num_classes * counts[i])) ** 0.5
                elif mode == "linear":
                    raw = total_tokens / (num_classes * counts[i])
                    weights[i] = min(raw, 25.0)
                else:
                    weights[i] = 1.0
            else:
                weights[i] = 1.0

        # Normalize weights so mean is 1.0
        weights = weights / weights.mean()
        return weights


def load_dataset_split(
    parquet_path: str,
    split_name: str,
    tokenizer: Any,
    strict_verified_only: bool = True,
    max_length: int = 512,
) -> LegalNERDataset:
    """Loads a partition and wraps it into LegalNERDataset with prerequisite enforcement."""
    table = pq.read_table(parquet_path)
    records = table.to_pylist()
    filtered = [r for r in records if r.get("split") == split_name]
    return LegalNERDataset(
        records=filtered,
        tokenizer=tokenizer,
        max_length=max_length,
        strict_verified_only=strict_verified_only,
    )


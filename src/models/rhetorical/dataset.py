"""
LawLingo Rhetorical Role PyTorch Dataset.

Converts verified paragraph text into sequence-classification PyTorch tensors
with fast tokenizer padding, truncation (max_length=512), and class weight computation.
Strictly rejects UNKNOWN, provisional, or unverified records.
"""

from typing import List, Dict, Any, Optional
import torch
from torch.utils.data import Dataset
import pyarrow.parquet as pq

from src.models.rhetorical.metrics import ROLE2ID, CANONICAL_ROLES

VERIFIED_STATUSES = {
    "ACCEPTED_SUGGESTION",
    "ASSIGNED_LABEL",
    "CORRECTED_LABEL",
    "VERIFIED_VALID",
}


class PrerequisiteError(Exception):
    """Raised when training is attempted without verified human annotations."""
    pass


class RhetoricalRoleDataset(Dataset):
    def __init__(
        self,
        records: List[Dict[str, Any]],
        tokenizer: Any,
        max_length: int = 512,
        strict_verified_only: bool = True,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.strict_verified_only = strict_verified_only

        # Filter strictly for verified records with a valid primary label
        self.verified_records = []
        for r in records:
            status = r.get("review_status", "")
            primary_label = r.get("verified_primary_label", "")

            # Exclude UNKNOWN, provisional headers, and unreviewed records
            if status in VERIFIED_STATUSES and primary_label in ROLE2ID:
                self.verified_records.append(r)

        if self.strict_verified_only and len(self.verified_records) == 0:
            raise PrerequisiteError(
                "PREREQUISITE CHECK FAILED: Found 0 human-verified annotations in the Rhetorical Role dataset! "
                "Per project requirements, models must NEVER be trained on UNKNOWN or provisional labels. "
                "Human review under data/annotation/rhetorical_roles/ must be completed first."
            )

        # Active pool
        self.active_records = self.verified_records if self.strict_verified_only else records
        self.features = self._prepare_features()

    def _prepare_features(self) -> List[Dict[str, Any]]:
        features = []
        for r in self.active_records:
            text = r.get("text", "")
            primary_label = r.get("verified_primary_label")

            # Fallback for synthetic unit test fixtures only
            if (not primary_label or primary_label not in ROLE2ID) and not self.strict_verified_only:
                primary_label = r.get("suggested_label") or r.get("existing_label")

            if primary_label not in ROLE2ID:
                continue

            label_id = ROLE2ID[primary_label]

            encoded = self.tokenizer(
                text,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )

            features.append({
                "input_ids": encoded["input_ids"].squeeze(0),
                "attention_mask": encoded["attention_mask"].squeeze(0),
                "label": torch.tensor(label_id, dtype=torch.long),
                "example_id": r.get("example_id", ""),
                "text": text,
                "gold_role": primary_label,
            })

        return features

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.features[idx]

    def compute_class_weights(self, mode: str = "sqrt") -> torch.Tensor:
        """
        Computes inverse frequency class weights to address class imbalance
        across the 7 rhetorical roles.
        Modes:
          - 'sqrt': Square root smoothed inverse frequency (default)
          - 'linear': Normalized linear inverse frequency with upper cap
          - 'none': Uniform weights (1.0 for all classes)
        """
        if mode == "none":
            return torch.ones(len(ROLE2ID), dtype=torch.float)

        counts = torch.zeros(len(ROLE2ID), dtype=torch.float)
        for item in self.features:
            lbl_id = item["label"].item()
            counts[lbl_id] += 1.0

        total_samples = counts.sum().item()
        weights = torch.ones(len(ROLE2ID), dtype=torch.float)
        num_classes = len(ROLE2ID)

        for i in range(len(counts)):
            if counts[i] > 0:
                if mode == "sqrt":
                    weights[i] = (total_samples / (num_classes * counts[i])) ** 0.5
                elif mode == "linear":
                    raw = total_samples / (num_classes * counts[i])
                    weights[i] = min(raw, 20.0)
                else:
                    weights[i] = 1.0
            else:
                weights[i] = 1.0

        # Normalize weights so mean is 1.0
        weights = weights / weights.mean()
        return weights


def load_rhetorical_dataset_split(
    parquet_path: str,
    split_name: str,
    tokenizer: Any,
    strict_verified_only: bool = True,
    max_length: int = 512,
) -> RhetoricalRoleDataset:
    """Loads a partition from parquet and wraps it into RhetoricalRoleDataset."""
    table = pq.read_table(parquet_path)
    records = table.to_pylist()
    filtered = [r for r in records if r.get("split") == split_name]
    return RhetoricalRoleDataset(
        records=filtered,
        tokenizer=tokenizer,
        max_length=max_length,
        strict_verified_only=strict_verified_only,
    )


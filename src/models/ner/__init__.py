"""
LawLingo LegalNER Models Package.
"""

from src.models.ner.dataset import LegalNERDataset, PrerequisiteError, load_dataset_split
from src.models.ner.trainer import LegalNERTrainer
from src.models.ner.metrics import compute_entity_metrics, extract_entities_from_bio
from src.models.ner.baseline import HeuristicLegalNERBaseline

__all__ = [
    "LegalNERDataset",
    "PrerequisiteError",
    "load_dataset_split",
    "LegalNERTrainer",
    "compute_entity_metrics",
    "extract_entities_from_bio",
    "HeuristicLegalNERBaseline",
]


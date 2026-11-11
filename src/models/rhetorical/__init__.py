"""
LawLingo Rhetorical Role Classification Models Package.
"""

from src.models.rhetorical.dataset import (
    RhetoricalRoleDataset,
    PrerequisiteError,
    load_rhetorical_dataset_split,
)
from src.models.rhetorical.metrics import (
    ROLE2ID,
    ID2ROLE,
    CANONICAL_ROLES,
    compute_sequence_metrics,
    extract_misclassifications,
)
from src.models.rhetorical.baseline import PositionHeuristicRhetoricalBaseline
from src.models.rhetorical.trainer import RhetoricalRoleTrainer

__all__ = [
    "RhetoricalRoleDataset",
    "PrerequisiteError",
    "load_rhetorical_dataset_split",
    "ROLE2ID",
    "ID2ROLE",
    "CANONICAL_ROLES",
    "compute_sequence_metrics",
    "extract_misclassifications",
    "PositionHeuristicRhetoricalBaseline",
    "RhetoricalRoleTrainer",
]


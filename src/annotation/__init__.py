"""
LawLingo Annotation and Token Classification Package.
Provides utilities for human-in-the-loop review, Label Studio import/export converters,
inter-annotator agreement metrics, adjudication workflows, and quality validation.
"""

from .ner_bio_converter import (
    convert_spans_to_bio,
    reconstruct_spans_from_bio,
    batch_convert_to_bio,
    VALID_ENTITY_CLASSES,
)
from .label_studio import (
    parquet_to_label_studio_ner,
    parquet_to_label_studio_rr,
    parse_label_studio_ner_export,
    parse_label_studio_rr_export,
    VALID_NER_CLASSES,
    VALID_RR_CLASSES,
)
from .agreement import (
    compute_rhetorical_role_agreement,
    compute_ner_span_agreement,
    compute_ner_character_kappa,
)
from .adjudication import (
    merge_and_adjudicate_rr_gold,
    merge_and_adjudicate_ner_gold,
    filter_verified_gold_dataset,
)
from .validation import (
    validate_ner_records,
    validate_rr_records,
)

__all__ = [
    "convert_spans_to_bio",
    "reconstruct_spans_from_bio",
    "batch_convert_to_bio",
    "VALID_ENTITY_CLASSES",
    "parquet_to_label_studio_ner",
    "parquet_to_label_studio_rr",
    "parse_label_studio_ner_export",
    "parse_label_studio_rr_export",
    "VALID_NER_CLASSES",
    "VALID_RR_CLASSES",
    "compute_rhetorical_role_agreement",
    "compute_ner_span_agreement",
    "compute_ner_character_kappa",
    "merge_and_adjudicate_rr_gold",
    "merge_and_adjudicate_ner_gold",
    "filter_verified_gold_dataset",
    "validate_ner_records",
    "validate_rr_records",
]

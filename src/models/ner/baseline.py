"""
LawLingo Baseline NER Model.

Provides a deterministic heuristic / dictionary baseline for comparison
against fine-tuned transformer token classification models (e.g. InLegalBERT).
"""

from typing import List, Dict, Any
from src.annotation.ner_bio_converter import convert_spans_to_bio
from src.citation import LegalCitationExtractor, CitationType


class HeuristicLegalNERBaseline:
    """
    Deterministic rule-based baseline that extracts legal entities via regular expressions
    and maps them into BIO token classification sequences.
    """
    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        self.citation_extractor = LegalCitationExtractor(auto_load_matcher=False)

    def predict_spans(self, text: str) -> List[Dict[str, Any]]:
        extracted = self.citation_extractor.extract(text)
        spans = []
        for c in extracted:
            lbl = c.citation_type
            if lbl == CitationType.CASE_CITATION.value:
                mapped_label = "CASE_CITATION"
            elif lbl == CitationType.STATUTE.value:
                mapped_label = "STATUTE"
            elif lbl == CitationType.SECTION.value:
                mapped_label = "SECTION"
            else:
                mapped_label = "O"

            spans.append({
                "start": c.start,
                "end": c.end,
                "label": mapped_label,
                "text": c.raw_text,
            })
        return spans

    def predict_bio_tags(self, text: str, max_length: int = 512) -> List[str]:
        spans = self.predict_spans(text)
        res = convert_spans_to_bio(
            text=text,
            spans=spans,
            tokenizer=self.tokenizer,
            max_length=max_length,
            ignore_special_tokens=False,
        )
        return res["bio_tags"]

    def evaluate_batch(
        self, texts: List[str], gold_bio_tags: List[List[str]], max_length: int = 512
    ) -> Dict[str, Any]:
        from src.models.ner.metrics import compute_entity_metrics

        pred_tags = [self.predict_bio_tags(t, max_length=max_length) for t in texts]
        return compute_entity_metrics(pred_tags, gold_bio_tags)


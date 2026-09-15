from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List, Literal, Tuple

from .segmenter import Segment

TopicScorerName = Literal[
    "tf_cosine",
    "tfidf_query_aware",
    "bm25_query_aware",
    "query_only_tfidf",
    "entity_relation",
]

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+", re.UNICODE)
_CJK_RE = re.compile(r"^[\u4e00-\u9fff]+$", re.UNICODE)
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "based", "by", "did",
    "do", "does", "for", "from", "give", "how", "in", "is", "it", "of",
    "on", "or", "read", "return", "short", "that", "the", "their", "they",
    "this", "to", "was", "were", "what", "when", "where", "which", "who",
    "why", "with", "would", "answer", "document", "documents", "question",
}


def terms(text: str, *, remove_stopwords: bool = False) -> list[str]:
    result: list[str] = []
    for token in _TOKEN_RE.findall(text):
        token = token.strip().lower()
        if not token:
            continue
        if _CJK_RE.match(token):
            chars = list(token)
            result.extend(chars)
            result.extend(
                "".join(chars[i : i + 2]) for i in range(max(0, len(chars) - 1))
            )
        elif not remove_stopwords or token not in _STOPWORDS:
            result.append(token)
    return result


def _tf(text: str, *, remove_stopwords: bool = False) -> Counter[str]:
    return Counter(terms(text, remove_stopwords=remove_stopwords))


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    dot = sum(a[k] * b[k] for k in common)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


@dataclass(frozen=True)
class TopicScore:
    segment_id: int
    score: float


class TextTopicScorer:
    """Lexical topic baselines with optional query-aware QA ranking.

    ``tf_cosine`` preserves the original generated-text-only baseline. The two
    query-aware methods combine the original question with recent generated text
    and remove common instruction words before ranking prompt segments.
    """

    def __init__(
        self,
        segments: Iterable[Segment],
        *,
        method: TopicScorerName = "tf_cosine",
        query_text: str = "",
        query_weight: float = 2.0,
        min_score: float | None = None,
        min_margin: float = 0.0,
    ):
        if query_weight < 0:
            raise ValueError("query_weight must be non-negative")
        if min_margin < 0:
            raise ValueError("min_margin must be non-negative")
        self.segments = list(segments)
        self.method = method
        self.query_text = query_text
        self.query_weight = query_weight
        self.min_score = min_score
        self.min_margin = min_margin
        remove_stopwords = method != "tf_cosine"
        self.segment_vectors = {
            segment.segment_id: _tf(
                self._document_text(segment.text),
                remove_stopwords=remove_stopwords,
            )
            for segment in self.segments
        }
        self.document_frequency: Counter[str] = Counter()
        for vector in self.segment_vectors.values():
            self.document_frequency.update(vector.keys())
        self.num_documents = len(self.segment_vectors)
        lengths = [sum(vector.values()) for vector in self.segment_vectors.values()]
        self.average_document_length = (
            sum(lengths) / len(lengths) if lengths else 0.0
        )

    def _document_text(self, text: str) -> str:
        if self.method == "tf_cosine" or not self.query_text.strip():
            return text
        # LongBench prompts repeat the question after the context. Mask that copy
        # so query-aware scorers rank evidence rather than the prompt instruction.
        return re.sub(
            re.escape(self.query_text.strip()), " ", text, flags=re.IGNORECASE
        )

    def _query_vector(self, recent_text: str) -> Counter[str]:
        if self.method == "tf_cosine":
            return _tf(recent_text)
        query = _tf(self.query_text, remove_stopwords=True)
        recent = _tf(recent_text, remove_stopwords=True)
        if self.method == "query_only_tfidf":
            return query
        if self.method == "entity_relation":
            emphasized: Counter[str] = Counter()
            raw_terms = terms(self.query_text, remove_stopwords=True)
            relation_terms = {
                "before", "after", "between", "caused", "called",
                "located", "used", "born", "died",
            }
            for term, count in query.items():
                weight = 1.0
                if any(char.isdigit() for char in term) or len(term) >= 7:
                    weight = 3.0
                elif term in relation_terms:
                    weight = 2.0
                emphasized[term] += count * weight
            for term in raw_terms:
                if term not in emphasized:
                    emphasized[term] += 0.5
            for term, count in recent.items():
                emphasized[term] += 0.25 * count
            return emphasized
        combined: Counter[str] = Counter(recent)
        for term, count in query.items():
            combined[term] += count * self.query_weight
        return combined

    def _idf(self, term: str) -> float:
        return math.log(
            (self.num_documents + 1)
            / (self.document_frequency.get(term, 0) + 1)
        ) + 1.0

    def _tfidf_score(self, query: Counter[str], document: Counter[str]) -> float:
        query_weighted = Counter(
            {term: count * self._idf(term) for term, count in query.items()}
        )
        document_weighted = Counter(
            {
                term: (1.0 + math.log(count)) * self._idf(term)
                for term, count in document.items()
                if count > 0
            }
        )
        return _cosine(query_weighted, document_weighted)

    def _bm25_score(self, query: Counter[str], document: Counter[str]) -> float:
        if not query or not document or self.average_document_length <= 0:
            return 0.0
        k1 = 1.2
        b = 0.75
        document_length = sum(document.values())
        score = 0.0
        for term, query_count in query.items():
            frequency = document.get(term, 0)
            if frequency <= 0:
                continue
            document_frequency = self.document_frequency.get(term, 0)
            idf = math.log(
                1.0
                + (self.num_documents - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )
            denominator = frequency + k1 * (
                1.0 - b + b * document_length / self.average_document_length
            )
            score += min(float(query_count), 3.0) * idf * (
                frequency * (k1 + 1.0) / denominator
            )
        return score

    def _raw_scores(self, recent_text: str) -> list[TopicScore]:
        query = self._query_vector(recent_text)
        scores: list[TopicScore] = []
        for segment in self.segments:
            document = self.segment_vectors[segment.segment_id]
            if self.method == "tf_cosine":
                score = _cosine(query, document)
            elif self.method in {
                "tfidf_query_aware",
                "query_only_tfidf",
                "entity_relation",
            }:
                score = self._tfidf_score(query, document)
            elif self.method == "bm25_query_aware":
                score = self._bm25_score(query, document)
            else:  # pragma: no cover - guarded by CLI/type choices
                raise ValueError(f"Unknown topic scorer: {self.method}")
            scores.append(TopicScore(segment_id=segment.segment_id, score=score))
        scores.sort(key=lambda item: (-item.score, item.segment_id))
        return scores

    def score(self, text: str, top_m: int) -> List[TopicScore]:
        scores = self._raw_scores(text)
        if self.min_score is not None:
            scores = [item for item in scores if item.score > self.min_score]
        scores = scores[: max(0, top_m)]
        if self.min_margin > 0.0 and scores:
            runner_up = scores[1].score if len(scores) > 1 else 0.0
            relative_margin = (scores[0].score - runner_up) / max(
                abs(scores[0].score), 1e-12
            )
            if relative_margin < self.min_margin:
                return []
        return scores

    def active_segment_ids(self, text: str, top_m: int) -> set[int]:
        return {item.segment_id for item in self.score(text, top_m)}

    def score_pairs(self, text: str, top_m: int) -> List[Tuple[int, float]]:
        return [(item.segment_id, item.score) for item in self.score(text, top_m)]

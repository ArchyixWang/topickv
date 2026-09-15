from topic_kv.segmenter import Segment
from topic_kv.text_topic import TextTopicScorer


SEGMENTS = [
    Segment(0, 0, 10, "Common background about cities and general history."),
    Segment(1, 10, 20, "Ada Lovelace wrote notes about the Analytical Engine."),
    Segment(2, 20, 30, "Question: What did Ada Lovelace write about?"),
]


def test_legacy_tf_cosine_preserves_zero_score_fill() -> None:
    scores = TextTopicScorer(SEGMENTS).score("Ada", 3)
    assert len(scores) == 3
    assert scores[-1].score == 0.0


def test_query_aware_tfidf_masks_prompt_question_and_drops_zero_scores() -> None:
    scorer = TextTopicScorer(
        SEGMENTS,
        method="tfidf_query_aware",
        query_text="What did Ada Lovelace write about?",
        min_score=0.0,
    )
    scores = scorer.score("", 3)
    assert scores[0].segment_id == 1
    assert all(item.score > 0.0 for item in scores)


def test_query_aware_bm25_ranks_evidence_first() -> None:
    scorer = TextTopicScorer(
        SEGMENTS,
        method="bm25_query_aware",
        query_text="What did Ada Lovelace write about?",
        min_score=0.0,
    )
    assert scorer.score("Analytical", 3)[0].segment_id == 1


def test_relative_margin_gate_can_disable_uncertain_topic() -> None:
    segments = [
        Segment(0, 0, 10, "alpha evidence"),
        Segment(1, 10, 20, "alpha evidence"),
    ]
    scorer = TextTopicScorer(
        segments,
        method="tfidf_query_aware",
        query_text="alpha",
        min_score=0.0,
        min_margin=0.1,
    )
    assert scorer.score("", 2) == []

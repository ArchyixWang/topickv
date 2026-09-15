from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional

from .segmenter import Segment, token_to_segment_map


class TraceRecorder:
    def __init__(self, output_dir: Path, segments: Iterable[Segment]):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.segments = list(segments)
        self.token_to_segment = token_to_segment_map(self.segments)
        self._retrieval_fh = (self.output_dir / "retrieval_trace.jsonl").open(
            "w", encoding="utf-8"
        )
        self._topic_fh = (self.output_dir / "topic_trace.jsonl").open(
            "w", encoding="utf-8"
        )
        self.write_segments()

    def write_segments(self) -> None:
        path = self.output_dir / "segments.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for segment in self.segments:
                fh.write(json.dumps(segment.to_json(), ensure_ascii=False) + "\n")

    def record_topic_state(
        self,
        decode_step: int,
        recent_text: str,
        topic_scores: list[tuple[int, float]],
    ) -> None:
        row = {
            "decode_step": decode_step,
            "recent_text": recent_text,
            "top_segments": [
                {"segment_id": segment_id, "score": score}
                for segment_id, score in topic_scores
            ],
        }
        self._topic_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._topic_fh.flush()

    def record_retrieval(
        self,
        decode_step: int,
        layer_idx: int,
        retrieved_token_indices: list[int],
        active_segment_ids: Optional[set[int]] = None,
        topic_scores: Optional[list[tuple[int, float]]] = None,
        topic_source: Optional[str] = None,
    ) -> None:
        active_segment_ids = active_segment_ids or set()
        segment_ids = [
            self.token_to_segment.get(int(token_idx))
            for token_idx in retrieved_token_indices
        ]
        segment_ids_clean = [sid for sid in segment_ids if sid is not None]
        unique_segments = sorted(set(segment_ids_clean))
        topic_hits = sum(1 for sid in segment_ids_clean if sid in active_segment_ids)
        row = {
            "decode_step": decode_step,
            "layer_idx": layer_idx,
            "num_retrieved_tokens": len(retrieved_token_indices),
            "retrieved_token_indices": [int(x) for x in retrieved_token_indices],
            "retrieved_segment_ids": segment_ids,
            "unique_segment_ids": unique_segments,
            "active_segment_ids": sorted(active_segment_ids),
            "topic_hit_count": topic_hits,
            "topic_hit_rate": (
                topic_hits / len(segment_ids_clean) if segment_ids_clean else None
            ),
            "topic_source": topic_source,
            "topic_scores": [
                {"segment_id": segment_id, "score": score}
                for segment_id, score in (topic_scores or [])
            ],
        }
        self._retrieval_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._retrieval_fh.flush()

    def close(self) -> None:
        self._retrieval_fh.close()
        self._topic_fh.close()

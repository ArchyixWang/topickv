from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, List


@dataclass(frozen=True)
class Segment:
    segment_id: int
    start_token: int
    end_token: int
    text: str

    def to_json(self) -> dict:
        return asdict(self)


def build_fixed_token_segments(
    token_ids: Iterable[int],
    tokenizer,
    segment_size: int,
) -> List[Segment]:
    if segment_size <= 0:
        raise ValueError("segment_size must be positive")

    ids = list(token_ids)
    segments: List[Segment] = []
    for segment_id, start in enumerate(range(0, len(ids), segment_size)):
        end = min(start + segment_size, len(ids))
        text = tokenizer.decode(ids[start:end], skip_special_tokens=False)
        segments.append(
            Segment(
                segment_id=segment_id,
                start_token=start,
                end_token=end,
                text=text,
            )
        )
    return segments


def token_to_segment_map(segments: Iterable[Segment]) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for segment in segments:
        for token_idx in range(segment.start_token, segment.end_token):
            mapping[token_idx] = segment.segment_id
    return mapping

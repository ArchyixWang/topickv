from .segmenter import Segment, build_fixed_token_segments, token_to_segment_map
from .policy import TopicWorkingSetPolicy
from .text_topic import TextTopicScorer, TopicScorerName, terms
from .trace import TraceRecorder

try:
    from .hierarchical import (
        NaiveRandomKVScheduler,
        NaiveOffloadKVScheduler,
        MagicPIGKVScheduler,
        SharedHiddenTopicKVScheduler,
        SharedSemanticTree,
        StandaloneTopicKVScheduler,
        TopicTree,
    )
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    NaiveRandomKVScheduler = None
    NaiveOffloadKVScheduler = None
    MagicPIGKVScheduler = None
    SharedHiddenTopicKVScheduler = None
    SharedSemanticTree = None
    StandaloneTopicKVScheduler = None
    TopicTree = None

__all__ = [
    "Segment",
    "build_fixed_token_segments",
    "token_to_segment_map",
    "TopicWorkingSetPolicy",
    "StandaloneTopicKVScheduler",
    "SharedHiddenTopicKVScheduler",
    "SharedSemanticTree",
    "NaiveRandomKVScheduler",
    "NaiveOffloadKVScheduler",
    "MagicPIGKVScheduler",
    "TopicTree",
    "TextTopicScorer",
    "TopicScorerName",
    "terms",
    "TraceRecorder",
]

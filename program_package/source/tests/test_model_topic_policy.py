from __future__ import annotations

import unittest

from topic_kv.policy import TopicWorkingSetPolicy

try:
    import torch
except ModuleNotFoundError:  # local documentation environments may omit torch
    torch = None


class RetrievalVotePolicyTest(unittest.TestCase):
    def test_votes_only_affect_the_next_decode_step(self) -> None:
        policy = TopicWorkingSetPolicy(
            token_to_segment={0: 0, 1: 0, 2: 1, 3: 1, 4: 2},
            strategy="hybrid_retrieval_vote_ema_ranked",
            max_tokens=2,
            topic_top_m=2,
            topic_vote_decay=0.0,
        )
        policy.update_active_segments(0, [(2, 1.0)])
        policy.select(
            [0, 1, 2, 3],
            layer_idx=0,
            ranked_token_indices=[0, 2, 1, 3],
        )
        self.assertEqual(policy.current_topic_scores(), [(2, 1.0)])

        policy.update_active_segments(1, [(2, 1.0)])
        self.assertEqual(policy.topic_source, "retrieval_vote_ema")
        self.assertEqual(policy.current_topic_scores()[0][0], 0)
        self.assertGreater(policy.active_scores[0], policy.active_scores[1])

    def test_invalid_decay_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TopicWorkingSetPolicy({}, topic_vote_decay=1.1)


@unittest.skipUnless(torch is not None, "torch is required for centroid scoring")
class QueryKeyCentroidPolicyTest(unittest.TestCase):
    class FakeCache:
        def __init__(self) -> None:
            self.keys = torch.tensor(
                [[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]]
            )
            self.values = torch.zeros_like(self.keys)
            self.indices = torch.arange(4)

        def get(self, layer_idx: int, batch_idx: int = 0):
            return self.keys, self.values, self.indices

    def test_current_query_ranks_matching_key_segment(self) -> None:
        policy = TopicWorkingSetPolicy(
            token_to_segment={0: 0, 1: 0, 2: 1, 3: 1},
            strategy="hybrid_query_key_centroid_ranked",
            max_tokens=1,
            topic_top_m=1,
        )
        policy.update_active_segments(0, [(0, 1.0)])
        policy.observe_query(
            0,
            [torch.tensor([[0.0, 1.0], [0.0, 1.0]])],
            self.FakeCache(),
        )
        self.assertEqual(policy.topic_source, "query_key_centroid")
        self.assertEqual(policy.current_topic_scores()[0][0], 1)
        selected = policy.select(
            [0, 1, 2, 3],
            layer_idx=0,
            ranked_token_indices=[0, 2, 1, 3],
        )
        self.assertEqual(selected, [2])


@unittest.skipUnless(torch is not None, "torch is required for prototype scoring")
class QueryKeyMultiPrototypePolicyTest(unittest.TestCase):
    class FakeCache:
        def __init__(self) -> None:
            self.keys = torch.tensor(
                [[
                    [1.0, 0.0],
                    [1.0, 0.0],
                    [-1.0, 0.0],
                    [-1.0, 0.0],
                    [0.6, 0.8],
                    [0.6, 0.8],
                    [0.6, 0.8],
                    [0.6, 0.8],
                ]]
            )
            self.values = torch.zeros_like(self.keys)
            self.indices = torch.arange(8)

        def get(self, layer_idx: int, batch_idx: int = 0):
            return self.keys, self.values, self.indices

    def test_multiple_prototypes_preserve_a_matching_subtopic(self) -> None:
        mapping = {token_idx: token_idx // 4 for token_idx in range(8)}
        policy = TopicWorkingSetPolicy(
            token_to_segment=mapping,
            strategy="hybrid_query_key_multi_prototype_ranked",
            max_tokens=1,
            topic_top_m=1,
            topic_prototypes_per_segment=2,
        )
        policy.observe_query(
            0,
            [torch.tensor([[1.0, 0.0], [1.0, 0.0]])],
            self.FakeCache(),
        )
        self.assertEqual(policy.topic_source, "query_key_multi_prototype")
        self.assertEqual(policy.current_topic_scores()[0][0], 0)
        selected = policy.select(
            list(range(8)),
            layer_idx=0,
            ranked_token_indices=[4, 0, 5, 1, 6, 2, 7, 3],
        )
        self.assertEqual(selected, [0])

    def test_invalid_prototype_count_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TopicWorkingSetPolicy({}, topic_prototypes_per_segment=0)


class CurrentCandidateTopicPolicyTest(unittest.TestCase):
    def test_current_candidates_affect_the_same_selection_call(self) -> None:
        policy = TopicWorkingSetPolicy(
            token_to_segment={0: 0, 1: 1, 2: 1, 3: 1},
            strategy="hybrid_current_candidate_topic_ranked",
            max_tokens=2,
            topic_top_m=1,
        )
        selected = policy.select(
            [0, 1, 2, 3],
            layer_idx=0,
            ranked_token_indices=[1, 0, 2, 3],
        )
        self.assertEqual(policy.topic_source, "current_candidate_topic")
        self.assertEqual(policy.current_topic_scores()[0][0], 1)
        self.assertEqual(selected, [1, 2])


class CurrentHeadConsensusTopicPolicyTest(unittest.TestCase):
    def test_multiple_heads_outvote_single_head_repetition(self) -> None:
        policy = TopicWorkingSetPolicy(
            token_to_segment={0: 0, 1: 0, 2: 1, 3: 2},
            strategy="hybrid_current_head_consensus_topic_ranked",
            max_tokens=1,
            topic_top_m=1,
        )
        selected = policy.select(
            [0, 1, 2, 3],
            layer_idx=0,
            ranked_token_indices=[0, 1, 2, 3],
            ranked_token_indices_by_head=[[0, 2, 3], [2, 3]],
        )
        self.assertEqual(policy.topic_source, "current_head_consensus_topic")
        self.assertEqual(policy.current_topic_scores()[0][0], 1)
        self.assertEqual(selected, [2])


class SegmentCountGatedPolicyTest(unittest.TestCase):
    def test_short_context_uses_exact_ranked_fallback(self) -> None:
        policy = TopicWorkingSetPolicy(
            token_to_segment={0: 0, 1: 0, 2: 1, 3: 1},
            strategy="hybrid_segment_count_gated_current_candidate_ranked",
            max_tokens=2,
            topic_min_segments=3,
        )
        selected = policy.select(
            [0, 1, 2, 3],
            layer_idx=0,
            ranked_token_indices=[2, 0, 3, 1],
        )
        self.assertEqual(policy.topic_source, "segment_count_gate_fallback")
        self.assertEqual(selected, [0, 2])

    def test_long_context_uses_current_candidate_signal(self) -> None:
        policy = TopicWorkingSetPolicy(
            token_to_segment={idx: idx for idx in range(3)},
            strategy="hybrid_segment_count_gated_current_candidate_ranked",
            max_tokens=1,
            topic_min_segments=3,
            topic_top_m=1,
        )
        selected = policy.select(
            [0, 1, 2],
            layer_idx=0,
            ranked_token_indices=[1, 0, 2],
        )
        self.assertEqual(policy.topic_source, "current_candidate_topic")
        self.assertEqual(selected, [1])


class TopicResidualPolicyTest(unittest.TestCase):
    def test_residual_budget_replaces_only_the_configured_prefix(self) -> None:
        policy = TopicWorkingSetPolicy(
            token_to_segment={0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 2},
            strategy="hybrid_topic_residual_ranked",
            max_tokens=3,
            topic_top_m=1,
            topic_protected_fraction=0.5,
        )
        policy.update_active_segments(0, [(1, 1.0)])
        selected = policy.select(
            list(range(6)),
            layer_idx=0,
            ranked_token_indices=[0, 2, 1, 3, 4, 5],
            ranked_protected_indices=[0, 1],
        )
        self.assertEqual(selected, [0, 2, 3])

    def test_invalid_protected_fraction_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TopicWorkingSetPolicy({}, topic_protected_fraction=1.1)


if __name__ == "__main__":
    unittest.main()

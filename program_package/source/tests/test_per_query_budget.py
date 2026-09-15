from __future__ import annotations

import unittest

import numpy as np
import torch

from kv_offload.indexer import BucketEntry, LayerHeadIndex
from kv_offload.retriever import KVRetriever
from topic_kv.policy import ADVANCED_PER_QUERY_STRATEGIES, TopicWorkingSetPolicy


class FakeHNSW:
    def __init__(self, labels: list[list[int]], distances: list[list[float]]):
        self.labels = np.asarray(labels, dtype=np.int64)
        self.distances = np.asarray(distances, dtype=np.float32)

    def knn_query(self, queries, k: int, num_threads: int):
        del queries, num_threads
        return self.labels[:, :k], self.distances[:, :k]


class PerQueryIndexTest(unittest.TestCase):
    def test_norm_buckets_use_quantile_boundaries(self) -> None:
        norms = torch.arange(1, 101, dtype=torch.float32).square()
        keys = torch.stack((norms, torch.zeros_like(norms)), dim=-1)
        index = LayerHeadIndex(
            keys,
            torch.arange(100, dtype=torch.long),
            num_buckets=4,
            random_seed=20260728,
            num_threads=1,
        )

        self.assertEqual([bucket.num_tokens for bucket in index.buckets], [25] * 4)

    def test_norm_aware_rescoring_is_independent_per_query(self) -> None:
        index = LayerHeadIndex.__new__(LayerHeadIndex)
        index.num_threads = 1
        index.buckets = [
            BucketEntry(
                hnsw=FakeHNSW([[1], [2]], [[0.1], [0.8]]),
                num_tokens=1,
            ),
            BucketEntry(
                hnsw=FakeHNSW(
                    [[3, 4], [5, 6]],
                    [[0.8, 0.95], [0.1, 0.2]],
                ),
                num_tokens=2,
            ),
        ]
        index.norm_ranges = [(0.5, 1.5), (9.5, 10.5)]

        ranked = index.search_ranked_per_query(torch.eye(2), top_k=2)

        # Bucket 2 wins query 0 despite lower cosine because its norm is 10x.
        self.assertEqual(ranked[0], [3, 1])
        self.assertEqual(ranked[1], [5, 6])
        self.assertEqual(index.search_ranked(torch.eye(2), top_k=2), [3, 5, 1, 6])


class FakeCache:
    num_kv_heads = 2
    head_dim = 1

    def __init__(self) -> None:
        token_indices = torch.arange(13, dtype=torch.long)
        keys = torch.stack(
            [token_indices.float(), token_indices.float() + 100.0]
        ).unsqueeze(-1)
        self.layer = (keys, keys.clone(), token_indices)

    def has_data(self, batch_idx: int = 0) -> bool:
        return batch_idx == 0

    def get(self, layer_idx: int, batch_idx: int = 0):
        self.assert_valid(layer_idx, batch_idx)
        return self.layer

    @staticmethod
    def assert_valid(layer_idx: int, batch_idx: int) -> None:
        if layer_idx != 0 or batch_idx != 0:
            raise KeyError((layer_idx, batch_idx))


class FakeIndexer:
    def has_index(self, layer_idx: int, batch_idx: int = 0) -> bool:
        return layer_idx == 0 and batch_idx == 0

    def search_ranked_per_query(
        self, layer_idx, head_idx, queries, top_k, batch_idx=0
    ):
        del layer_idx, queries, batch_idx
        ranked = {
            0: [[0, 1, 2, 3], [1, 0, 4, 5]],
            1: [[10, 11, 9, 8], [11, 12, 10, 9]],
        }[head_idx]
        return [items[:top_k] for items in ranked]


class PerQueryRetrieverTest(unittest.TestCase):
    def test_gqa_union_is_per_kv_head_and_masked(self) -> None:
        retriever = KVRetriever(
            cpu_cache=FakeCache(),
            indexer=FakeIndexer(),
            top_k_per_head=2,
        )
        query = torch.ones(1, 4, 1, 1)

        result = retriever.retrieve(0, query, num_q_heads=4)

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result.per_query_token_indices, [[0, 1], [1, 0], [10, 11], [11, 12]])
        self.assertEqual(result.group_token_indices, [[0, 1], [10, 11, 12]])
        self.assertEqual(tuple(result.keys.shape), (1, 4, 3, 1))
        self.assertEqual(
            result.valid_mask[0].tolist(),
            [
                [True, True, False],
                [True, True, False],
                [True, True, True],
                [True, True, True],
            ],
        )
        self.assertEqual(result.keys[0, 0, :, 0].tolist(), [0.0, 1.0, 0.0])
        self.assertEqual(result.keys[0, 2, :, 0].tolist(), [110.0, 111.0, 112.0])
        stats = retriever.get_perf_stats()
        self.assertEqual(stats["selected_per_query_refs"], 8)
        self.assertEqual(stats["query_head_selection_events"], 4)
        self.assertEqual(stats["budget_mismatch_query_selections"], 0)
        self.assertEqual(stats["min_selected_tokens_per_query"], 2)
        self.assertEqual(stats["max_selected_tokens_per_query"], 2)
        self.assertEqual(stats["retrieved_token_refs"], 5)
        self.assertEqual(stats["padded_token_refs"], 6)


class AdvancedPerQueryPolicyTest(unittest.TestCase):
    class PolicyCache:
        def __init__(self) -> None:
            torch.manual_seed(20260728)
            keys = torch.randn(2, 64, 4)
            keys[:, :16, 0] += 2.0
            self.layer = (
                keys,
                torch.zeros_like(keys),
                torch.arange(64, dtype=torch.long),
            )

        def get(self, layer_idx: int, batch_idx: int = 0):
            if layer_idx != 0 or batch_idx != 0:
                raise KeyError((layer_idx, batch_idx))
            return self.layer

    def test_all_ten_strategies_enforce_exact_b4(self) -> None:
        mapping = {token_idx: token_idx // 8 for token_idx in range(64)}
        texts = {
            segment_id: f"Entity{segment_id} evidence relation alpha beta"
            for segment_id in range(8)
        }
        candidates = list(range(16))
        query = torch.tensor([1.0, 0.0, 0.0, 0.0])
        for strategy in sorted(ADVANCED_PER_QUERY_STRATEGIES):
            with self.subTest(strategy=strategy):
                policy = TopicWorkingSetPolicy(
                    mapping,
                    strategy=strategy,
                    segment_texts=texts,
                    query_text="How are Entity0 and Entity1 related?",
                )
                policy.update_active_segments(0, [(0, 1.0), (1, 0.5)])
                policy.observe_query(
                    0,
                    [torch.stack([query, query]), torch.stack([query, query])],
                    self.PolicyCache(),
                )
                selected = policy.select_per_query_head(
                    candidates,
                    layer_idx=0,
                    budget=4,
                    kv_head_idx=0,
                    query_head_idx=0,
                    query=query,
                    ranked_token_indices_by_head=[candidates, candidates],
                )
                self.assertEqual(len(selected), 4)
                self.assertEqual(len(set(selected)), 4)
                self.assertTrue(set(selected).issubset(candidates))

    def test_legacy_policy_budget_is_overridden_per_query(self) -> None:
        policy = TopicWorkingSetPolicy(
            {token_idx: token_idx // 2 for token_idx in range(16)},
            strategy="protected_ranked",
            max_tokens=32,
        )
        selected = policy.select_per_query_head(
            list(range(16)),
            layer_idx=0,
            budget=4,
            kv_head_idx=0,
            query_head_idx=0,
            query=torch.ones(4),
        )
        self.assertEqual(selected, [0, 1, 2, 3])
        self.assertEqual(policy.max_tokens, 32)


if __name__ == "__main__":
    unittest.main()

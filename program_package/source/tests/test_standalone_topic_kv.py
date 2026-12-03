from __future__ import annotations

import unittest

import torch

from topic_kv.hierarchical import (
    LayerRegionStatistics,
    NaiveRandomKVScheduler,
    SharedHiddenTopicKVScheduler,
    SharedSemanticTree,
    StandaloneTopicKVScheduler,
    TopicTree,
)


class FakeCache:
    num_kv_heads = 1
    head_dim = 3

    def __init__(self) -> None:
        torch.manual_seed(20260728)
        self.keys = torch.randn(1, 24, 3)
        self.values = torch.zeros_like(self.keys)
        self.indices = torch.arange(100, 124, dtype=torch.long)

    def get(self, layer_idx: int, batch_idx: int = 0):
        if layer_idx != 0 or batch_idx != 0:
            raise KeyError((layer_idx, batch_idx))
        return self.keys, self.values, self.indices


class FakeGlobalIndex:
    def __init__(self) -> None:
        self.calls = 0

    def search_ranked_per_query(
        self, layer_idx, head_idx, queries, top_k, batch_idx=0
    ):
        del layer_idx, head_idx, batch_idx
        self.calls += 1
        base = list(range(123, 99, -1))[:top_k]
        return [base[:] for _ in range(queries.size(0))]


class TopicTreeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cache = FakeCache()
        self.tree = TopicTree.build(
            self.cache.keys[0], self.cache.indices, leaf_size=4
        )

    def test_tree_preserves_adjacent_coverage(self) -> None:
        self.assertEqual(self.tree.root.start, 0)
        self.assertEqual(self.tree.root.end, 24)
        self.assertEqual(
            sorted(self.tree.root.positions.tolist()), list(range(24))
        )

        def check(node) -> None:
            if node.is_leaf:
                self.assertEqual(node.positions.tolist(), list(range(node.start, node.end)))
                return
            self.assertIsNotNone(node.left)
            self.assertIsNotNone(node.right)
            assert node.left is not None and node.right is not None
            self.assertEqual(node.left.end, node.right.start)
            self.assertEqual(node.start, node.left.start)
            self.assertEqual(node.end, node.right.end)
            check(node.left)
            check(node.right)

        check(self.tree.root)

    def test_centroid_radius_is_a_valid_mips_upper_bound(self) -> None:
        queries = torch.randn(8, 3)

        def check(node, query) -> None:
            exact_max = float((self.tree.keys[node.positions] @ query).max())
            self.assertLessEqual(exact_max, TopicTree.upper_bound(node, query) + 1e-5)
            if not node.is_leaf:
                assert node.left is not None and node.right is not None
                check(node.left, query)
                check(node.right, query)

        for query in queries:
            check(self.tree.root, query)

    def test_routing_obeys_scan_budget(self) -> None:
        routed = self.tree.route_positions(torch.tensor([1.0, 0.0, 0.0]), 7)
        self.assertEqual(routed.numel(), 7)
        self.assertEqual(len(set(routed.tolist())), 7)

    def test_batched_routing_obeys_each_query_budget(self) -> None:
        routed = self.tree.route_positions_batch(
            torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), 9
        )
        self.assertEqual(tuple(routed.shape), (2, 9))
        self.assertTrue(all(len(set(row)) == 9 for row in routed.tolist()))


class FlatPageRouteTest(unittest.TestCase):
    def test_flat_route_scans_ranked_fixed_pages_within_budget(self) -> None:
        keys = torch.tensor(
            [[[1.0, 0.0], [0.9, 0.0], [0.8, 0.0], [0.7, 0.0],
              [0.0, 1.0], [0.0, 0.9], [0.0, 0.8], [0.0, 0.7]]]
        )
        indices = torch.arange(8)
        hidden = torch.randn(8, 3)
        tree = SharedSemanticTree.build(
            hidden, indices, leaf_size=4, topology_mode="fixed"
        )
        stats = LayerRegionStatistics.build(keys, tree)
        queries = torch.tensor([[0.0, 1.0]])
        routed = stats.route_flat_pages_batch(tree, 0, queries, scan_budget=5)

        self.assertEqual(len(routed), 1)
        self.assertEqual(routed[0].numel(), 5)
        self.assertEqual(len(set(routed[0].tolist())), 5)
        self.assertTrue(set(routed[0].tolist()).issubset(set(range(8))))
        self.assertEqual(routed[0][:4].tolist(), [4, 5, 6, 7])

    def test_flat_page_scheduler_keeps_candidate_and_fallback_budgets(self) -> None:
        cache = FakeCache()
        cache.indices = torch.arange(24, dtype=torch.long)
        class LocalGlobalIndex:
            calls = 0

            def search_ranked_per_query(
                self, layer_idx, head_idx, queries, top_k, batch_idx=0
            ):
                del layer_idx, head_idx, batch_idx
                self.calls += 1
                return [list(range(top_k)) for _ in range(queries.size(0))]

        index = LocalGlobalIndex()
        scheduler = SharedHiddenTopicKVScheduler(
            leaf_size=4,
            max_region_size=4,
            scan_fraction=0.5,
            fallback_fraction=0.5,
            routing_mode="flat_page",
            semantic_fusion_weight=0.25,
            radius_penalty=0.5,
        )
        scheduler.set_prefill_hidden_states(torch.randn(1, 24, 5))
        scheduler.prepare_offload(cache.indices)
        scheduler.register_layer_keys(0, cache.keys, cache.indices)

        ranked = scheduler.rank_candidates_per_query(
            layer_idx=0,
            kv_head_idx=0,
            queries=torch.tensor([[1.0, 0.0, 0.0]]),
            top_k=8,
            cpu_cache=cache,
            indexer=index,
        )

        self.assertEqual(len(ranked), 1)
        self.assertEqual(len(ranked[0]), 8)
        self.assertEqual(index.calls, 1)
        counters = scheduler.get_stats()
        self.assertEqual(counters["scanned_token_refs"], 12)
        self.assertEqual(counters["fallback_candidate_refs"], 4)


class StandaloneSchedulerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cache = FakeCache()
        self.index = FakeGlobalIndex()
        self.queries = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    def test_gamma_one_matches_global_hnsw_control(self) -> None:
        scheduler = StandaloneTopicKVScheduler(
            leaf_size=4, scan_fraction=0.25, fallback_fraction=1.0
        )
        ranked = scheduler.rank_candidates_per_query(
            layer_idx=0,
            kv_head_idx=0,
            queries=self.queries,
            top_k=8,
            cpu_cache=self.cache,
            indexer=self.index,
        )
        self.assertEqual(ranked, [list(range(123, 115, -1))] * 2)

    def test_candidate_cap_and_exact_final_budget(self) -> None:
        scheduler = StandaloneTopicKVScheduler(
            leaf_size=4, scan_fraction=0.5, fallback_fraction=0.25
        )
        ranked = scheduler.rank_candidates_per_query(
            layer_idx=0,
            kv_head_idx=0,
            queries=self.queries,
            top_k=8,
            cpu_cache=self.cache,
            indexer=self.index,
        )
        self.assertEqual(len(ranked), 2)
        self.assertTrue(all(len(items) <= 8 for items in ranked))
        selected = [
            scheduler.select_per_query_head(
                items,
                layer_idx=0,
                budget=4,
                kv_head_idx=0,
                query_head_idx=query_idx,
                query=self.queries[query_idx],
            )
            for query_idx, items in enumerate(ranked)
        ]
        self.assertTrue(all(len(items) == 4 for items in selected))
        stats = scheduler.get_stats()
        self.assertEqual(stats["route_calls"], 2)
        self.assertEqual(stats["batched_route_batches"], 1)
        self.assertEqual(stats["max_candidates"], 8)

    def test_naive_random_draws_from_full_offloaded_cache(self) -> None:
        scheduler = NaiveRandomKVScheduler(seed=7)
        ranked = scheduler.rank_candidates_per_query(
            layer_idx=0,
            kv_head_idx=0,
            queries=self.queries,
            top_k=4,
            cpu_cache=self.cache,
            indexer=self.index,
        )
        self.assertEqual([len(items) for items in ranked], [4, 4])
        self.assertTrue(
            all(set(items).issubset(set(self.cache.indices.tolist())) for items in ranked)
        )
        self.assertEqual(self.index.calls, 0)

    def test_naive_offload_alias_processes_all_cpu_rows(self) -> None:
        from topic_kv.hierarchical import NaiveOffloadKVScheduler

        scheduler = NaiveOffloadKVScheduler(seed=7)
        ranked = scheduler.rank_candidates_per_query(
            layer_idx=0,
            kv_head_idx=0,
            queries=self.queries,
            top_k=4,
            cpu_cache=self.cache,
            indexer=self.index,
        )
        self.assertEqual(scheduler.topic_source, "naive_offload")
        self.assertTrue(scheduler.returns_all_tokens)
        self.assertEqual([len(items) for items in ranked], [len(self.cache.indices)] * 2)
        self.assertEqual(ranked[0], self.cache.indices.tolist())


class SharedHiddenTopicKVTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cache = FakeCache()
        self.index = FakeGlobalIndex()
        self.queries = torch.tensor(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        )
        torch.manual_seed(20260729)
        self.hidden = torch.randn(1, 160, 12)

    def test_semantic_tree_is_shared_and_adjacent(self) -> None:
        tree = SharedSemanticTree.build(
            self.hidden[0, 100:124], self.cache.indices, leaf_size=4
        )
        self.assertEqual(tree.root_id, len(tree.nodes) - 1)
        root = tree.nodes[tree.root_id]
        self.assertEqual((root.start, root.end), (0, 24))
        self.assertEqual(len(tree.leaf_ids), 6)
        for node in tree.nodes:
            if node.is_leaf:
                continue
            assert node.left is not None and node.right is not None
            left = tree.nodes[node.left]
            right = tree.nodes[node.right]
            self.assertEqual(left.end, right.start)
            self.assertEqual((node.start, node.end), (left.start, right.end))

    def test_fixed_tree_is_balanced_and_preserves_adjacent_coverage(self) -> None:
        tree = SharedSemanticTree.build(
            self.hidden[0, 100:124],
            self.cache.indices,
            leaf_size=4,
            topology_mode="fixed",
        )
        root = tree.nodes[tree.root_id]
        self.assertEqual((root.start, root.end), (0, 24))
        self.assertEqual(len(tree.leaf_ids), 6)
        self.assertEqual(len(tree.nodes), 11)
        self.assertEqual(tuple(tree.semantic_prototypes.shape), (11, 12))
        self.assertTrue(
            torch.allclose(
                torch.linalg.vector_norm(tree.semantic_prototypes, dim=1),
                torch.ones(11),
                atol=1e-5,
            )
        )
        for node in tree.nodes:
            if node.is_leaf:
                continue
            assert node.left is not None and node.right is not None
            left = tree.nodes[node.left]
            right = tree.nodes[node.right]
            self.assertEqual(left.end, right.start)
            self.assertEqual((node.start, node.end), (left.start, right.end))

    def test_shuffled_topology_is_deterministic_and_changes_merges(self) -> None:
        semantic = SharedSemanticTree.build(
            self.hidden[0, 100:124],
            self.cache.indices,
            leaf_size=4,
            topology_mode="semantic",
        )
        shuffled_a = SharedSemanticTree.build(
            self.hidden[0, 100:124],
            self.cache.indices,
            leaf_size=4,
            topology_mode="shuffled",
            random_seed=19,
        )
        shuffled_b = SharedSemanticTree.build(
            self.hidden[0, 100:124],
            self.cache.indices,
            leaf_size=4,
            topology_mode="shuffled",
            random_seed=19,
        )

        def signature(tree):
            return [
                (node.start, node.end, node.left, node.right)
                for node in tree.nodes
            ]

        self.assertEqual(signature(shuffled_a), signature(shuffled_b))
        self.assertNotEqual(signature(semantic), signature(shuffled_a))

    def test_layer_statistics_bound_every_node(self) -> None:
        tree = SharedSemanticTree.build(
            self.hidden[0, 100:124], self.cache.indices, leaf_size=4
        )
        stats = LayerRegionStatistics.build(self.cache.keys, tree)
        queries = torch.randn(5, 3)
        for node_id, node in enumerate(tree.nodes):
            block = self.cache.keys[0, node.start : node.end]
            for query in queries:
                exact = float((block @ query).max())
                upper = float(query @ stats.centroids[0, node_id])
                upper += float(torch.linalg.vector_norm(query) * stats.radii[0, node_id])
                self.assertLessEqual(exact, upper + 1e-5)

    def test_shared_scheduler_uses_one_tree_and_no_hnsw(self) -> None:
        scheduler = SharedHiddenTopicKVScheduler(
            leaf_size=4,
            max_region_size=8,
            scan_fraction=0.5,
            fallback_fraction=0.0,
        )
        scheduler.set_prefill_hidden_states(self.hidden)
        scheduler.prepare_offload(self.cache.indices)
        scheduler.register_layer_keys(0, self.cache.keys, self.cache.indices)
        queries = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        ranked = scheduler.rank_candidates_per_query(
            layer_idx=0,
            kv_head_idx=0,
            queries=queries,
            top_k=8,
            cpu_cache=self.cache,
            indexer=self.index,
        )
        self.assertEqual([len(items) for items in ranked], [8, 8])
        self.assertTrue(all(len(set(items)) == 8 for items in ranked))
        self.assertEqual(self.index.calls, 0)
        self.assertFalse(scheduler.requires_global_index)
        stats = scheduler.get_stats()
        self.assertEqual(stats["semantic_tree_builds"], 1)
        self.assertEqual(stats["layer_region_stat_builds"], 1)
        self.assertEqual(stats["route_calls"], 2)
        self.assertEqual(stats["scanned_token_refs"], 24)

    def test_shared_scheduler_can_use_optional_global_fallback(self) -> None:
        scheduler = SharedHiddenTopicKVScheduler(
            leaf_size=4,
            max_region_size=8,
            scan_fraction=0.5,
            fallback_fraction=0.25,
        )
        scheduler.set_prefill_hidden_states(self.hidden)
        scheduler.prepare_offload(self.cache.indices)
        scheduler.register_layer_keys(0, self.cache.keys, self.cache.indices)
        ranked = scheduler.rank_candidates_per_query(
            layer_idx=0,
            kv_head_idx=0,
            queries=torch.tensor([[1.0, 0.0, 0.0]]),
            top_k=8,
            cpu_cache=self.cache,
            indexer=self.index,
        )
        self.assertEqual(len(ranked[0]), 8)
        self.assertEqual(self.index.calls, 1)
        self.assertTrue(scheduler.requires_global_index)

    def test_four_ablation_paths_share_exact_candidate_and_scan_budgets(self) -> None:
        paths = {
            "semantic": ("semantic", "key_bound", 0.0),
            "shuffled": ("shuffled", "key_bound", 0.0),
            "fixed": ("fixed", "key_bound", 0.0),
            "uniform": ("fixed", "uniform", 0.0),
            "fusion": ("fixed", "semantic_fusion", 0.0),
            "radius": ("fixed", "radius_calibrated", 0.5),
            "semantic_bound": ("fixed", "semantic_bound", 0.5),
            "semantic_centered_bound": (
                "fixed", "semantic_centered_bound", 0.5
            ),
            "lexical_centered_bound": (
                "fixed", "lexical_centered_bound", 0.5
            ),
            "lexical_bonus_bound": ("fixed", "lexical_bonus_bound", 0.5),
        }
        for name, (topology_mode, routing_mode, radius_penalty) in paths.items():
            with self.subTest(path=name):
                index = FakeGlobalIndex()
                scheduler = SharedHiddenTopicKVScheduler(
                    leaf_size=4,
                    max_region_size=8,
                    scan_fraction=0.5,
                    fallback_fraction=0.0,
                    topology_mode=topology_mode,
                    routing_mode=routing_mode,
                    semantic_fusion_weight=(
                        0.5
                        if routing_mode
                        in {
                            "semantic_fusion",
                            "semantic_centered_bound",
                            "lexical_centered_bound",
                            "lexical_bonus_bound",
                        }
                        else 0.0
                    ),
                    radius_penalty=radius_penalty,
                    token_to_segment={100 + i: i // 4 for i in range(24)},
                    random_seed=19,
                )
                scheduler.update_active_segments(0, [(1, 0.8), (3, 0.4)])
                scheduler.set_prefill_hidden_states(self.hidden)
                scheduler.prepare_offload(self.cache.indices)
                scheduler.register_layer_keys(0, self.cache.keys, self.cache.indices)
                ranked = scheduler.rank_candidates_per_query(
                    layer_idx=0,
                    kv_head_idx=0,
                    queries=self.queries,
                    top_k=8,
                    cpu_cache=self.cache,
                    indexer=index,
                )
                self.assertEqual([len(items) for items in ranked], [8, 8])
                self.assertTrue(all(len(set(items)) == 8 for items in ranked))
                self.assertEqual(index.calls, 0)
                stats = scheduler.get_stats()
                self.assertEqual(stats["scanned_token_refs"], 24)
                self.assertEqual(stats["candidate_refs"], 16)
                self.assertEqual(stats["fallback_candidate_refs"], 0)
                self.assertEqual(stats["topology_mode"], topology_mode)
                self.assertEqual(stats["routing_mode"], routing_mode)

    def test_lexical_topic_scores_project_to_tree_nodes_and_oracle(self) -> None:
        scheduler = SharedHiddenTopicKVScheduler(
            leaf_size=4,
            max_region_size=8,
            scan_fraction=0.5,
            topology_mode="fixed",
            routing_mode="lexical_centered_bound",
            semantic_fusion_weight=0.25,
            radius_penalty=0.5,
            token_to_segment={100 + i: i // 4 for i in range(24)},
            oracle_audit_k=2,
            oracle_audit_kv_heads=1,
        )
        scheduler.set_prefill_hidden_states(self.hidden)
        scheduler.prepare_offload(self.cache.indices)
        scheduler.register_layer_keys(0, self.cache.keys, self.cache.indices)
        scheduler.update_active_segments(
            0, [(segment_id, 1.0) for segment_id in range(6)]
        )
        tree = scheduler._trees[0]
        node_scores = scheduler._lexical_node_scores(tree)
        self.assertEqual(node_scores.shape, (len(tree.nodes),))
        self.assertTrue(torch.all(node_scores == 1.0))
        self.assertEqual(len(scheduler.current_topic_scores()), 6)
        scheduler.rank_candidates_per_query(
            layer_idx=0,
            kv_head_idx=0,
            queries=self.queries,
            top_k=8,
            cpu_cache=self.cache,
            indexer=FakeGlobalIndex(),
        )
        stats = scheduler.get_stats()
        self.assertEqual(stats["lexical_topic_updates"], 1)
        self.assertEqual(stats["oracle_topic_segment_coverage"], 1.0)

    def test_lexical_topic_scores_propagate_bottom_up_to_root(self) -> None:
        scheduler = SharedHiddenTopicKVScheduler(
            leaf_size=2,
            topology_mode="fixed",
            routing_mode="lexical_centered_bound",
            token_to_segment={100 + i: i // 2 for i in range(8)},
        )
        scheduler.set_prefill_hidden_states(self.hidden)
        scheduler.prepare_offload(self.cache.indices[:8])
        scheduler.update_active_segments(0, [(0, 1.0)])
        tree = scheduler._trees[0]
        scores = scheduler._lexical_node_scores(tree)
        self.assertEqual(float(scores[tree.leaf_ids[0]]), 1.0)
        self.assertEqual(float(scores[tree.root_id]), 1.0)

    def test_semantic_query_decay_controls_static_latest_and_ema(self) -> None:
        new_hidden = torch.zeros(1, 1, 12)
        new_hidden[0, 0, 0] = 1.0
        queries = []
        for decay in (1.0, 0.0, 0.5):
            scheduler = SharedHiddenTopicKVScheduler(
                leaf_size=4,
                semantic_query_decay=decay,
            )
            scheduler.set_prefill_hidden_states(self.hidden)
            scheduler.prepare_offload(self.cache.indices)
            initial = scheduler._semantic_queries[0].clone()
            scheduler.set_decode_hidden_state(new_hidden)
            updated = scheduler._semantic_queries[0]
            if decay == 1.0:
                expected = initial
            elif decay == 0.0:
                expected = new_hidden[0, 0]
            else:
                expected = initial * decay + new_hidden[0, 0] * (1.0 - decay)
                expected = expected / torch.linalg.vector_norm(expected)
            self.assertTrue(torch.allclose(updated, expected, atol=1e-6))
            queries.append(updated)
        self.assertFalse(torch.allclose(queries[0], queries[1]))

    def test_semantic_query_window_uses_prompt_tail_mean(self) -> None:
        scheduler = SharedHiddenTopicKVScheduler(
            leaf_size=4,
            semantic_query_window=4,
        )
        scheduler.set_prefill_hidden_states(self.hidden)
        scheduler.prepare_offload(self.cache.indices)
        expected = self.hidden[0, -4:].float().mean(dim=0)
        expected = expected / torch.linalg.vector_norm(expected)
        self.assertTrue(
            torch.allclose(scheduler._semantic_queries[0], expected, atol=1e-6)
        )

    def test_zero_weight_semantic_fusion_matches_key_bound_routing(self) -> None:
        outputs = []
        for routing_mode in ("key_bound", "semantic_fusion"):
            scheduler = SharedHiddenTopicKVScheduler(
                leaf_size=4,
                max_region_size=8,
                scan_fraction=0.5,
                topology_mode="fixed",
                routing_mode=routing_mode,
                semantic_fusion_weight=0.0,
            )
            scheduler.set_prefill_hidden_states(self.hidden)
            scheduler.prepare_offload(self.cache.indices)
            scheduler.register_layer_keys(0, self.cache.keys, self.cache.indices)
            outputs.append(
                scheduler.rank_candidates_per_query(
                    layer_idx=0,
                    kv_head_idx=0,
                    queries=self.queries,
                    top_k=8,
                    cpu_cache=self.cache,
                    indexer=self.index,
                )
            )
        self.assertEqual(outputs[0], outputs[1])

    def test_exact_mips_oracle_audit_reports_candidate_recall(self) -> None:
        scheduler = SharedHiddenTopicKVScheduler(
            leaf_size=4,
            max_region_size=8,
            scan_fraction=0.5,
            topology_mode="fixed",
            routing_mode="key_bound",
            oracle_audit_k=4,
            oracle_audit_kv_heads=1,
        )
        scheduler.set_prefill_hidden_states(self.hidden)
        scheduler.prepare_offload(self.cache.indices)
        scheduler.register_layer_keys(0, self.cache.keys, self.cache.indices)
        scheduler.rank_candidates_per_query(
            layer_idx=0,
            kv_head_idx=0,
            queries=self.queries,
            top_k=8,
            cpu_cache=self.cache,
            indexer=self.index,
        )
        stats = scheduler.get_stats()
        self.assertEqual(stats["oracle_candidate_total"], 8)
        self.assertGreaterEqual(stats["oracle_candidate_hits"], 0)
        self.assertLessEqual(stats["oracle_candidate_hits"], 8)
        self.assertIsNotNone(stats["oracle_candidate_recall"])

    def test_uniform_scan_positions_are_unique_and_deterministic(self) -> None:
        first = SharedHiddenTopicKVScheduler._uniform_scan_positions(24, 12)
        second = SharedHiddenTopicKVScheduler._uniform_scan_positions(24, 12)
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(first.numel(), 12)
        self.assertEqual(len(set(first.tolist())), 12)
        self.assertEqual((int(first.min()), int(first.max())), (0, 23))


if __name__ == "__main__":
    unittest.main()

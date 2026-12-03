from __future__ import annotations

import heapq
import math
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class TopicTreeNode:
    start: int
    end: int
    centroid: torch.Tensor
    radius: float
    positions: torch.Tensor
    left: "TopicTreeNode | None" = None
    right: "TopicTreeNode | None" = None
    node_id: int = -1

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


@dataclass
class TopicTree:
    keys: torch.Tensor
    token_indices: torch.Tensor
    root: TopicTreeNode
    leaves: list[TopicTreeNode]
    coarse_nodes: list[TopicTreeNode]
    leaf_size: int
    leaf_centroids: torch.Tensor
    leaf_radii: torch.Tensor
    coarse_centroids: torch.Tensor
    coarse_radii: torch.Tensor

    @staticmethod
    def _merge(left: TopicTreeNode, right: TopicTreeNode, node_id: int) -> TopicTreeNode:
        left_count = int(left.positions.numel())
        right_count = int(right.positions.numel())
        total = left_count + right_count
        centroid = (
            left.centroid * left_count + right.centroid * right_count
        ) / max(total, 1)
        left_radius = left.radius + float(torch.linalg.vector_norm(left.centroid - centroid))
        right_radius = right.radius + float(torch.linalg.vector_norm(right.centroid - centroid))
        return TopicTreeNode(
            start=left.start,
            end=right.end,
            centroid=centroid,
            radius=max(left_radius, right_radius),
            positions=torch.cat((left.positions, right.positions)),
            left=left,
            right=right,
            node_id=node_id,
        )

    @classmethod
    def build(
        cls,
        keys: torch.Tensor,
        token_indices: torch.Tensor,
        leaf_size: int,
    ) -> "TopicTree":
        if keys.ndim != 2 or token_indices.ndim != 1:
            raise ValueError("keys and token_indices must have shapes [N, D] and [N]")
        if keys.size(0) != token_indices.numel() or keys.size(0) == 0:
            raise ValueError("keys and token_indices must contain the same non-zero N")
        if leaf_size <= 0:
            raise ValueError("leaf_size must be positive")

        keys = keys.detach().to(device="cpu", dtype=torch.float32).contiguous()
        token_indices = token_indices.detach().to(device="cpu", dtype=torch.long).contiguous()
        leaves: list[TopicTreeNode] = []
        next_node_id = 0
        for start in range(0, keys.size(0), leaf_size):
            end = min(start + leaf_size, keys.size(0))
            positions = torch.arange(start, end, dtype=torch.long)
            block = keys[start:end]
            centroid = block.mean(dim=0)
            radius = float(torch.linalg.vector_norm(block - centroid, dim=1).max())
            leaves.append(
                TopicTreeNode(
                    start=start,
                    end=end,
                    centroid=centroid,
                    radius=radius,
                    positions=positions,
                    node_id=next_node_id,
                )
            )
            next_node_id += 1

        # Greedily merge the most similar adjacent regions. The linked-list/heap
        # implementation keeps construction O(L log L) for L micro-blocks.
        nodes: dict[int, TopicTreeNode] = {node.node_id: node for node in leaves}
        previous: dict[int, int | None] = {}
        following: dict[int, int | None] = {}
        active = {node.node_id for node in leaves}
        for idx, node in enumerate(leaves):
            previous[node.node_id] = leaves[idx - 1].node_id if idx else None
            following[node.node_id] = leaves[idx + 1].node_id if idx + 1 < len(leaves) else None

        def merge_cost(left_id: int, right_id: int) -> float:
            left = nodes[left_id].centroid
            right = nodes[right_id].centroid
            denom = float(torch.linalg.vector_norm(left) * torch.linalg.vector_norm(right))
            cosine = float(torch.dot(left, right)) / max(denom, 1e-12)
            return 1.0 - cosine

        queue: list[tuple[float, int, int]] = []
        for left, right in zip(leaves, leaves[1:]):
            heapq.heappush(queue, (merge_cost(left.node_id, right.node_id), left.node_id, right.node_id))

        while len(active) > 1:
            while queue:
                _, left_id, right_id = heapq.heappop(queue)
                if (
                    left_id in active
                    and right_id in active
                    and following.get(left_id) == right_id
                ):
                    break
            else:
                raise RuntimeError("topic tree lost adjacency while merging")

            merged = cls._merge(nodes[left_id], nodes[right_id], next_node_id)
            nodes[next_node_id] = merged
            left_neighbor = previous[left_id]
            right_neighbor = following[right_id]
            active.remove(left_id)
            active.remove(right_id)
            active.add(next_node_id)
            previous[next_node_id] = left_neighbor
            following[next_node_id] = right_neighbor
            if left_neighbor is not None:
                following[left_neighbor] = next_node_id
                heapq.heappush(
                    queue,
                    (merge_cost(left_neighbor, next_node_id), left_neighbor, next_node_id),
                )
            if right_neighbor is not None:
                previous[right_neighbor] = next_node_id
                heapq.heappush(
                    queue,
                    (merge_cost(next_node_id, right_neighbor), next_node_id, right_neighbor),
                )
            next_node_id += 1

        root = nodes[next(iter(active))]
        coarse_nodes: list[TopicTreeNode] = []

        def collect_coarse(node: TopicTreeNode) -> None:
            if node.is_leaf or node.positions.numel() <= 4 * leaf_size:
                coarse_nodes.append(node)
                return
            assert node.left is not None and node.right is not None
            collect_coarse(node.left)
            collect_coarse(node.right)

        collect_coarse(root)
        return cls(
            keys=keys,
            token_indices=token_indices,
            root=root,
            leaves=leaves,
            coarse_nodes=coarse_nodes,
            leaf_size=leaf_size,
            leaf_centroids=torch.stack([node.centroid for node in leaves]),
            leaf_radii=torch.tensor([node.radius for node in leaves]),
            coarse_centroids=torch.stack(
                [node.centroid for node in coarse_nodes]
            ),
            coarse_radii=torch.tensor([node.radius for node in coarse_nodes]),
        )

    @staticmethod
    def upper_bound(node: TopicTreeNode, query: torch.Tensor) -> float:
        query = query.float()
        return float(torch.dot(query, node.centroid)) + float(
            torch.linalg.vector_norm(query)
        ) * node.radius

    def route_positions(self, query: torch.Tensor, scan_budget: int) -> torch.Tensor:
        return self.route_positions_batch(query.float().unsqueeze(0), scan_budget)[0]

    def route_positions_batch(
        self, queries: torch.Tensor, scan_budget: int
    ) -> torch.Tensor:
        """Route a GQA query group with batched coarse and leaf upper bounds."""
        if queries.ndim != 2:
            raise ValueError("queries must have shape [Q, D]")
        scan_budget = min(max(int(scan_budget), 1), self.keys.size(0))
        queries = queries.float()
        query_norms = torch.linalg.vector_norm(queries, dim=1, keepdim=True)
        leaf_upper_bounds = (
            queries @ self.leaf_centroids.T
            + query_norms * self.leaf_radii.unsqueeze(0)
        )
        coarse_upper_bounds = (
            queries @ self.coarse_centroids.T
            + query_norms * self.coarse_radii.unsqueeze(0)
        )
        required_leaves = min(
            len(self.leaves), math.ceil(scan_budget / self.leaf_size)
        )
        coarse_k = min(
            len(self.coarse_nodes),
            max(1, math.ceil(scan_budget / (4 * self.leaf_size))),
        )
        coarse_order = torch.topk(
            coarse_upper_bounds,
            k=coarse_k,
            dim=1,
            largest=True,
            sorted=True,
        ).indices
        global_leaf_order = torch.argsort(
            leaf_upper_bounds, dim=1, descending=True, stable=True
        )

        routed: list[torch.Tensor] = []
        for query_idx in range(queries.size(0)):
            candidate_leaf_ids: list[int] = []
            for coarse_idx in coarse_order[query_idx].tolist():
                node = self.coarse_nodes[coarse_idx]
                first_leaf = node.start // self.leaf_size
                last_leaf = math.ceil(node.end / self.leaf_size)
                candidate_leaf_ids.extend(range(first_leaf, last_leaf))
            candidate_leaf_ids = list(dict.fromkeys(candidate_leaf_ids))
            if len(candidate_leaf_ids) < required_leaves:
                existing = set(candidate_leaf_ids)
                candidate_leaf_ids.extend(
                    leaf_idx
                    for leaf_idx in global_leaf_order[query_idx].tolist()
                    if leaf_idx not in existing
                )
            candidate_tensor = torch.tensor(candidate_leaf_ids, dtype=torch.long)
            candidate_scores = leaf_upper_bounds[query_idx, candidate_tensor]
            selected_local = torch.topk(
                candidate_scores,
                k=required_leaves,
                largest=True,
                sorted=True,
            ).indices
            selected_leaf_ids = candidate_tensor[selected_local].tolist()
            positions = torch.cat(
                [self.leaves[leaf_idx].positions for leaf_idx in selected_leaf_ids]
            )[:scan_budget]
            routed.append(positions)
        return torch.stack(routed)


@dataclass
class StandaloneTopicKVScheduler:
    """Independent topic-tree candidate generator with a global HNSW fallback."""

    leaf_size: int = 64
    scan_fraction: float = 0.25
    fallback_fraction: float = 0.25
    topic_source: str = "hierarchical_key_regions"
    _trees: dict[tuple[int, int, int], TopicTree] = field(default_factory=dict, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _stats: dict[str, float] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if self.leaf_size <= 0:
            raise ValueError("leaf_size must be positive")
        if not 0.0 < self.scan_fraction <= 1.0:
            raise ValueError("scan_fraction must be in (0, 1]")
        if not 0.0 <= self.fallback_fraction <= 1.0:
            raise ValueError("fallback_fraction must be in [0, 1]")
        self._stats = {
            "tree_builds": 0,
            "tree_build_seconds": 0.0,
            "batched_route_batches": 0,
            "route_calls": 0,
            "coarse_regions_scored": 0,
            "leaf_regions_scored": 0,
            "scanned_token_refs": 0,
            "candidate_refs": 0,
            "fallback_candidate_refs": 0,
            "min_candidates": 0,
            "max_candidates": 0,
        }

    def _tree(self, layer_idx: int, kv_head_idx: int, batch_idx: int, cpu_cache: Any) -> TopicTree:
        cache_key = (batch_idx, layer_idx, kv_head_idx)
        with self._lock:
            existing = self._trees.get(cache_key)
        if existing is not None:
            return existing
        keys, _, token_indices = cpu_cache.get(layer_idx, batch_idx)
        started = time.perf_counter()
        built = TopicTree.build(keys[kv_head_idx], token_indices, self.leaf_size)
        elapsed = time.perf_counter() - started
        with self._lock:
            tree = self._trees.setdefault(cache_key, built)
            if tree is built:
                self._stats["tree_builds"] += 1
                self._stats["tree_build_seconds"] += elapsed
        return tree

    def rank_candidates_per_query(
        self,
        *,
        layer_idx: int,
        kv_head_idx: int,
        queries: torch.Tensor,
        top_k: int,
        cpu_cache: Any,
        indexer: Any,
        batch_idx: int = 0,
    ) -> list[list[int]]:
        if top_k <= 0:
            return [[] for _ in range(queries.size(0))]
        tree = self._tree(layer_idx, kv_head_idx, batch_idx, cpu_cache)
        candidate_budget = min(int(top_k), tree.keys.size(0))
        fallback_k = min(
            candidate_budget,
            int(round(candidate_budget * self.fallback_fraction)),
        )
        if self.fallback_fraction >= 1.0:
            return indexer.search_ranked_per_query(
                layer_idx=layer_idx,
                head_idx=kv_head_idx,
                queries=queries,
                top_k=candidate_budget,
                batch_idx=batch_idx,
            )

        fallback_ranked = (
            indexer.search_ranked_per_query(
                layer_idx=layer_idx,
                head_idx=kv_head_idx,
                queries=queries,
                top_k=fallback_k,
                batch_idx=batch_idx,
            )
            if fallback_k > 0
            else [[] for _ in range(queries.size(0))]
        )
        scan_budget = max(
            candidate_budget - fallback_k,
            int(math.ceil(tree.keys.size(0) * self.scan_fraction)),
        )
        queries = queries.float()
        routed_positions_batch = tree.route_positions_batch(queries, scan_budget)
        routed_keys = tree.keys[routed_positions_batch]
        routed_scores_batch = torch.einsum(
            "qsd,qd->qs", routed_keys, queries
        )
        topic_k = min(candidate_budget, routed_positions_batch.size(1))
        if topic_k > 0:
            topic_local = torch.topk(
                routed_scores_batch,
                k=topic_k,
                dim=1,
                largest=True,
                sorted=True,
            ).indices
            topic_positions_batch = torch.gather(
                routed_positions_batch, 1, topic_local
            )
            topic_tokens_batch = tree.token_indices[topic_positions_batch]
        else:
            topic_tokens_batch = torch.empty(
                (queries.size(0), 0), dtype=torch.long
            )

        ranked_results: list[list[int]] = []
        for query_idx, (query, fallback) in enumerate(
            zip(queries, fallback_ranked)
        ):
            routed_positions = routed_positions_batch[query_idx]
            # Keep enough topic candidates to refill slots that overlap with the
            # fallback. The exact-reranked union is still capped at C below.
            topic_tokens = topic_tokens_batch[query_idx].tolist()
            pool = list(dict.fromkeys(int(token) for token in topic_tokens + list(fallback)))
            if pool:
                pool_tensor = torch.tensor(pool, dtype=torch.long)
                positions = torch.searchsorted(tree.token_indices, pool_tensor)
                valid = positions < tree.token_indices.numel()
                valid &= tree.token_indices[
                    positions.clamp(max=tree.token_indices.numel() - 1)
                ] == pool_tensor
                positions = positions[valid]
                pool = pool_tensor[valid].tolist()
                scores = tree.keys[positions] @ query
                order = torch.argsort(scores, descending=True, stable=True).tolist()
                ranked = [pool[idx] for idx in order[:candidate_budget]]
            else:
                ranked = []
            ranked_results.append(ranked)
            with self._lock:
                if query_idx == 0:
                    self._stats["batched_route_batches"] += 1
                    self._stats["coarse_regions_scored"] += (
                        queries.size(0) * len(tree.coarse_nodes)
                    )
                    self._stats["leaf_regions_scored"] += (
                        queries.size(0) * len(tree.leaves)
                    )
                self._stats["route_calls"] += 1
                self._stats["scanned_token_refs"] += int(routed_positions.numel())
                self._stats["candidate_refs"] += len(ranked)
                self._stats["fallback_candidate_refs"] += len(fallback)
                previous = int(self._stats["route_calls"]) - 1
                if previous == 0:
                    self._stats["min_candidates"] = len(ranked)
                else:
                    self._stats["min_candidates"] = min(
                        self._stats["min_candidates"], len(ranked)
                    )
                self._stats["max_candidates"] = max(
                    self._stats["max_candidates"], len(ranked)
                )
        return ranked_results

    @staticmethod
    def select_per_query_head(
        ranked_candidates: list[int], *, budget: int, **_: Any
    ) -> list[int]:
        return ranked_candidates[:budget]

    def current_topic_scores(self) -> list[tuple[int, float]]:
        return []

    def update_active_segments(self, *_: Any, **__: Any) -> None:
        return None

    def get_stats(self) -> dict[str, float]:
        with self._lock:
            return dict(self._stats)


@dataclass(frozen=True)
class SemanticRegionNode:
    start: int
    end: int
    left: int | None
    right: int | None

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


@dataclass
class SharedSemanticTree:
    """One prompt-level region topology built from shared prefill states."""

    token_indices: torch.Tensor
    nodes: list[SemanticRegionNode]
    root_id: int
    leaf_ids: list[int]
    leaf_size: int
    semantic_prototypes: torch.Tensor

    @classmethod
    def build(
        cls,
        hidden_states: torch.Tensor,
        token_indices: torch.Tensor,
        leaf_size: int,
        length_penalty: float = 0.05,
        topology_mode: str = "semantic",
        random_seed: int = 20260728,
    ) -> "SharedSemanticTree":
        if hidden_states.ndim != 2 or token_indices.ndim != 1:
            raise ValueError(
                "hidden_states and token_indices must have shapes [N, D] and [N]"
            )
        if hidden_states.size(0) != token_indices.numel() or hidden_states.size(0) == 0:
            raise ValueError("hidden_states and token_indices must contain the same non-zero N")
        if leaf_size <= 0:
            raise ValueError("leaf_size must be positive")
        if length_penalty < 0:
            raise ValueError("length_penalty must be non-negative")
        if topology_mode not in {"semantic", "shuffled", "fixed"}:
            raise ValueError(f"unsupported topology_mode: {topology_mode}")

        hidden_states = hidden_states.detach().to(
            device="cpu", dtype=torch.float32
        ).contiguous()
        token_indices = token_indices.detach().to(
            device="cpu", dtype=torch.long
        ).contiguous()
        if token_indices.numel() > 1 and not bool(
            torch.all(token_indices[1:] > token_indices[:-1])
        ):
            raise ValueError("token_indices must be strictly increasing")

        nodes: list[SemanticRegionNode] = []
        means: dict[int, torch.Tensor] = {}
        semantic_vectors: dict[int, torch.Tensor] = {}
        counts: dict[int, int] = {}
        leaf_ids: list[int] = []
        for start in range(0, hidden_states.size(0), leaf_size):
            end = min(start + leaf_size, hidden_states.size(0))
            mean = hidden_states[start:end].mean(dim=0)
            semantic_vector = mean / torch.linalg.vector_norm(mean).clamp_min(1e-12)
            node_id = len(nodes)
            nodes.append(SemanticRegionNode(start, end, None, None))
            means[node_id] = mean
            semantic_vectors[node_id] = semantic_vector
            counts[node_id] = end - start
            leaf_ids.append(node_id)

        def finalize(root_id: int) -> "SharedSemanticTree":
            prototypes = []
            for node in nodes:
                prototype = hidden_states[node.start : node.end].mean(dim=0)
                prototypes.append(
                    prototype
                    / torch.linalg.vector_norm(prototype).clamp_min(1e-12)
                )
            return cls(
                token_indices=token_indices,
                nodes=nodes,
                root_id=root_id,
                leaf_ids=leaf_ids,
                leaf_size=leaf_size,
                semantic_prototypes=torch.stack(prototypes),
            )

        if topology_mode == "fixed":
            level = leaf_ids[:]
            while len(level) > 1:
                next_level: list[int] = []
                for offset in range(0, len(level), 2):
                    if offset + 1 == len(level):
                        next_level.append(level[offset])
                        continue
                    left_id = level[offset]
                    right_id = level[offset + 1]
                    left = nodes[left_id]
                    right = nodes[right_id]
                    node_id = len(nodes)
                    nodes.append(
                        SemanticRegionNode(
                            start=left.start,
                            end=right.end,
                            left=left_id,
                            right=right_id,
                        )
                    )
                    next_level.append(node_id)
                level = next_level
            return finalize(level[0])

        if topology_mode == "shuffled":
            shuffled_means = [means[node_id] for node_id in leaf_ids]
            random.Random(random_seed).shuffle(shuffled_means)
            for node_id, mean in zip(leaf_ids, shuffled_means):
                means[node_id] = mean
                semantic_vectors[node_id] = mean / torch.linalg.vector_norm(
                    mean
                ).clamp_min(1e-12)

        previous: dict[int, int | None] = {}
        following: dict[int, int | None] = {}
        active = set(leaf_ids)
        for offset, node_id in enumerate(leaf_ids):
            previous[node_id] = leaf_ids[offset - 1] if offset else None
            following[node_id] = (
                leaf_ids[offset + 1] if offset + 1 < len(leaf_ids) else None
            )

        def merge_cost(left_id: int, right_id: int) -> float:
            cosine = float(
                torch.dot(semantic_vectors[left_id], semantic_vectors[right_id])
            )
            imbalance = abs(
                math.log((counts[left_id] + 1e-12) / (counts[right_id] + 1e-12))
            )
            # A min-heap over negative merge score chooses the most similar pair.
            return -(cosine - length_penalty * imbalance)

        queue: list[tuple[float, int, int]] = []
        for left_id, right_id in zip(leaf_ids, leaf_ids[1:]):
            heapq.heappush(queue, (merge_cost(left_id, right_id), left_id, right_id))

        while len(active) > 1:
            while queue:
                _, left_id, right_id = heapq.heappop(queue)
                if (
                    left_id in active
                    and right_id in active
                    and following.get(left_id) == right_id
                ):
                    break
            else:
                raise RuntimeError("semantic tree lost adjacency while merging")

            left_node = nodes[left_id]
            right_node = nodes[right_id]
            node_id = len(nodes)
            nodes.append(
                SemanticRegionNode(
                    start=left_node.start,
                    end=right_node.end,
                    left=left_id,
                    right=right_id,
                )
            )
            total = counts[left_id] + counts[right_id]
            mean = (
                means[left_id] * counts[left_id]
                + means[right_id] * counts[right_id]
            ) / total
            means[node_id] = mean
            semantic_vectors[node_id] = mean / torch.linalg.vector_norm(
                mean
            ).clamp_min(1e-12)
            counts[node_id] = total

            left_neighbor = previous[left_id]
            right_neighbor = following[right_id]
            active.remove(left_id)
            active.remove(right_id)
            active.add(node_id)
            previous[node_id] = left_neighbor
            following[node_id] = right_neighbor
            if left_neighbor is not None:
                following[left_neighbor] = node_id
                heapq.heappush(
                    queue,
                    (merge_cost(left_neighbor, node_id), left_neighbor, node_id),
                )
            if right_neighbor is not None:
                previous[right_neighbor] = node_id
                heapq.heappush(
                    queue,
                    (merge_cost(node_id, right_neighbor), node_id, right_neighbor),
                )

        return finalize(next(iter(active)))


@dataclass
class LayerRegionStatistics:
    centroids: torch.Tensor
    radii: torch.Tensor

    @classmethod
    def build(
        cls, keys: torch.Tensor, tree: SharedSemanticTree
    ) -> "LayerRegionStatistics":
        if keys.ndim != 3 or keys.size(1) != tree.token_indices.numel():
            raise ValueError("keys must have shape [H, N, D] aligned with the topic tree")
        keys = keys.detach().to(device="cpu", dtype=torch.float32)
        num_heads, _, head_dim = keys.shape
        num_nodes = len(tree.nodes)
        centroids = torch.empty((num_heads, num_nodes, head_dim), dtype=torch.float32)
        radii = torch.empty((num_heads, num_nodes), dtype=torch.float32)

        for leaf_id in tree.leaf_ids:
            node = tree.nodes[leaf_id]
            block = keys[:, node.start : node.end, :]
            centroid = block.mean(dim=1)
            centroids[:, leaf_id, :] = centroid
            radii[:, leaf_id] = torch.linalg.vector_norm(
                block - centroid.unsqueeze(1), dim=2
            ).amax(dim=1)

        # Children are created before parents, so creation order is bottom-up.
        for node_id in range(len(tree.nodes)):
            node = tree.nodes[node_id]
            if node.is_leaf:
                continue
            assert node.left is not None and node.right is not None
            left = tree.nodes[node.left]
            right = tree.nodes[node.right]
            left_count = left.end - left.start
            right_count = right.end - right.start
            total = left_count + right_count
            centroid = (
                centroids[:, node.left, :] * left_count
                + centroids[:, node.right, :] * right_count
            ) / total
            centroids[:, node_id, :] = centroid
            left_radius = radii[:, node.left] + torch.linalg.vector_norm(
                centroids[:, node.left, :] - centroid, dim=1
            )
            right_radius = radii[:, node.right] + torch.linalg.vector_norm(
                centroids[:, node.right, :] - centroid, dim=1
            )
            radii[:, node_id] = torch.maximum(left_radius, right_radius)
        return cls(centroids=centroids, radii=radii)

    def route_positions_batch(
        self,
        tree: SharedSemanticTree,
        head_idx: int,
        queries: torch.Tensor,
        scan_budget: int,
        max_region_size: int,
        semantic_scores: torch.Tensor | None = None,
        semantic_weight: float = 0.0,
        radius_penalty: float = 0.0,
        semantic_radius_modulation: bool = False,
        centered_semantic_radius: bool = False,
        positive_semantic_radius: bool = False,
    ) -> list[torch.Tensor]:
        if queries.ndim != 2:
            raise ValueError("queries must have shape [Q, D]")
        scan_budget = min(max(int(scan_budget), 1), tree.token_indices.numel())
        queries = queries.float()
        centroids = self.centroids[head_idx]
        radii = self.radii[head_idx]
        query_norms = torch.linalg.vector_norm(queries, dim=1, keepdim=True)
        upper_bounds = queries @ centroids.T
        upper_bounds += query_norms * radii.unsqueeze(0)
        route_scores = upper_bounds
        if (
            semantic_radius_modulation
            or centered_semantic_radius
            or positive_semantic_radius
        ):
            if semantic_scores is None:
                raise ValueError("semantic radius modulation requires semantic scores")
            if semantic_scores.ndim == 1:
                semantic_scores = semantic_scores.unsqueeze(0).expand(
                    queries.size(0), -1
                )
            semantic_min = semantic_scores.amin(dim=1, keepdim=True)
            semantic_range = (
                semantic_scores.amax(dim=1, keepdim=True) - semantic_min
            ).clamp_min(1e-6)
            semantic_unit = (semantic_scores - semantic_min) / semantic_range
            radius_component = query_norms * radii.unsqueeze(0)
            if centered_semantic_radius:
                route_scores = (
                    upper_bounds
                    - radius_penalty * radius_component
                    + semantic_weight * (semantic_unit - 0.5) * radius_component
                )
            elif positive_semantic_radius:
                route_scores = (
                    upper_bounds
                    - radius_penalty * radius_component
                    + semantic_weight * semantic_unit * radius_component
                )
            else:
                route_scores = upper_bounds - (
                    radius_penalty * (1.0 - semantic_unit) * radius_component
                )
        elif radius_penalty > 0.0:
            route_scores = upper_bounds - (
                radius_penalty * query_norms * radii.unsqueeze(0)
            )
        elif semantic_scores is not None and semantic_weight > 0.0:
            if semantic_scores.ndim == 1:
                semantic_scores = semantic_scores.unsqueeze(0).expand(
                    queries.size(0), -1
                )
            if semantic_scores.shape != upper_bounds.shape:
                raise ValueError(
                    "semantic_scores must have shape [Q, num_tree_nodes]"
                )
            key_scale = upper_bounds.std(dim=1, keepdim=True).clamp_min(1e-6)
            semantic_scale = semantic_scores.std(
                dim=1, keepdim=True
            ).clamp_min(1e-6)
            standardized_key = (
                upper_bounds - upper_bounds.mean(dim=1, keepdim=True)
            ) / key_scale
            standardized_semantic = (
                semantic_scores - semantic_scores.mean(dim=1, keepdim=True)
            ) / semantic_scale
            route_scores = standardized_key + semantic_weight * standardized_semantic

        routed: list[torch.Tensor] = []
        for query_idx in range(queries.size(0)):
            queue = [(-float(route_scores[query_idx, tree.root_id]), tree.root_id)]
            selected: list[torch.Tensor] = []
            remaining = scan_budget
            while queue and remaining > 0:
                _, node_id = heapq.heappop(queue)
                node = tree.nodes[node_id]
                size = node.end - node.start
                if size <= max_region_size and size <= remaining:
                    selected.append(torch.arange(node.start, node.end, dtype=torch.long))
                    remaining -= size
                    continue
                if node.is_leaf:
                    take = min(size, remaining)
                    selected.append(torch.arange(node.start, node.start + take, dtype=torch.long))
                    remaining -= take
                    continue
                assert node.left is not None and node.right is not None
                heapq.heappush(
                    queue,
                    (-float(route_scores[query_idx, node.left]), node.left),
                )
                heapq.heappush(
                    queue,
                    (-float(route_scores[query_idx, node.right]), node.right),
                )
            routed.append(torch.cat(selected) if selected else torch.empty(0, dtype=torch.long))
        return routed

    def route_flat_pages_batch(
        self,
        tree: SharedSemanticTree,
        head_idx: int,
        queries: torch.Tensor,
        scan_budget: int,
        semantic_scores: torch.Tensor | None = None,
        semantic_weight: float = 0.0,
        radius_penalty: float = 0.0,
    ) -> list[torch.Tensor]:
        """Select fixed pages by their independent MIPS upper bounds.

        Unlike ``route_positions_batch``, this scores every page and never
        traverses internal nodes. Pages are the contiguous leaves supplied by
        ``tree``; the binary nodes exist only to reuse the region-statistics
        representation and are ignored by this route.
        """
        if queries.ndim != 2:
            raise ValueError("queries must have shape [Q, D]")
        scan_budget = min(max(int(scan_budget), 1), tree.token_indices.numel())
        queries = queries.float()
        page_ids = tree.leaf_ids
        centroids = self.centroids[head_idx, page_ids]
        radii = self.radii[head_idx, page_ids]
        query_norms = torch.linalg.vector_norm(queries, dim=1, keepdim=True)
        page_scores = queries @ centroids.T + query_norms * radii.unsqueeze(0)
        if radius_penalty > 0.0:
            page_scores -= radius_penalty * query_norms * radii.unsqueeze(0)
        if semantic_scores is not None and semantic_weight > 0.0:
            if semantic_scores.ndim == 1:
                semantic_scores = semantic_scores.unsqueeze(0).expand(
                    queries.size(0), -1
                )
            if semantic_scores.shape[1] == len(tree.nodes):
                semantic_scores = semantic_scores[:, page_ids]
            if semantic_scores.shape != page_scores.shape:
                raise ValueError("semantic_scores must align with flat pages")
            semantic_min = semantic_scores.amin(dim=1, keepdim=True)
            semantic_range = (
                semantic_scores.amax(dim=1, keepdim=True) - semantic_min
            ).clamp_min(1e-6)
            semantic_unit = (semantic_scores - semantic_min) / semantic_range
            radius_component = query_norms * radii.unsqueeze(0)
            page_scores += semantic_weight * (semantic_unit - 0.5) * radius_component

        routed: list[torch.Tensor] = []
        for query_idx in range(queries.size(0)):
            order = torch.argsort(
                page_scores[query_idx], descending=True, stable=True
            ).tolist()
            selected: list[torch.Tensor] = []
            remaining = scan_budget
            for page_offset in order:
                if remaining <= 0:
                    break
                node = tree.nodes[page_ids[page_offset]]
                take = min(node.end - node.start, remaining)
                selected.append(torch.arange(node.start, node.start + take))
                remaining -= take
            routed.append(
                torch.cat(selected) if selected else torch.empty(0, dtype=torch.long)
            )
        return routed


@dataclass
class SharedHiddenTopicKVScheduler:
    """Prompt-level semantic topology with layer/head-specific MIPS routing."""

    leaf_size: int = 64
    max_region_size: int = 256
    scan_fraction: float = 0.25
    fallback_fraction: float = 0.0
    length_penalty: float = 0.05
    topology_mode: str = "semantic"
    routing_mode: str = "key_bound"
    semantic_fusion_weight: float = 0.0
    semantic_query_decay: float = 0.8
    semantic_query_window: int = 1
    radius_penalty: float = 0.0
    token_to_segment: dict[int, int] | None = None
    oracle_audit_k: int = 0
    oracle_audit_kv_heads: int = 0
    random_seed: int = 20260728
    topic_source: str = "shared_prefill_hidden_states"
    _prefill_hidden: dict[int, torch.Tensor] = field(default_factory=dict, init=False)
    _trees: dict[int, SharedSemanticTree] = field(default_factory=dict, init=False)
    _layer_stats: dict[tuple[int, int], LayerRegionStatistics] = field(
        default_factory=dict, init=False
    )
    _semantic_queries: dict[int, torch.Tensor] = field(default_factory=dict, init=False)
    _active_topic_scores: dict[int, float] = field(default_factory=dict, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _stats: dict[str, float] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if self.leaf_size <= 0 or self.max_region_size <= 0:
            raise ValueError("leaf_size and max_region_size must be positive")
        if not 0.0 < self.scan_fraction <= 1.0:
            raise ValueError("scan_fraction must be in (0, 1]")
        if not 0.0 <= self.fallback_fraction <= 1.0:
            raise ValueError("fallback_fraction must be in [0, 1]")
        if self.topology_mode not in {"semantic", "shuffled", "fixed"}:
            raise ValueError(f"unsupported topology_mode: {self.topology_mode}")
        if self.routing_mode not in {
            "key_bound",
            "uniform",
            "semantic_fusion",
            "radius_calibrated",
            "semantic_bound",
            "semantic_centered_bound",
            "lexical_centered_bound",
            "lexical_bonus_bound",
            "flat_page",
        }:
            raise ValueError(f"unsupported routing_mode: {self.routing_mode}")
        if self.semantic_fusion_weight < 0.0:
            raise ValueError("semantic_fusion_weight must be non-negative")
        if not 0.0 <= self.semantic_query_decay <= 1.0:
            raise ValueError("semantic_query_decay must be in [0, 1]")
        if self.semantic_query_window <= 0:
            raise ValueError("semantic_query_window must be positive")
        if self.radius_penalty < 0.0:
            raise ValueError("radius_penalty must be non-negative")
        if self.oracle_audit_k < 0 or self.oracle_audit_kv_heads < 0:
            raise ValueError("oracle audit sizes must be non-negative")
        self.topic_source = (
            f"shared_{self.topology_mode}_{self.routing_mode}"
        )
        self._stats = {
            "prefill_hidden_transfers": 0,
            "prefill_hidden_bytes": 0,
            "semantic_tree_builds": 0,
            "semantic_tree_build_seconds": 0.0,
            "layer_region_stat_builds": 0,
            "layer_region_stat_build_seconds": 0.0,
            "route_calls": 0,
            "regions_scored": 0,
            "scanned_token_refs": 0,
            "candidate_refs": 0,
            "fallback_candidate_refs": 0,
            "semantic_query_updates": 0,
            "semantic_fusion_route_calls": 0,
            "local_score_seconds": 0.0,
            "candidate_rerank_seconds": 0.0,
            "oracle_candidate_hits": 0,
            "oracle_candidate_total": 0,
            "oracle_topic_segment_hits": 0,
            "oracle_topic_segment_total": 0,
            "lexical_topic_updates": 0,
            "lexical_topic_nonempty_updates": 0,
            "lexical_topic_active_segments_sum": 0,
            "min_candidates": 0,
            "max_candidates": 0,
        }

    @property
    def requires_global_index(self) -> bool:
        return self.fallback_fraction > 0.0

    @staticmethod
    def _uniform_scan_positions(
        num_tokens: int, scan_budget: int
    ) -> torch.Tensor:
        if num_tokens <= 0:
            return torch.empty(0, dtype=torch.long)
        scan_budget = min(max(int(scan_budget), 1), num_tokens)
        return torch.linspace(
            0,
            num_tokens - 1,
            steps=scan_budget,
            dtype=torch.float64,
        ).round().long()

    def set_prefill_hidden_states(
        self, hidden_states: torch.Tensor, batch_idx: int = 0
    ) -> None:
        if hidden_states.ndim != 3 or hidden_states.size(0) != 1:
            raise ValueError("prefill hidden states must have shape [1, N, D]")
        copied = hidden_states[0].detach().to(device="cpu").contiguous()
        with self._lock:
            self._prefill_hidden[batch_idx] = copied
            self._stats["prefill_hidden_transfers"] += 1
            self._stats["prefill_hidden_bytes"] += copied.numel() * copied.element_size()

    def prepare_offload(
        self, token_indices: torch.Tensor, batch_idx: int = 0
    ) -> None:
        with self._lock:
            hidden = self._prefill_hidden.pop(batch_idx, None)
        if hidden is None:
            raise RuntimeError("shared TopicKV requires prefill hidden states before offload")
        token_indices = token_indices.detach().to(device="cpu", dtype=torch.long)
        if token_indices.numel() == 0 or int(token_indices.max()) >= hidden.size(0):
            raise ValueError("offload token indices are not aligned with prefill hidden states")
        started = time.perf_counter()
        tree = SharedSemanticTree.build(
            hidden[token_indices],
            token_indices,
            leaf_size=self.leaf_size,
            length_penalty=self.length_penalty,
            topology_mode=self.topology_mode,
            random_seed=self.random_seed,
        )
        elapsed = time.perf_counter() - started
        with self._lock:
            self._trees[batch_idx] = tree
            window = min(self.semantic_query_window, hidden.size(0))
            initial_query = hidden[-window:].float().mean(dim=0)
            self._semantic_queries[batch_idx] = initial_query / torch.linalg.vector_norm(
                initial_query
            ).clamp_min(1e-12)
            self._stats["semantic_tree_builds"] += 1
            self._stats["semantic_tree_build_seconds"] += elapsed

    def set_decode_hidden_state(
        self, hidden_states: torch.Tensor, batch_idx: int = 0
    ) -> None:
        if hidden_states.ndim != 3 or hidden_states.size(0) != 1:
            raise ValueError("decode hidden state must have shape [1, N, D]")
        copied = hidden_states[0, -1].detach().to(
            device="cpu", dtype=torch.float32
        )
        copied = copied / torch.linalg.vector_norm(copied).clamp_min(1e-12)
        with self._lock:
            current = self._semantic_queries.get(batch_idx)
            if current is None:
                updated = copied
            elif self.semantic_query_decay >= 1.0:
                updated = current
            elif self.semantic_query_decay <= 0.0:
                updated = copied
            else:
                updated = (
                    current * self.semantic_query_decay
                    + copied * (1.0 - self.semantic_query_decay)
                )
                updated = updated / torch.linalg.vector_norm(updated).clamp_min(1e-12)
            self._semantic_queries[batch_idx] = updated
            self._stats["semantic_query_updates"] += 1

    def register_layer_keys(
        self,
        layer_idx: int,
        keys: torch.Tensor,
        token_indices: torch.Tensor,
        batch_idx: int = 0,
    ) -> None:
        tree = self._trees.get(batch_idx)
        if tree is None:
            raise RuntimeError("semantic tree must be prepared before layer key statistics")
        if not torch.equal(tree.token_indices, token_indices.cpu().long()):
            raise ValueError("layer token indices do not match the shared semantic tree")
        started = time.perf_counter()
        stats = LayerRegionStatistics.build(keys, tree)
        elapsed = time.perf_counter() - started
        with self._lock:
            self._layer_stats[(batch_idx, layer_idx)] = stats
            self._stats["layer_region_stat_builds"] += 1
            self._stats["layer_region_stat_build_seconds"] += elapsed

    def _lexical_node_scores(self, tree: SharedSemanticTree) -> torch.Tensor:
        mapping = self.token_to_segment or {}
        with self._lock:
            active = dict(self._active_topic_scores)
        scores = torch.zeros(len(tree.nodes), dtype=torch.float32)
        for leaf_id in tree.leaf_ids:
            node = tree.nodes[leaf_id]
            scores[leaf_id] = max(
                (
                    active.get(mapping.get(int(token_idx), -1), 0.0)
                    for token_idx in tree.token_indices[node.start : node.end]
                ),
                default=0.0,
            )
        # Children are created before parents, so creation order is bottom-up.
        for node_id in range(len(tree.nodes)):
            node = tree.nodes[node_id]
            if node.is_leaf:
                continue
            assert node.left is not None and node.right is not None
            scores[node_id] = max(scores[node.left], scores[node.right])
        return scores

    def rank_candidates_per_query(
        self,
        *,
        layer_idx: int,
        kv_head_idx: int,
        queries: torch.Tensor,
        top_k: int,
        cpu_cache: Any,
        indexer: Any,
        batch_idx: int = 0,
    ) -> list[list[int]]:
        if top_k <= 0:
            return [[] for _ in range(queries.size(0))]
        tree = self._trees.get(batch_idx)
        layer_stats = self._layer_stats.get((batch_idx, layer_idx))
        if tree is None or layer_stats is None:
            raise RuntimeError("shared TopicKV index is incomplete")
        keys, _, token_indices = cpu_cache.get(layer_idx, batch_idx)
        candidate_budget = min(int(top_k), token_indices.numel())
        fallback_k = min(
            candidate_budget,
            int(round(candidate_budget * self.fallback_fraction)),
        )
        topic_k = candidate_budget - fallback_k
        scan_budget = min(
            token_indices.numel(),
            max(topic_k, int(math.ceil(token_indices.numel() * self.scan_fraction))),
        )
        queries = queries.float()
        flat_page_count = 0
        if self.routing_mode == "uniform":
            uniform_positions = self._uniform_scan_positions(
                token_indices.numel(), scan_budget
            )
            routed = [uniform_positions.clone() for _ in range(queries.size(0))]
        elif self.routing_mode == "flat_page":
            semantic_query = self._semantic_queries.get(batch_idx)
            if semantic_query is None:
                raise RuntimeError("flat-page semantic scoring requires a semantic query")
            semantic_scores = tree.semantic_prototypes @ semantic_query
            routed = layer_stats.route_flat_pages_batch(
                tree,
                kv_head_idx,
                queries,
                scan_budget,
                semantic_scores=semantic_scores,
                semantic_weight=self.semantic_fusion_weight,
                radius_penalty=self.radius_penalty,
            )
            flat_page_count = len(tree.leaf_ids)
        else:
            semantic_scores = None
            if self.routing_mode in {
                "semantic_fusion",
                "semantic_bound",
                "semantic_centered_bound",
            }:
                semantic_query = self._semantic_queries.get(batch_idx)
                if semantic_query is None:
                    raise RuntimeError("semantic fusion requires a semantic query")
                semantic_scores = tree.semantic_prototypes @ semantic_query
            elif self.routing_mode in {
                "lexical_centered_bound",
                "lexical_bonus_bound",
            }:
                semantic_scores = self._lexical_node_scores(tree)
            routed = layer_stats.route_positions_batch(
                tree,
                kv_head_idx,
                queries,
                scan_budget,
                self.max_region_size,
                semantic_scores=semantic_scores,
                semantic_weight=(
                    self.semantic_fusion_weight
                    if self.routing_mode in {
                        "semantic_fusion",
                        "semantic_centered_bound",
                        "lexical_centered_bound",
                        "lexical_bonus_bound",
                    }
                    else 0.0
                ),
                radius_penalty=self.radius_penalty,
                semantic_radius_modulation=(
                    self.routing_mode == "semantic_bound"
                ),
                centered_semantic_radius=(
                    self.routing_mode
                    in {"semantic_centered_bound", "lexical_centered_bound"}
                ),
                positive_semantic_radius=(
                    self.routing_mode == "lexical_bonus_bound"
                ),
            )
        fallback_ranked = (
            indexer.search_ranked_per_query(
                layer_idx=layer_idx,
                head_idx=kv_head_idx,
                queries=queries,
                top_k=fallback_k,
                batch_idx=batch_idx,
            )
            if fallback_k > 0
            else [[] for _ in range(queries.size(0))]
        )

        results: list[list[int]] = []
        head_keys = keys[kv_head_idx]
        for query_idx, positions in enumerate(routed):
            local_started = time.perf_counter()
            local_scores = head_keys[positions].float() @ queries[query_idx]
            local_take = min(candidate_budget, positions.numel())
            if local_take > 0:
                local_order = torch.topk(
                    local_scores, k=local_take, largest=True, sorted=True
                ).indices
                local_tokens_ranked = token_indices[positions[local_order]].tolist()
            else:
                local_tokens_ranked = []
            local_seconds = time.perf_counter() - local_started
            rerank_started = time.perf_counter()
            pool = list(
                dict.fromkeys(
                    int(token)
                    for token in local_tokens_ranked[:topic_k]
                    + fallback_ranked[query_idx]
                )
            )
            if len(pool) < candidate_budget:
                present = set(pool)
                pool.extend(
                    int(token)
                    for token in local_tokens_ranked[topic_k:]
                    if int(token) not in present
                )
                pool = pool[:candidate_budget]
            if pool:
                pool_tensor = torch.tensor(pool, dtype=torch.long)
                pool_positions = torch.searchsorted(token_indices, pool_tensor)
                exact_scores = head_keys[pool_positions].float() @ queries[query_idx]
                order = torch.argsort(
                    exact_scores, descending=True, stable=True
                ).tolist()
                ranked = [pool[offset] for offset in order[:candidate_budget]]
            else:
                ranked = []
            rerank_seconds = time.perf_counter() - rerank_started
            results.append(ranked)
            with self._lock:
                self._stats["local_score_seconds"] += local_seconds
                self._stats["candidate_rerank_seconds"] += rerank_seconds
                previous = int(self._stats["route_calls"])
                self._stats["route_calls"] += 1
                self._stats["regions_scored"] += (
                    flat_page_count if self.routing_mode == "flat_page"
                    else len(tree.nodes)
                )
                self._stats["scanned_token_refs"] += positions.numel()
                self._stats["candidate_refs"] += len(ranked)
                self._stats["fallback_candidate_refs"] += len(
                    fallback_ranked[query_idx]
                )
                if self.routing_mode in {
                    "semantic_fusion",
                    "semantic_bound",
                    "semantic_centered_bound",
                    "lexical_centered_bound",
                    "lexical_bonus_bound",
                }:
                    self._stats["semantic_fusion_route_calls"] += 1
                if previous == 0:
                    self._stats["min_candidates"] = len(ranked)
                else:
                    self._stats["min_candidates"] = min(
                        self._stats["min_candidates"], len(ranked)
                    )
                self._stats["max_candidates"] = max(
                    self._stats["max_candidates"], len(ranked)
                )

        if (
            self.oracle_audit_k > 0
            and kv_head_idx < self.oracle_audit_kv_heads
            and results
        ):
            oracle_k = min(self.oracle_audit_k, token_indices.numel())
            exact_scores = queries @ head_keys.float().T
            oracle_positions = torch.topk(
                exact_scores,
                k=oracle_k,
                dim=1,
                largest=True,
                sorted=False,
            ).indices
            oracle_tokens = token_indices[oracle_positions]
            hits = sum(
                len(set(ranked).intersection(tokens.tolist()))
                for ranked, tokens in zip(results, oracle_tokens)
            )
            mapping = self.token_to_segment or {}
            with self._lock:
                active_segments = set(self._active_topic_scores)
            topic_hits = sum(
                mapping.get(int(token)) in active_segments
                for tokens in oracle_tokens
                for token in tokens.tolist()
            )
            with self._lock:
                self._stats["oracle_candidate_hits"] += hits
                self._stats["oracle_candidate_total"] += (
                    queries.size(0) * oracle_k
                )
                self._stats["oracle_topic_segment_hits"] += topic_hits
                self._stats["oracle_topic_segment_total"] += (
                    queries.size(0) * oracle_k
                )
        return results

    @staticmethod
    def select_per_query_head(
        ranked_candidates: list[int], *, budget: int, **_: Any
    ) -> list[int]:
        return ranked_candidates[:budget]

    def current_topic_scores(self) -> list[tuple[int, float]]:
        with self._lock:
            return sorted(
                self._active_topic_scores.items(),
                key=lambda item: (-item[1], item[0]),
            )

    def update_active_segments(
        self, decode_step: int, topic_scores: list[tuple[int, float]]
    ) -> None:
        del decode_step
        active = {
            int(segment_id): float(score)
            for segment_id, score in topic_scores
            if float(score) > 0.0
        }
        with self._lock:
            self._active_topic_scores = active
            self._stats["lexical_topic_updates"] += 1
            self._stats["lexical_topic_nonempty_updates"] += bool(active)
            self._stats["lexical_topic_active_segments_sum"] += len(active)

    def clear(self, batch_idx: int | None = None) -> None:
        with self._lock:
            if batch_idx is None:
                self._prefill_hidden.clear()
                self._trees.clear()
                self._layer_stats.clear()
                self._semantic_queries.clear()
                self._active_topic_scores.clear()
                return
            self._prefill_hidden.pop(batch_idx, None)
            self._trees.pop(batch_idx, None)
            self._semantic_queries.pop(batch_idx, None)
            # Active lexical scores are currently prompt-global (LongBench
            # execution is batch=1). Clear them with the prompt state so a
            # subsequent prompt cannot inherit stale topic evidence.
            self._active_topic_scores.clear()
            for key in [key for key in self._layer_stats if key[0] == batch_idx]:
                del self._layer_stats[key]

    def get_stats(self) -> dict[str, float]:
        with self._lock:
            stats = dict(self._stats)
            stats["fallback_fraction"] = self.fallback_fraction
            stats["topic_candidate_fraction"] = 1.0 - self.fallback_fraction
            stats["semantic_tree_instances"] = len(self._trees)
            stats["layer_region_stat_instances"] = len(self._layer_stats)
            stats["topology_mode"] = self.topology_mode
            stats["routing_mode"] = self.routing_mode
            stats["semantic_fusion_weight"] = self.semantic_fusion_weight
            stats["semantic_query_decay"] = self.semantic_query_decay
            stats["semantic_query_window"] = self.semantic_query_window
            stats["radius_penalty"] = self.radius_penalty
            stats["oracle_audit_k"] = self.oracle_audit_k
            stats["oracle_audit_kv_heads"] = self.oracle_audit_kv_heads
            oracle_total = int(stats["oracle_candidate_total"])
            stats["oracle_candidate_recall"] = (
                stats["oracle_candidate_hits"] / oracle_total
                if oracle_total > 0
                else None
            )
            topic_total = int(stats["oracle_topic_segment_total"])
            stats["oracle_topic_segment_coverage"] = (
                stats["oracle_topic_segment_hits"] / topic_total
                if topic_total > 0
                else None
            )
            return stats


@dataclass
class NaiveRandomKVScheduler:
    """Uniform random retrieval over all offloaded KV rows."""

    seed: int = 20260728
    topic_source: str = "naive_random"
    _calls: dict[tuple[int, int, int], int] = field(default_factory=dict, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    @property
    def requires_global_index(self) -> bool:
        return False

    def rank_candidates_per_query(
        self,
        *,
        layer_idx: int,
        kv_head_idx: int,
        queries: torch.Tensor,
        top_k: int,
        cpu_cache: Any,
        batch_idx: int = 0,
        **_: Any,
    ) -> list[list[int]]:
        _, _, token_indices = cpu_cache.get(layer_idx, batch_idx)
        count = min(max(int(top_k), 0), token_indices.numel())
        call_key = (batch_idx, layer_idx, kv_head_idx)
        with self._lock:
            call_number = self._calls.get(call_key, 0)
            self._calls[call_key] = call_number + 1
        results: list[list[int]] = []
        for query_idx in range(queries.size(0)):
            query_seed = (
                self.seed
                + batch_idx * 1_000_003
                + layer_idx * 10_007
                + kv_head_idx * 101
                + call_number * 17
                + query_idx
            )
            positions = random.Random(query_seed).sample(
                range(token_indices.numel()), count
            )
            positions = torch.tensor(positions, dtype=torch.long)
            results.append(token_indices[positions].tolist())
        return results

    @staticmethod
    def select_per_query_head(
        ranked_candidates: list[int], *, budget: int, **_: Any
    ) -> list[int]:
        return ranked_candidates[:budget]

    def current_topic_scores(self) -> list[tuple[int, float]]:
        return []

    def update_active_segments(self, *_: Any, **__: Any) -> None:
        return None

    def get_stats(self) -> dict[str, float]:
        with self._lock:
            return {"random_candidate_calls": float(sum(self._calls.values()))}


@dataclass
class NaiveOffloadKVScheduler(NaiveRandomKVScheduler):
    """Exact all-CPU-KV attention baseline for naive offloading.

    Unlike ``naive_random`` this path does not perform sparse selection.  The
    retriever recognizes ``returns_all_tokens`` and materializes every
    offloaded row for each KV head, matching the paper baseline semantics.
    """

    topic_source: str = "naive_offload"

    @property
    def requires_global_index(self) -> bool:
        return False

    @property
    def returns_all_tokens(self) -> bool:
        return True

    def rank_candidates_per_query(
        self,
        *,
        layer_idx: int,
        kv_head_idx: int,
        queries: torch.Tensor,
        top_k: int,
        cpu_cache: Any,
        batch_idx: int = 0,
        **_: Any,
    ) -> list[list[int]]:
        query_count = queries.size(0)
        del kv_head_idx, top_k
        _, _, token_indices = cpu_cache.get(layer_idx, batch_idx)
        all_tokens = token_indices.tolist()
        return [list(all_tokens) for _ in range(query_count)]


@dataclass
class MagicPIGKVScheduler:
    """Deterministic SimHash/LSH reimplementation for external comparison.

    The published MagicPIG interface is expressed as ``(L, K)`` hash tables and
    hash bits.  This class implements the candidate-generation part with random
    hyperplane SimHash.  Candidates from matching buckets are score-reranked by
    :class:`KVRetriever`, so the final per-query budget remains unchanged.
    It is intentionally labelled a reimplementation and must not be reported as
    official MagicPIG code.
    """

    num_tables: int = 8
    hash_bits: int = 90
    seed: int = 20260729
    topic_source: str = "magicpig_simhash_reimplementation"
    _tables: dict[tuple[int, int, int], list[torch.Tensor]] = field(
        default_factory=dict, init=False, repr=False
    )
    _planes: dict[tuple[int, int, int], list[torch.Tensor]] = field(
        default_factory=dict, init=False, repr=False
    )
    _fallback_calls: int = field(default=0, init=False)
    _supplemented_refs: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.num_tables <= 0 or self.hash_bits <= 0:
            raise ValueError("num_tables and hash_bits must be positive")

    @property
    def requires_global_index(self) -> bool:
        return False

    def _build(
        self, layer_idx: int, kv_head_idx: int, cpu_cache: Any, batch_idx: int
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        key = (batch_idx, layer_idx, kv_head_idx)
        cached = self._tables.get(key)
        if cached is not None:
            keys, _, token_indices = cpu_cache.get(layer_idx, batch_idx)
            return cached, torch.stack(self._planes[key]), token_indices
        keys, _, token_indices = cpu_cache.get(layer_idx, batch_idx)
        # Match the reference accuracy path: hash centered offloaded keys and
        # normalized query directions, while retaining original keys for the
        # final inner-product rerank.
        vectors = keys[kv_head_idx].float().contiguous()
        vectors = vectors - vectors.mean(dim=0, keepdim=True)
        dim = int(vectors.shape[-1])
        generator = torch.Generator(device="cpu")
        generator.manual_seed(
            self.seed + batch_idx * 1_000_003 + layer_idx * 10_007 + kv_head_idx * 101
        )
        planes = [
            torch.randn((self.hash_bits, dim), generator=generator, dtype=torch.float32)
            for _ in range(self.num_tables)
        ]
        tables: list[torch.Tensor] = []
        # Pack hash bits into signed-safe int64 chunks.  This preserves exact
        # equality semantics while avoiding Python loops over every key/bit.
        chunk_width = 60
        weights = torch.tensor(
            [1 << bit for bit in range(chunk_width)], dtype=torch.int64
        )
        for plane in planes:
            signs = (vectors @ plane.T) >= 0
            chunks = []
            for start in range(0, self.hash_bits, chunk_width):
                width = min(chunk_width, self.hash_bits - start)
                chunks.append(
                    (signs[:, start : start + width].to(torch.int64)
                     * weights[:width]).sum(dim=1)
                )
            tables.append(torch.stack(chunks, dim=1).contiguous())
        self._tables[key] = tables
        self._planes[key] = planes
        return tables, torch.stack(planes), token_indices

    def rank_candidates_per_query(
        self,
        *,
        layer_idx: int,
        kv_head_idx: int,
        queries: torch.Tensor,
        top_k: int,
        cpu_cache: Any,
        batch_idx: int = 0,
        **_: Any,
    ) -> list[list[int]]:
        tables, planes, token_indices = self._build(
            layer_idx, kv_head_idx, cpu_cache, batch_idx
        )
        keys = cpu_cache.get(layer_idx, batch_idx)[0][kv_head_idx].float()
        chunk_width = 60
        weights = torch.tensor(
            [1 << bit for bit in range(chunk_width)], dtype=torch.int64
        )
        results: list[list[int]] = []
        for query in queries.float():
            query = query / torch.linalg.vector_norm(query).clamp_min(1e-12)
            # The official MagicPIG LSH primitive keeps positions that collide
            # in more than one table (see the reference implementation's
            # ``sum(dim=1) > 1`` rule), rather than taking a union of every
            # single-table collision.
            collision_counts = torch.zeros(
                token_indices.numel(), dtype=torch.int16
            )
            qsigns = torch.matmul(planes, query) >= 0
            for table_idx, table in enumerate(tables):
                qchunks = []
                for start in range(0, self.hash_bits, chunk_width):
                    width = min(chunk_width, self.hash_bits - start)
                    qchunks.append(
                        (qsigns[table_idx, start : start + width].to(torch.int64)
                         * weights[:width]).sum()
                    )
                qcode = torch.stack(qchunks)
                collision_counts += table.eq(qcode).all(dim=1).to(torch.int16)
            positions_tensor = torch.nonzero(collision_counts > 1, as_tuple=False).flatten()
            positions: set[int] = set(positions_tensor.tolist())
            required = min(max(int(top_k), 0), token_indices.numel())
            if len(positions) < required:
                # Empty exact buckets are expected for long hash codes.  Use a
                # deterministic probe so the baseline always returns the same
                # number of candidate references as the other schedulers.
                self._fallback_calls += 1
                generator = torch.Generator(device="cpu")
                generator.manual_seed(self.seed + self._fallback_calls)
                supplement = torch.randperm(
                    token_indices.numel(), generator=generator
                ).tolist()
                missing = max(0, required - len(positions))
                positions.update(supplement[:missing])
                self._supplemented_refs += missing
            position_tensor = torch.tensor(sorted(positions), dtype=torch.long)
            if position_tensor.numel() > top_k:
                scores = keys[position_tensor] @ query
                order = torch.topk(scores, k=top_k, largest=True, sorted=True).indices
                position_tensor = position_tensor[order]
            results.append(token_indices[position_tensor].tolist())
        return results

    @staticmethod
    def select_per_query_head(
        ranked_candidates: list[int], *, budget: int, **_: Any
    ) -> list[int]:
        return ranked_candidates[:budget]

    def current_topic_scores(self) -> list[tuple[int, float]]:
        return []

    def update_active_segments(self, *_: Any, **__: Any) -> None:
        return None

    def get_stats(self) -> dict[str, float]:
        return {
            "magicpig_num_tables": float(self.num_tables),
            "magicpig_hash_bits": float(self.hash_bits),
            "magicpig_empty_bucket_fallbacks": float(self._fallback_calls),
            "magicpig_supplemented_refs": float(self._supplemented_refs),
        }

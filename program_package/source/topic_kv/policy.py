from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from typing import Any, Literal

SchedulerName = Literal[
    "original",
    "random",
    "recent",
    "topic_boost",
    "topic_quota",
    "protected_original",
    "protected_ranked",
    "protected_recent",
    "hybrid_topic",
    "hybrid_topic_recency",
    "hybrid_topic_rr",
    "hybrid_topic_rr_ranked",
    "hybrid_topic_rr_guarded",
    "hybrid_topic_quota_ranked",
    "hybrid_topic_score_ranked",
    "hybrid_topic_residual_ranked",
    "topic_only_ranked",
    "topic_segment_first_ranked",
    "topic_coverage_ranked",
    "topic_contiguous_ranked",
    "topic_score_fusion_ranked",
    "topic_confidence_gated_ranked",
    "topic_chain_ranked",
    "hybrid_query_key_centroid_ranked",
    "hybrid_query_key_multi_prototype_ranked",
    "hybrid_current_candidate_topic_ranked",
    "hybrid_current_head_consensus_topic_ranked",
    "hybrid_segment_count_gated_current_candidate_ranked",
    "hybrid_retrieval_vote_ema_ranked",
    "topic_adaptive_boundary",
    "topic_multiscale_pyramid",
    "topic_dynamic_candidate_graph",
    "topic_query_facet",
    "topic_entity_graph",
    "topic_attention_oracle",
    "topic_contrastive_residual",
    "topic_head_expert",
    "topic_cross_layer_posterior",
    "topic_state_transition",
]


ADVANCED_PER_QUERY_STRATEGIES = {
    "topic_adaptive_boundary",
    "topic_multiscale_pyramid",
    "topic_dynamic_candidate_graph",
    "topic_query_facet",
    "topic_entity_graph",
    "topic_attention_oracle",
    "topic_contrastive_residual",
    "topic_head_expert",
    "topic_cross_layer_posterior",
    "topic_state_transition",
}


@dataclass
class TopicWorkingSetPolicy:
    """Select retrieved token indices using a topic working-set prior."""

    token_to_segment: dict[int, int]
    strategy: SchedulerName = "original"
    max_tokens: int | None = None
    topic_quota_fraction: float = 0.75
    topic_top_m: int = 8
    topic_vote_decay: float = 0.8
    topic_prototypes_per_segment: int = 4
    topic_min_segments: int = 20
    topic_protected_fraction: float = 1.0
    topic_fusion_weight: float = 8.0
    topic_confidence_margin: float = 0.15
    segment_texts: dict[int, str] = field(default_factory=dict)
    query_text: str = ""
    advanced_topic_weight: float = 0.5
    advanced_topic_scales: tuple[int, ...] = (32, 128, 512)
    seed: int = 13
    active_scores: dict[int, float] = field(default_factory=dict)
    decode_step: int = -1
    topic_source: str = "text"
    _segment_centroids: dict[tuple[int, int], tuple[list[int], Any]] = field(
        default_factory=dict, init=False, repr=False
    )
    _segment_prototypes: dict[tuple[int, int], tuple[list[int], list[Any]]] = field(
        default_factory=dict, init=False, repr=False
    )
    _pending_votes: dict[int, float] = field(default_factory=dict, init=False)
    _vote_ema: dict[int, float] = field(default_factory=dict, init=False)
    _advanced_layer_data: dict[int, tuple[Any, Any, dict[int, int]]] = field(
        default_factory=dict, init=False, repr=False
    )
    _advanced_centroids: dict[tuple[int, int, int], tuple[list[int], Any]] = field(
        default_factory=dict, init=False, repr=False
    )
    _adaptive_topics: dict[tuple[int, int], tuple[dict[int, int], list[int], Any]] = field(
        default_factory=dict, init=False, repr=False
    )
    _cross_layer_posteriors: dict[tuple[int, int], dict[int, float]] = field(
        default_factory=dict, init=False, repr=False
    )
    _state_queries: dict[tuple[int, int], Any] = field(
        default_factory=dict, init=False, repr=False
    )
    _state_posteriors: dict[tuple[int, int], dict[int, float]] = field(
        default_factory=dict, init=False, repr=False
    )
    _scale_mappings: dict[int, dict[int, int]] = field(
        default_factory=dict, init=False, repr=False
    )
    _facet_cache: list[set[str]] | None = field(default=None, init=False, repr=False)
    _segment_terms_cache: dict[int, set[str]] | None = field(
        default=None, init=False, repr=False
    )
    _entity_scores_cache: dict[int, float] | None = field(
        default=None, init=False, repr=False
    )
    _topic_positions_cache: dict[int, tuple[list[int], list[Any]]] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        if self.topic_top_m < 0:
            raise ValueError("topic_top_m must be non-negative")
        if not 0.0 <= self.topic_vote_decay <= 1.0:
            raise ValueError("topic_vote_decay must be between 0 and 1")
        if self.topic_prototypes_per_segment <= 0:
            raise ValueError("topic_prototypes_per_segment must be positive")
        if self.topic_min_segments <= 0:
            raise ValueError("topic_min_segments must be positive")
        if not 0.0 <= self.topic_protected_fraction <= 1.0:
            raise ValueError("topic_protected_fraction must be between 0 and 1")
        if self.topic_fusion_weight < 0.0:
            raise ValueError("topic_fusion_weight must be non-negative")
        if self.topic_confidence_margin < 0.0:
            raise ValueError("topic_confidence_margin must be non-negative")
        if not 0.0 <= self.advanced_topic_weight <= 1.0:
            raise ValueError("advanced_topic_weight must be between 0 and 1")
        if not self.advanced_topic_scales or any(
            scale <= 0 for scale in self.advanced_topic_scales
        ):
            raise ValueError("advanced_topic_scales must contain positive values")

    def update_active_segments(
        self, decode_step: int, topic_scores: list[tuple[int, float]]
    ) -> None:
        self.decode_step = decode_step
        if self.strategy == "hybrid_retrieval_vote_ema_ranked" and self._pending_votes:
            peak = max(self._pending_votes.values(), default=0.0)
            normalized = {
                segment_id: score / peak
                for segment_id, score in self._pending_votes.items()
                if peak > 0.0
            }
            segment_ids = set(self._vote_ema) | set(normalized)
            self._vote_ema = {
                segment_id: (
                    self.topic_vote_decay * self._vote_ema.get(segment_id, 0.0)
                    + (1.0 - self.topic_vote_decay)
                    * normalized.get(segment_id, 0.0)
                )
                for segment_id in segment_ids
            }
            ranked = sorted(
                self._vote_ema.items(), key=lambda item: (-item[1], item[0])
            )[: max(0, self.topic_top_m)]
            self.active_scores = dict(ranked)
            self._pending_votes.clear()
            self.topic_source = "retrieval_vote_ema"
            return
        self.active_scores = {
            int(segment_id): float(score) for segment_id, score in topic_scores
        }
        self.topic_source = "text_warm_start"

    def observe_query(
        self,
        layer_idx: int,
        query_splits: list[Any],
        cpu_cache: Any,
        batch_idx: int = 0,
    ) -> None:
        """Update layer-local topic scores from current queries and key centroids."""
        if self.strategy in ADVANCED_PER_QUERY_STRATEGIES:
            keys, _, token_indices = cpu_cache.get(layer_idx, batch_idx)
            self._advanced_layer_data[layer_idx] = (
                keys,
                token_indices,
                {
                    int(token_idx): position
                    for position, token_idx in enumerate(token_indices.tolist())
                },
            )
            return
        if self.strategy not in {
            "hybrid_query_key_centroid_ranked",
            "hybrid_query_key_multi_prototype_ranked",
        }:
            return
        import torch

        if self.strategy == "hybrid_query_key_multi_prototype_ranked":
            self._observe_query_multi_prototype(
                layer_idx, query_splits, cpu_cache, batch_idx
            )
            return

        cache_key = (batch_idx, layer_idx)
        cached = self._segment_centroids.get(cache_key)
        if cached is None:
            keys, _, token_indices = cpu_cache.get(layer_idx, batch_idx)
            positions_by_segment: dict[int, list[int]] = {}
            for position, token_idx in enumerate(token_indices.tolist()):
                segment_id = self.token_to_segment.get(int(token_idx))
                if segment_id is not None:
                    positions_by_segment.setdefault(segment_id, []).append(position)
            segment_ids = sorted(positions_by_segment)
            centroids: list[Any] = []
            keys_float = keys.float()
            for segment_id in segment_ids:
                positions = torch.tensor(
                    positions_by_segment[segment_id], dtype=torch.long
                )
                centroid = keys_float.index_select(1, positions).mean(dim=1)
                centroid = torch.nn.functional.normalize(centroid, dim=-1)
                centroids.append(centroid)
            if not centroids:
                return
            # [kv_heads, segments, head_dim]
            cached = (segment_ids, torch.stack(centroids, dim=1))
            self._segment_centroids[cache_key] = cached

        segment_ids, centroids = cached
        query_by_head = torch.stack(
            [query_group.float().mean(dim=0) for query_group in query_splits]
        )
        query_by_head = torch.nn.functional.normalize(query_by_head, dim=-1)
        cosine = (centroids * query_by_head[:, None, :]).sum(dim=-1).mean(dim=0)
        scores = [
            (segment_id, (float(score) + 1.0) / 2.0)
            for segment_id, score in zip(segment_ids, cosine.tolist())
        ]
        scores.sort(key=lambda item: (-item[1], item[0]))
        scores = scores[: max(0, self.topic_top_m)]
        self.active_scores = dict(scores)
        self.topic_source = "query_key_centroid"

    def _observe_query_multi_prototype(
        self,
        layer_idx: int,
        query_splits: list[Any],
        cpu_cache: Any,
        batch_idx: int,
    ) -> None:
        """Score segments with contiguous key prototypes and unpooled query heads."""
        import torch

        cache_key = (batch_idx, layer_idx)
        cached = self._segment_prototypes.get(cache_key)
        if cached is None:
            keys, _, token_indices = cpu_cache.get(layer_idx, batch_idx)
            positions_by_segment: dict[int, list[tuple[int, int]]] = {}
            for position, token_idx in enumerate(token_indices.tolist()):
                segment_id = self.token_to_segment.get(int(token_idx))
                if segment_id is not None:
                    positions_by_segment.setdefault(segment_id, []).append(
                        (int(token_idx), position)
                    )
            segment_ids: list[int] = []
            prototypes_by_segment: list[Any] = []
            keys_float = keys.float()
            for segment_id in sorted(positions_by_segment):
                ordered_positions = [
                    position
                    for _, position in sorted(positions_by_segment[segment_id])
                ]
                chunk_count = min(
                    self.topic_prototypes_per_segment, len(ordered_positions)
                )
                chunks = [
                    ordered_positions[start:end]
                    for chunk_idx in range(chunk_count)
                    for start, end in [
                        (
                            chunk_idx * len(ordered_positions) // chunk_count,
                            (chunk_idx + 1)
                            * len(ordered_positions)
                            // chunk_count,
                        )
                    ]
                    if end > start
                ]
                prototypes: list[Any] = []
                for chunk in chunks:
                    positions = torch.tensor(chunk, dtype=torch.long)
                    prototype = keys_float.index_select(1, positions).mean(dim=1)
                    prototypes.append(
                        torch.nn.functional.normalize(prototype, dim=-1)
                    )
                if prototypes:
                    segment_ids.append(segment_id)
                    # [kv_heads, prototypes, head_dim]
                    prototypes_by_segment.append(torch.stack(prototypes, dim=1))
            if not segment_ids:
                return
            cached = (segment_ids, prototypes_by_segment)
            self._segment_prototypes[cache_key] = cached

        segment_ids, prototypes_by_segment = cached
        normalized_queries = [
            torch.nn.functional.normalize(query_group.float(), dim=-1)
            for query_group in query_splits
        ]
        scores: list[tuple[int, float]] = []
        for segment_id, prototypes in zip(segment_ids, prototypes_by_segment):
            best_by_kv_head = []
            for head_idx, query_group in enumerate(normalized_queries):
                similarities = query_group @ prototypes[head_idx].transpose(0, 1)
                best_by_kv_head.append(similarities.max())
            cosine = torch.stack(best_by_kv_head).mean()
            scores.append((segment_id, (float(cosine) + 1.0) / 2.0))
        scores.sort(key=lambda item: (-item[1], item[0]))
        self.active_scores = dict(scores[: max(0, self.topic_top_m)])
        self.topic_source = "query_key_multi_prototype"

    def current_topic_scores(self) -> list[tuple[int, float]]:
        return sorted(
            self.active_scores.items(), key=lambda item: (-item[1], item[0])
        )

    def _observe_ranked_candidates(self, ranked_candidates: list[int]) -> None:
        for rank, token_idx in enumerate(ranked_candidates):
            segment_id = self.token_to_segment.get(int(token_idx))
            if segment_id is not None:
                self._pending_votes[segment_id] = (
                    self._pending_votes.get(segment_id, 0.0) + 1.0 / (rank + 1.0)
                )

    def _set_current_candidate_topics(
        self, ranked_candidates: list[int]
    ) -> None:
        """Aggregate this layer's ranked candidates into causal segment mass."""
        mass: dict[int, float] = {}
        for rank, token_idx in enumerate(ranked_candidates):
            segment_id = self.token_to_segment.get(int(token_idx))
            if segment_id is not None:
                mass[segment_id] = mass.get(segment_id, 0.0) + 1.0 / (rank + 1.0)
        peak = max(mass.values(), default=0.0)
        ranked = sorted(
            (
                (segment_id, value / peak)
                for segment_id, value in mass.items()
                if peak > 0.0
            ),
            key=lambda item: (-item[1], item[0]),
        )[: max(0, self.topic_top_m)]
        self.active_scores = dict(ranked)
        self.topic_source = "current_candidate_topic"

    def _set_current_head_consensus_topics(
        self, ranked_candidates_by_head: list[list[int]]
    ) -> None:
        """Aggregate normalized per-head segment evidence without head merging."""
        consensus: dict[int, float] = {}
        for ranked_candidates in ranked_candidates_by_head:
            head_mass: dict[int, float] = {}
            for rank, token_idx in enumerate(ranked_candidates):
                segment_id = self.token_to_segment.get(int(token_idx))
                if segment_id is not None:
                    head_mass[segment_id] = (
                        head_mass.get(segment_id, 0.0) + 1.0 / (rank + 1.0)
                    )
            peak = max(head_mass.values(), default=0.0)
            if peak <= 0.0:
                continue
            for segment_id, value in head_mass.items():
                consensus[segment_id] = (
                    consensus.get(segment_id, 0.0) + value / peak
                )
        peak = max(consensus.values(), default=0.0)
        ranked = sorted(
            (
                (segment_id, value / peak)
                for segment_id, value in consensus.items()
                if peak > 0.0
            ),
            key=lambda item: (-item[1], item[0]),
        )[: max(0, self.topic_top_m)]
        self.active_scores = dict(ranked)
        self.topic_source = "current_head_consensus_topic"

    def select(
        self,
        token_indices: list[int],
        layer_idx: int,
        protected_indices: list[int] | None = None,
        ranked_token_indices: list[int] | None = None,
        ranked_protected_indices: list[int] | None = None,
        ranked_token_indices_by_head: list[list[int]] | None = None,
    ) -> list[int]:
        candidates = sorted({int(token_idx) for token_idx in token_indices})
        protected = sorted({int(token_idx) for token_idx in protected_indices or []})
        ranked_candidates = self._ranked_subset(candidates, ranked_token_indices)
        ranked_protected = self._ranked_subset(protected, ranked_protected_indices)
        if self.strategy == "hybrid_current_candidate_topic_ranked":
            self._set_current_candidate_topics(ranked_candidates)
        if self.strategy == "hybrid_current_head_consensus_topic_ranked":
            self._set_current_head_consensus_topics(
                ranked_token_indices_by_head or []
            )
        if self.strategy == "hybrid_segment_count_gated_current_candidate_ranked":
            if len(set(self.token_to_segment.values())) < self.topic_min_segments:
                self.topic_source = "segment_count_gate_fallback"
                return self._select_protected_ranked_fill(
                    candidates, protected, ranked_candidates, ranked_protected
                )
            self._set_current_candidate_topics(ranked_candidates)
        if self.strategy == "hybrid_retrieval_vote_ema_ranked":
            self._observe_ranked_candidates(ranked_candidates)
        if self.strategy == "original" or not candidates:
            return self._limit(candidates)

        if self.strategy == "random":
            rng = random.Random(self.seed + 1009 * (self.decode_step + 1) + layer_idx)
            shuffled = list(candidates)
            rng.shuffle(shuffled)
            return sorted(self._limit(shuffled))

        if self.strategy == "recent":
            return sorted(self._limit(sorted(candidates, reverse=True)))

        if self.strategy == "topic_boost":
            ranked = sorted(
                candidates,
                key=lambda token_idx: (-self._topic_score(token_idx), token_idx),
            )
            return sorted(self._limit(ranked))

        if self.strategy == "topic_quota":
            return self._select_topic_quota(candidates)

        if self.strategy == "protected_original":
            return self._select_protected_fill(candidates, protected)

        if self.strategy == "protected_ranked":
            return self._select_protected_ranked_fill(
                candidates, protected, ranked_candidates, ranked_protected
            )

        if self.strategy == "protected_recent":
            return self._select_protected_fill(candidates, protected, prefer_recent=True)

        if self.strategy == "hybrid_topic":
            return self._select_hybrid_topic(candidates, protected)

        if self.strategy == "hybrid_topic_recency":
            return self._select_hybrid_topic(candidates, protected, prefer_recent=True)

        if self.strategy == "hybrid_topic_rr":
            return self._select_hybrid_topic_round_robin(candidates, protected)

        if self.strategy == "hybrid_topic_rr_ranked":
            return self._select_hybrid_topic_round_robin_ranked(
                candidates, protected, ranked_candidates, ranked_protected
            )

        if self.strategy in {
            "hybrid_query_key_centroid_ranked",
            "hybrid_query_key_multi_prototype_ranked",
            "hybrid_current_candidate_topic_ranked",
            "hybrid_current_head_consensus_topic_ranked",
            "hybrid_segment_count_gated_current_candidate_ranked",
            "hybrid_retrieval_vote_ema_ranked",
        }:
            return self._select_hybrid_topic_round_robin_ranked(
                candidates, protected, ranked_candidates, ranked_protected
            )

        if self.strategy == "hybrid_topic_rr_guarded":
            return self._select_hybrid_topic_round_robin_guarded(
                candidates, protected, ranked_candidates, ranked_protected
            )

        if self.strategy == "hybrid_topic_quota_ranked":
            return self._select_hybrid_topic_quota_ranked(
                candidates, protected, ranked_candidates, ranked_protected
            )

        if self.strategy == "hybrid_topic_score_ranked":
            return self._select_hybrid_topic_score_ranked(
                candidates, protected, ranked_candidates, ranked_protected
            )

        if self.strategy == "hybrid_topic_residual_ranked":
            return self._select_hybrid_topic_residual_ranked(
                candidates,
                ranked_candidates,
                ranked_protected,
                self.topic_protected_fraction,
            )

        if self.strategy == "topic_only_ranked":
            return self._select_topic_only_ranked(candidates, ranked_candidates)

        if self.strategy == "topic_segment_first_ranked":
            return self._select_topic_segment_first_ranked(
                candidates, ranked_candidates
            )

        if self.strategy == "topic_coverage_ranked":
            return self._select_topic_coverage_ranked(candidates, ranked_candidates)

        if self.strategy == "topic_contiguous_ranked":
            return self._select_topic_contiguous_ranked(candidates, ranked_candidates)

        if self.strategy == "topic_score_fusion_ranked":
            return self._select_topic_score_fusion_ranked(
                candidates, ranked_candidates
            )

        if self.strategy == "topic_confidence_gated_ranked":
            return self._select_topic_confidence_gated_ranked(
                candidates, ranked_candidates
            )

        if self.strategy == "topic_chain_ranked":
            return self._select_topic_chain_ranked(candidates, ranked_candidates)

        raise ValueError(f"Unknown Topic-KV scheduler strategy: {self.strategy}")

    def select_per_query_head(
        self,
        ranked_candidates: list[int],
        *,
        layer_idx: int,
        budget: int,
        kv_head_idx: int,
        query_head_idx: int,
        query: Any,
        ranked_token_indices_by_head: list[list[int]] | None = None,
    ) -> list[int]:
        """Apply a policy before the GQA union with an exact per-query budget."""
        ranked_candidates = [int(token_idx) for token_idx in ranked_candidates]
        if self.strategy in ADVANCED_PER_QUERY_STRATEGIES:
            return self._select_advanced_per_query(
                ranked_candidates,
                layer_idx=layer_idx,
                budget=budget,
                kv_head_idx=kv_head_idx,
                query_head_idx=query_head_idx,
                query=query,
            )
        ranked_protected = ranked_candidates[:budget]
        previous_max_tokens = self.max_tokens
        self.max_tokens = budget
        try:
            return self.select(
                ranked_candidates,
                layer_idx=layer_idx,
                protected_indices=ranked_protected,
                ranked_token_indices=ranked_candidates,
                ranked_protected_indices=ranked_protected,
                ranked_token_indices_by_head=ranked_token_indices_by_head,
            )
        finally:
            self.max_tokens = previous_max_tokens

    def _select_advanced_per_query(
        self,
        ranked_candidates: list[int],
        *,
        layer_idx: int,
        budget: int,
        kv_head_idx: int,
        query_head_idx: int,
        query: Any,
    ) -> list[int]:
        if not ranked_candidates or budget <= 0:
            return []
        if layer_idx not in self._advanced_layer_data:
            return ranked_candidates[:budget]

        strategy = self.strategy
        if strategy == "topic_adaptive_boundary":
            token_topics, topic_scores = self._adaptive_boundary_scores(
                layer_idx, kv_head_idx, query
            )
        elif strategy == "topic_multiscale_pyramid":
            token_topics, topic_scores = self._multiscale_scores(
                layer_idx, kv_head_idx, query
            )
        elif strategy == "topic_dynamic_candidate_graph":
            token_scores = self._dynamic_candidate_graph_scores(
                layer_idx, kv_head_idx, query, ranked_candidates
            )
            self.topic_source = "dynamic_candidate_graph"
            return self._soft_topic_rerank(
                ranked_candidates, token_scores, budget
            )
        elif strategy == "topic_query_facet":
            self.topic_source = "query_facet"
            return self._select_query_facets(ranked_candidates, budget)
        elif strategy == "topic_entity_graph":
            token_topics = self.token_to_segment
            topic_scores = self._entity_graph_topic_scores()
        elif strategy == "topic_attention_oracle":
            token_topics = self.token_to_segment
            topic_scores = self._attention_oracle_scores(
                layer_idx, kv_head_idx, query
            )
        elif strategy == "topic_contrastive_residual":
            token_topics = self.token_to_segment
            topic_scores = self._contrastive_residual_scores(
                layer_idx, kv_head_idx, query
            )
        elif strategy == "topic_head_expert":
            token_topics, topic_scores = self._head_expert_scores(
                layer_idx, kv_head_idx, query_head_idx, query
            )
        elif strategy == "topic_cross_layer_posterior":
            token_topics = self.token_to_segment
            current = self._base_centroid_scores(layer_idx, kv_head_idx, query)
            state_key = (self.decode_step, query_head_idx)
            previous = self._cross_layer_posteriors.get(state_key, {})
            topic_scores = self._blend_scores(current, previous, 0.65)
            self._cross_layer_posteriors[state_key] = topic_scores
            self.topic_source = "cross_layer_posterior"
        elif strategy == "topic_state_transition":
            token_topics = self.token_to_segment
            current = self._base_centroid_scores(layer_idx, kv_head_idx, query)
            state_key = (layer_idx, query_head_idx)
            topic_scores = current
            previous_query = self._state_queries.get(state_key)
            previous_scores = self._state_posteriors.get(state_key, {})
            if previous_query is not None and previous_scores:
                import torch

                current_query = torch.nn.functional.normalize(
                    query.float(), dim=-1
                )
                similarity = float((current_query * previous_query).sum().item())
                if similarity >= 0.9:
                    topic_scores = self._blend_scores(current, previous_scores, 0.3)
                    self.topic_source = "state_transition_stable"
                else:
                    self.topic_source = "state_transition_reset"
            else:
                self.topic_source = "state_transition_initial"
            import torch

            self._state_queries[state_key] = torch.nn.functional.normalize(
                query.float(), dim=-1
            ).detach().clone()
            self._state_posteriors[state_key] = topic_scores
        else:
            return ranked_candidates[:budget]

        token_scores = {
            token_idx: topic_scores.get(token_topics.get(token_idx), 0.0)
            for token_idx in ranked_candidates
        }
        return self._soft_topic_rerank(ranked_candidates, token_scores, budget)

    @staticmethod
    def _normalize_score_dict(scores: dict[Any, float]) -> dict[Any, float]:
        if not scores:
            return {}
        low = min(scores.values())
        high = max(scores.values())
        if high - low <= 1e-12:
            return {key: 0.0 for key in scores}
        return {key: (value - low) / (high - low) for key, value in scores.items()}

    @staticmethod
    def _blend_scores(
        current: dict[int, float], previous: dict[int, float], current_weight: float
    ) -> dict[int, float]:
        current = TopicWorkingSetPolicy._normalize_score_dict(current)
        previous = TopicWorkingSetPolicy._normalize_score_dict(previous)
        keys = set(current) | set(previous)
        return {
            key: current_weight * current.get(key, 0.0)
            + (1.0 - current_weight) * previous.get(key, 0.0)
            for key in keys
        }

    def _soft_topic_rerank(
        self,
        ranked_candidates: list[int],
        token_scores: dict[int, float],
        budget: int,
    ) -> list[int]:
        normalized = self._normalize_score_dict(token_scores)
        denominator = max(1, len(ranked_candidates) - 1)
        ranked: list[tuple[float, int, int]] = []
        for rank, token_idx in enumerate(ranked_candidates):
            rank_score = 1.0 - rank / denominator
            score = (
                (1.0 - self.advanced_topic_weight) * rank_score
                + self.advanced_topic_weight * normalized.get(token_idx, 0.0)
            )
            ranked.append((-score, rank, token_idx))
        ranked.sort()
        return [token_idx for _, _, token_idx in ranked[:budget]]

    def _layer_head_data(
        self, layer_idx: int, kv_head_idx: int
    ) -> tuple[Any, Any, dict[int, int]]:
        keys, token_indices, positions = self._advanced_layer_data[layer_idx]
        return keys[kv_head_idx].float(), token_indices, positions

    def _centroids_for_mapping(
        self,
        layer_idx: int,
        kv_head_idx: int,
        mapping: dict[int, int],
        cache_discriminator: int,
    ) -> tuple[list[int], Any]:
        import torch

        cache_key = (layer_idx, kv_head_idx, cache_discriminator)
        cached = self._advanced_centroids.get(cache_key)
        if cached is not None:
            return cached
        keys, token_indices, _ = self._layer_head_data(layer_idx, kv_head_idx)
        positions_by_topic: dict[int, list[int]] = {}
        for position, token_idx in enumerate(token_indices.tolist()):
            topic_id = mapping.get(int(token_idx))
            if topic_id is not None:
                positions_by_topic.setdefault(topic_id, []).append(position)
        topic_ids = sorted(positions_by_topic)
        centroids = []
        for topic_id in topic_ids:
            positions = torch.tensor(positions_by_topic[topic_id], dtype=torch.long)
            centroid = keys.index_select(0, positions).mean(dim=0)
            centroids.append(torch.nn.functional.normalize(centroid, dim=-1))
        matrix = torch.stack(centroids) if centroids else keys.new_empty((0, keys.size(-1)))
        self._advanced_centroids[cache_key] = (topic_ids, matrix)
        return topic_ids, matrix

    def _scores_for_mapping(
        self,
        layer_idx: int,
        kv_head_idx: int,
        query: Any,
        mapping: dict[int, int],
        cache_discriminator: int,
    ) -> dict[int, float]:
        import torch

        topic_ids, centroids = self._centroids_for_mapping(
            layer_idx, kv_head_idx, mapping, cache_discriminator
        )
        if not topic_ids:
            return {}
        query_norm = torch.nn.functional.normalize(query.float(), dim=-1)
        similarities = centroids @ query_norm
        return {
            topic_id: float(score)
            for topic_id, score in zip(topic_ids, similarities.tolist())
        }

    def _base_centroid_scores(
        self, layer_idx: int, kv_head_idx: int, query: Any
    ) -> dict[int, float]:
        self.topic_source = "base_segment_centroid"
        return self._scores_for_mapping(
            layer_idx, kv_head_idx, query, self.token_to_segment, -1
        )

    def _adaptive_boundary_scores(
        self, layer_idx: int, kv_head_idx: int, query: Any
    ) -> tuple[dict[int, int], dict[int, float]]:
        import torch

        cache_key = (layer_idx, kv_head_idx)
        cached = self._adaptive_topics.get(cache_key)
        if cached is None:
            keys, token_indices, _ = self._layer_head_data(layer_idx, kv_head_idx)
            block_size = 32
            blocks: list[tuple[list[int], Any]] = []
            token_list = [int(token_idx) for token_idx in token_indices.tolist()]
            for start in range(0, len(token_list), block_size):
                positions = slice(start, min(start + block_size, len(token_list)))
                prototype = torch.nn.functional.normalize(
                    keys[positions].mean(dim=0), dim=-1
                )
                blocks.append((token_list[positions], prototype))
            adjacent = [
                float((blocks[idx - 1][1] * blocks[idx][1]).sum().item())
                for idx in range(1, len(blocks))
            ]
            threshold = (
                float(torch.tensor(adjacent).median().item())
                if adjacent
                else -1.0
            )
            mapping: dict[int, int] = {}
            topic_blocks: list[list[Any]] = [[]]
            topic_id = 0
            for block_idx, (tokens, prototype) in enumerate(blocks):
                if block_idx > 0 and (
                    adjacent[block_idx - 1] < threshold
                    or len(topic_blocks[topic_id]) >= 8
                ):
                    topic_id += 1
                    topic_blocks.append([])
                topic_blocks[topic_id].append(prototype)
                for token_idx in tokens:
                    mapping[token_idx] = topic_id
            topic_ids = list(range(len(topic_blocks)))
            prototypes = torch.stack(
                [
                    torch.nn.functional.normalize(torch.stack(items).mean(dim=0), dim=-1)
                    for items in topic_blocks
                    if items
                ]
            )
            cached = (mapping, topic_ids, prototypes)
            self._adaptive_topics[cache_key] = cached
        mapping, topic_ids, prototypes = cached
        query_norm = torch.nn.functional.normalize(query.float(), dim=-1)
        scores = {
            topic_id: float(score)
            for topic_id, score in zip(topic_ids, (prototypes @ query_norm).tolist())
        }
        self.topic_source = "adaptive_key_boundary"
        return mapping, scores

    def _multiscale_scores(
        self, layer_idx: int, kv_head_idx: int, query: Any
    ) -> tuple[dict[int, int], dict[int, float]]:
        best: tuple[float, dict[int, int], dict[int, float], int] | None = None
        for scale in self.advanced_topic_scales:
            mapping = self._scale_mappings.get(scale)
            if mapping is None:
                mapping = {
                    token_idx: token_idx // scale for token_idx in self.token_to_segment
                }
                self._scale_mappings[scale] = mapping
            scores = self._scores_for_mapping(
                layer_idx, kv_head_idx, query, mapping, scale
            )
            ordered = sorted(scores.values(), reverse=True)
            margin = ordered[0] - ordered[1] if len(ordered) > 1 else 0.0
            candidate = (margin, mapping, scores, scale)
            if best is None or candidate[0] > best[0]:
                best = candidate
        assert best is not None
        _, mapping, scores, scale = best
        self.topic_source = f"multiscale_{scale}"
        return mapping, scores

    def _dynamic_candidate_graph_scores(
        self,
        layer_idx: int,
        kv_head_idx: int,
        query: Any,
        ranked_candidates: list[int],
    ) -> dict[int, float]:
        import torch

        keys, _, positions = self._layer_head_data(layer_idx, kv_head_idx)
        valid = [token_idx for token_idx in ranked_candidates if token_idx in positions]
        if not valid:
            return {}
        vectors = torch.stack([keys[positions[token_idx]] for token_idx in valid])
        vectors = torch.nn.functional.normalize(vectors, dim=-1)
        query_norm = torch.nn.functional.normalize(query.float(), dim=-1)
        similarities = vectors @ vectors.transpose(0, 1)
        query_scores = vectors @ query_norm
        off_diagonal = similarities[~torch.eye(len(valid), dtype=torch.bool)]
        threshold = float(torch.quantile(off_diagonal, 0.75).item()) if off_diagonal.numel() else 1.0
        parents = list(range(len(valid)))

        def find(item: int) -> int:
            while parents[item] != item:
                parents[item] = parents[parents[item]]
                item = parents[item]
            return item

        def union(left: int, right: int) -> None:
            left_root, right_root = find(left), find(right)
            if left_root != right_root:
                parents[right_root] = left_root

        for left in range(len(valid)):
            for right in range(left + 1, len(valid)):
                if float(similarities[left, right]) >= threshold:
                    union(left, right)
        clusters: dict[int, list[int]] = {}
        for idx in range(len(valid)):
            clusters.setdefault(find(idx), []).append(idx)
        result: dict[int, float] = {}
        for members in clusters.values():
            cluster_query = max(float(query_scores[idx]) for idx in members)
            for idx in members:
                centrality = float(similarities[idx, members].mean().item())
                result[valid[idx]] = cluster_query + 0.1 * centrality
        return result

    @staticmethod
    def _terms(text: str) -> set[str]:
        stop = {
            "the", "a", "an", "of", "to", "in", "on", "for", "and", "or",
            "is", "are", "was", "were", "what", "which", "who", "where", "when",
            "how", "why", "does", "do", "did", "with", "by", "from", "that",
        }
        return {
            term for term in re.findall(r"[a-z0-9]+", text.lower())
            if len(term) > 2 and term not in stop
        }

    def _query_facets(self) -> list[set[str]]:
        if self._facet_cache is not None:
            return self._facet_cache
        chunks = re.split(
            r"(?:\band\b|\bor\b|\bthen\b|\bwhile\b|[,;:?])",
            self.query_text.lower(),
        )
        facets = [self._terms(chunk) for chunk in chunks]
        facets = [facet for facet in facets if facet]
        if not facets:
            facets = [self._terms(self.query_text)]
        self._facet_cache = facets[:4]
        return self._facet_cache

    def _segment_terms(self) -> dict[int, set[str]]:
        if self._segment_terms_cache is None:
            self._segment_terms_cache = {
                segment_id: self._terms(text)
                for segment_id, text in self.segment_texts.items()
            }
        return self._segment_terms_cache

    def _select_query_facets(
        self, ranked_candidates: list[int], budget: int
    ) -> list[int]:
        facets = self._query_facets()
        segment_terms = self._segment_terms()
        selected: list[int] = []
        seen: set[int] = set()
        for facet in facets:
            best: tuple[float, int, int] | None = None
            for rank, token_idx in enumerate(ranked_candidates):
                if token_idx in seen:
                    continue
                topic = self.token_to_segment.get(token_idx)
                terms = segment_terms.get(topic, set())
                overlap = len(facet & terms) / max(1, len(facet))
                candidate = (-overlap, rank, token_idx)
                if best is None or candidate < best:
                    best = candidate
            if best is not None and -best[0] > 0.0:
                selected.append(best[2])
                seen.add(best[2])
                if len(selected) == budget:
                    return selected
        selected.extend(
            token_idx for token_idx in ranked_candidates if token_idx not in seen
        )
        return selected[:budget]

    def _entity_graph_topic_scores(self) -> dict[int, float]:
        if self._entity_scores_cache is not None:
            self.topic_source = "entity_relation_graph"
            return self._entity_scores_cache
        query_terms = self._terms(self.query_text)
        segment_terms = self._segment_terms()
        scores = {
            segment_id: len(terms & query_terms) / max(1, len(query_terms))
            for segment_id, terms in segment_terms.items()
        }
        adjacency: dict[int, set[int]] = {segment_id: set() for segment_id in segment_terms}
        segment_ids = sorted(segment_terms)
        for offset, left in enumerate(segment_ids):
            for right in segment_ids[offset + 1 :]:
                shared = segment_terms[left] & segment_terms[right]
                if shared and any(len(term) >= 5 for term in shared):
                    adjacency[left].add(right)
                    adjacency[right].add(left)
        propagated = dict(scores)
        frontier = {segment_id for segment_id, score in scores.items() if score > 0.0}
        for depth, decay in ((1, 0.5), (2, 0.25)):
            del depth
            next_frontier: set[int] = set()
            for segment_id in frontier:
                for neighbor in adjacency[segment_id]:
                    propagated[neighbor] = max(
                        propagated.get(neighbor, 0.0),
                        decay * propagated.get(segment_id, 0.0),
                    )
                    next_frontier.add(neighbor)
            frontier = next_frontier
        self.topic_source = "entity_relation_graph"
        self._entity_scores_cache = propagated
        return self._entity_scores_cache

    def _attention_oracle_scores(
        self, layer_idx: int, kv_head_idx: int, query: Any
    ) -> dict[int, float]:
        import torch

        keys, token_indices, _ = self._layer_head_data(layer_idx, kv_head_idx)
        logits = (keys @ query.float()) / math.sqrt(keys.size(-1))
        cached_positions = self._topic_positions_cache.get(layer_idx)
        if cached_positions is None:
            positions_by_topic: dict[int, list[int]] = {}
            for position, token_idx in enumerate(token_indices.tolist()):
                topic = self.token_to_segment.get(int(token_idx))
                if topic is not None:
                    positions_by_topic.setdefault(topic, []).append(position)
            topic_ids = sorted(positions_by_topic)
            topic_positions = [
                torch.tensor(positions_by_topic[topic_id], dtype=torch.long)
                for topic_id in topic_ids
            ]
            cached_positions = (topic_ids, topic_positions)
            self._topic_positions_cache[layer_idx] = cached_positions
        topic_ids, topic_positions = cached_positions
        self.topic_source = "full_attention_topic_oracle"
        return {
            topic_id: float(
                torch.logsumexp(logits.index_select(0, positions), dim=0).item()
            )
            for topic_id, positions in zip(topic_ids, topic_positions)
        }

    def _contrastive_residual_scores(
        self, layer_idx: int, kv_head_idx: int, query: Any
    ) -> dict[int, float]:
        import torch

        topic_ids, centroids = self._centroids_for_mapping(
            layer_idx, kv_head_idx, self.token_to_segment, -1
        )
        keys, _, _ = self._layer_head_data(layer_idx, kv_head_idx)
        common = torch.nn.functional.normalize(keys.mean(dim=0), dim=-1)
        query_norm = torch.nn.functional.normalize(query.float(), dim=-1)
        query_residual = query_norm - (query_norm * common).sum() * common
        query_residual = torch.nn.functional.normalize(query_residual, dim=-1)
        centroid_residual = centroids - (centroids @ common).unsqueeze(-1) * common
        centroid_residual = torch.nn.functional.normalize(centroid_residual, dim=-1)
        self.topic_source = "contrastive_common_direction_residual"
        return {
            topic_id: float(score)
            for topic_id, score in zip(
                topic_ids, (centroid_residual @ query_residual).tolist()
            )
        }

    def _head_expert_scores(
        self,
        layer_idx: int,
        kv_head_idx: int,
        query_head_idx: int,
        query: Any,
    ) -> tuple[dict[int, int], dict[int, float]]:
        expert = query_head_idx % 4
        if expert == 0:
            self.topic_source = "head_expert_centroid"
            return self.token_to_segment, self._base_centroid_scores(
                layer_idx, kv_head_idx, query
            )
        if expert == 1:
            self.topic_source = "head_expert_attention_mass"
            return self.token_to_segment, self._attention_oracle_scores(
                layer_idx, kv_head_idx, query
            )
        if expert == 2:
            mapping, scores = self._multiscale_scores(layer_idx, kv_head_idx, query)
            self.topic_source = "head_expert_multiscale"
            return mapping, scores
        self.topic_source = "head_expert_text"
        if self.active_scores:
            return self.token_to_segment, dict(self.active_scores)
        return self._adaptive_boundary_scores(layer_idx, kv_head_idx, query)

    def _limit(self, token_indices: list[int]) -> list[int]:
        if self.max_tokens is None or self.max_tokens <= 0:
            return token_indices
        return token_indices[: self.max_tokens]

    def _topic_score(self, token_idx: int) -> float:
        segment_id = self.token_to_segment.get(int(token_idx))
        if segment_id is None:
            return 0.0
        return self.active_scores.get(segment_id, 0.0)

    @staticmethod
    def _ranked_subset(
        items: list[int], ranked_items: list[int] | None
    ) -> list[int]:
        """Keep a ranked order while falling back deterministically for omissions."""
        allowed = set(items)
        ordered: list[int] = []
        seen: set[int] = set()
        for token_idx in ranked_items or []:
            token_idx = int(token_idx)
            if token_idx in allowed and token_idx not in seen:
                ordered.append(token_idx)
                seen.add(token_idx)
        ordered.extend(token_idx for token_idx in items if token_idx not in seen)
        return ordered

    def _select_topic_quota(self, candidates: list[int]) -> list[int]:
        if self.max_tokens is None or self.max_tokens <= 0:
            budget = len(candidates)
        else:
            budget = min(self.max_tokens, len(candidates))
        if budget <= 0:
            return []

        topic_budget = int(round(budget * self.topic_quota_fraction))
        topic_budget = max(0, min(topic_budget, budget))
        active = [idx for idx in candidates if self._topic_score(idx) > 0.0]
        inactive = [idx for idx in candidates if self._topic_score(idx) <= 0.0]

        active_ranked = sorted(active, key=lambda idx: (-self._topic_score(idx), idx))
        inactive_ranked = sorted(inactive)
        selected = active_ranked[:topic_budget]
        remaining = budget - len(selected)
        selected.extend(inactive_ranked[:remaining])
        if len(selected) < budget:
            selected.extend(active_ranked[topic_budget : topic_budget + budget - len(selected)])
        return sorted(selected)

    def _select_hybrid_topic(
        self,
        candidates: list[int],
        protected: list[int],
        prefer_recent: bool = False,
    ) -> list[int]:
        if self.max_tokens is None or self.max_tokens <= 0:
            budget = len(candidates)
        else:
            budget = min(self.max_tokens, len(candidates))
        if budget <= 0:
            return []

        selected: list[int] = []
        seen: set[int] = set()
        for token_idx in protected:
            if token_idx in candidates and token_idx not in seen:
                selected.append(token_idx)
                seen.add(token_idx)
                if len(selected) >= budget:
                    return sorted(selected)

        remaining = [token_idx for token_idx in candidates if token_idx not in seen]
        if prefer_recent:
            remaining_ranked = sorted(
                remaining,
                key=lambda token_idx: (-self._topic_score(token_idx), -token_idx),
            )
        else:
            remaining_ranked = sorted(
                remaining,
                key=lambda token_idx: (-self._topic_score(token_idx), token_idx),
            )
        for token_idx in remaining_ranked:
            selected.append(token_idx)
            if len(selected) >= budget:
                break
        return sorted(selected)

    def _select_protected_fill(
        self,
        candidates: list[int],
        protected: list[int],
        prefer_recent: bool = False,
    ) -> list[int]:
        if self.max_tokens is None or self.max_tokens <= 0:
            budget = len(candidates)
        else:
            budget = min(self.max_tokens, len(candidates))
        if budget <= 0:
            return []

        selected: list[int] = []
        seen: set[int] = set()
        for token_idx in protected:
            if token_idx in candidates and token_idx not in seen:
                selected.append(token_idx)
                seen.add(token_idx)
                if len(selected) >= budget:
                    return sorted(selected)

        remaining = [token_idx for token_idx in candidates if token_idx not in seen]
        remaining = sorted(remaining, reverse=prefer_recent)
        for token_idx in remaining:
            selected.append(token_idx)
            if len(selected) >= budget:
                break
        return sorted(selected)

    def _select_protected_ranked_fill(
        self,
        candidates: list[int],
        protected: list[int],
        ranked_candidates: list[int],
        ranked_protected: list[int],
    ) -> list[int]:
        budget = self._selection_budget(candidates)
        if budget <= 0:
            return []

        selected: list[int] = []
        seen: set[int] = set()
        for token_idx in ranked_protected:
            if token_idx not in seen:
                selected.append(token_idx)
                seen.add(token_idx)
                if len(selected) >= budget:
                    return sorted(selected)

        for token_idx in ranked_candidates:
            if token_idx not in seen:
                selected.append(token_idx)
                seen.add(token_idx)
                if len(selected) >= budget:
                    break
        return sorted(selected)

    def _selection_budget(self, candidates: list[int]) -> int:
        if self.max_tokens is None or self.max_tokens <= 0:
            return len(candidates)
        return min(self.max_tokens, len(candidates))

    def _select_hybrid_topic_round_robin(
        self, candidates: list[int], protected: list[int]
    ) -> list[int]:
        if self.max_tokens is None or self.max_tokens <= 0:
            budget = len(candidates)
        else:
            budget = min(self.max_tokens, len(candidates))
        if budget <= 0:
            return []

        selected: list[int] = []
        seen: set[int] = set()
        for token_idx in protected:
            if token_idx in candidates and token_idx not in seen:
                selected.append(token_idx)
                seen.add(token_idx)
                if len(selected) >= budget:
                    return sorted(selected)

        by_segment: dict[int, list[int]] = {}
        inactive: list[int] = []
        for token_idx in candidates:
            if token_idx in seen:
                continue
            segment_id = self.token_to_segment.get(token_idx)
            if segment_id is None or self.active_scores.get(segment_id, 0.0) <= 0.0:
                inactive.append(token_idx)
                continue
            by_segment.setdefault(segment_id, []).append(token_idx)

        for token_indices in by_segment.values():
            token_indices.sort()

        segment_order = sorted(
            by_segment,
            key=lambda segment_id: (-self.active_scores.get(segment_id, 0.0), segment_id),
        )
        while len(selected) < budget and segment_order:
            next_order: list[int] = []
            for segment_id in segment_order:
                token_indices = by_segment[segment_id]
                if not token_indices:
                    continue
                selected.append(token_indices.pop(0))
                if len(selected) >= budget:
                    break
                if token_indices:
                    next_order.append(segment_id)
            segment_order = next_order

        if len(selected) >= budget:
            return sorted(selected)

        inactive_ranked = sorted(inactive)
        for token_idx in inactive_ranked:
            selected.append(token_idx)
            if len(selected) >= budget:
                break
        return sorted(selected)

    def _select_hybrid_topic_round_robin_ranked(
        self,
        candidates: list[int],
        protected: list[int],
        ranked_candidates: list[int],
        ranked_protected: list[int],
    ) -> list[int]:
        """Topic/RR fill using HNSW order inside each segment and for inactive fill."""
        budget = self._selection_budget(candidates)
        if budget <= 0:
            return []

        selected: list[int] = []
        seen: set[int] = set()
        for token_idx in ranked_protected:
            if token_idx not in seen:
                selected.append(token_idx)
                seen.add(token_idx)
                if len(selected) >= budget:
                    return sorted(selected)

        by_segment: dict[int, list[int]] = {}
        inactive: list[int] = []
        for token_idx in ranked_candidates:
            if token_idx in seen:
                continue
            segment_id = self.token_to_segment.get(token_idx)
            if segment_id is None or self.active_scores.get(segment_id, 0.0) <= 0.0:
                inactive.append(token_idx)
            else:
                by_segment.setdefault(segment_id, []).append(token_idx)

        segment_order = sorted(
            by_segment,
            key=lambda segment_id: (-self.active_scores.get(segment_id, 0.0), segment_id),
        )
        while len(selected) < budget and segment_order:
            next_order: list[int] = []
            for segment_id in segment_order:
                token_indices = by_segment[segment_id]
                if not token_indices:
                    continue
                selected.append(token_indices.pop(0))
                if len(selected) >= budget:
                    break
                if token_indices:
                    next_order.append(segment_id)
            segment_order = next_order

        if len(selected) < budget:
            for token_idx in inactive:
                selected.append(token_idx)
                if len(selected) >= budget:
                    break
        return sorted(selected)

    def _ranked_protected_prefix(
        self,
        budget: int,
        ranked_candidates: list[int],
        ranked_protected: list[int],
    ) -> tuple[list[int], set[int], list[int]]:
        selected: list[int] = []
        seen: set[int] = set()
        for token_idx in ranked_protected:
            if token_idx not in seen:
                selected.append(token_idx)
                seen.add(token_idx)
                if len(selected) >= budget:
                    return selected, seen, []
        remaining = [token_idx for token_idx in ranked_candidates if token_idx not in seen]
        return selected, seen, remaining

    def _topic_round_robin_from_ranked(
        self,
        ranked_candidates: list[int],
        excluded: set[int],
        budget: int,
    ) -> list[int]:
        """Take a ranked, segment-diverse prefix without losing HNSW order inside segments."""
        by_segment: dict[int, list[int]] = {}
        for token_idx in ranked_candidates:
            if token_idx in excluded:
                continue
            segment_id = self.token_to_segment.get(token_idx)
            if segment_id is None or self.active_scores.get(segment_id, 0.0) <= 0.0:
                continue
            by_segment.setdefault(segment_id, []).append(token_idx)
        segment_order = sorted(
            by_segment,
            key=lambda segment_id: (-self.active_scores.get(segment_id, 0.0), segment_id),
        )
        selected: list[int] = []
        while len(selected) < budget and segment_order:
            next_order: list[int] = []
            for segment_id in segment_order:
                token_indices = by_segment[segment_id]
                if not token_indices:
                    continue
                selected.append(token_indices.pop(0))
                if len(selected) >= budget:
                    break
                if token_indices:
                    next_order.append(segment_id)
            segment_order = next_order
        return selected

    def _select_hybrid_topic_round_robin_guarded(
        self,
        candidates: list[int],
        protected: list[int],
        ranked_candidates: list[int],
        ranked_protected: list[int],
    ) -> list[int]:
        """Reserve half of residual slots for HNSW rank before topic diversity."""
        budget = self._selection_budget(candidates)
        if budget <= 0:
            return []
        selected, seen, remaining = self._ranked_protected_prefix(
            budget, ranked_candidates, ranked_protected
        )
        residual_budget = budget - len(selected)
        rank_guard = (residual_budget + 1) // 2
        selected.extend(remaining[:rank_guard])
        seen.update(remaining[:rank_guard])
        topic_fill = self._topic_round_robin_from_ranked(
            remaining, seen, budget - len(selected)
        )
        selected.extend(topic_fill)
        seen.update(topic_fill)
        if len(selected) < budget:
            selected.extend(
                token_idx
                for token_idx in remaining
                if token_idx not in seen
            )
        return sorted(selected[:budget])

    def _select_hybrid_topic_quota_ranked(
        self,
        candidates: list[int],
        protected: list[int],
        ranked_candidates: list[int],
        ranked_protected: list[int],
    ) -> list[int]:
        """Cap topic diversity at 25% of residual slots and rank-fill the rest."""
        budget = self._selection_budget(candidates)
        if budget <= 0:
            return []
        selected, seen, remaining = self._ranked_protected_prefix(
            budget, ranked_candidates, ranked_protected
        )
        residual_budget = budget - len(selected)
        topic_budget = min(residual_budget, max(1, (residual_budget + 3) // 4))
        topic_fill = self._topic_round_robin_from_ranked(
            remaining, seen, topic_budget
        )
        selected.extend(topic_fill)
        seen.update(topic_fill)
        if len(selected) < budget:
            selected.extend(
                token_idx
                for token_idx in remaining
                if token_idx not in seen
            )
        return sorted(selected[:budget])

    def _select_hybrid_topic_score_ranked(
        self,
        candidates: list[int],
        protected: list[int],
        ranked_candidates: list[int],
        ranked_protected: list[int],
    ) -> list[int]:
        """Softly rerank HNSW candidates with a bounded topic-score bonus."""
        budget = self._selection_budget(candidates)
        if budget <= 0:
            return []
        selected, seen, remaining = self._ranked_protected_prefix(
            budget, ranked_candidates, ranked_protected
        )
        max_topic_score = max(
            (self._topic_score(token_idx) for token_idx in remaining),
            default=0.0,
        )
        ranked: list[tuple[float, int, int]] = []
        for rank, token_idx in enumerate(remaining):
            normalized = (
                self._topic_score(token_idx) / max_topic_score
                if max_topic_score > 0.0
                else 0.0
            )
            # A topic score can move a candidate by at most eight HNSW ranks.
            ranked.append((rank - 8.0 * normalized, rank, token_idx))
        ranked.sort()
        selected.extend(token_idx for _, _, token_idx in ranked[: budget - len(selected)])
        return sorted(selected[:budget])

    def _select_hybrid_topic_residual_ranked(
        self,
        candidates: list[int],
        ranked_candidates: list[int],
        ranked_protected: list[int],
        protected_fraction: float,
    ) -> list[int]:
        """Reserve a controlled HNSW prefix, then spend residual budget on topic segments.

        Existing topic schedulers reserve the complete protected prefix, which can
        consume nearly all of a small budget before topic selection runs. This
        variant makes that tradeoff explicit while retaining HNSW order inside
        each selected segment and using rank order for the final fallback.
        """
        budget = self._selection_budget(candidates)
        if budget <= 0:
            return []

        protected_budget = min(
            budget,
            int(round(len(ranked_protected) * protected_fraction)),
        )
        selected = list(ranked_protected[:protected_budget])
        seen = set(selected)
        remaining = [token_idx for token_idx in ranked_candidates if token_idx not in seen]

        topic_fill = self._topic_round_robin_from_ranked(
            remaining, seen, budget - len(selected)
        )
        selected.extend(topic_fill)
        seen.update(topic_fill)

        if len(selected) < budget:
            selected.extend(
                token_idx
                for token_idx in remaining
                if token_idx not in seen
            )
        return sorted(selected[:budget])

    def _topic_ranked_fill(
        self,
        ranked_candidates: list[int],
        budget: int,
        active_segment_ids: set[int] | None = None,
    ) -> list[int]:
        """Fill a budget from topic-ranked segments, then use HNSW rank fallback."""
        if budget <= 0:
            return []
        active = active_segment_ids or {
            segment_id
            for segment_id, score in self.active_scores.items()
            if score > 0.0
        }
        by_segment: dict[int, list[int]] = {}
        inactive: list[int] = []
        for token_idx in ranked_candidates:
            segment_id = self.token_to_segment.get(token_idx)
            if segment_id in active:
                by_segment.setdefault(int(segment_id), []).append(token_idx)
            else:
                inactive.append(token_idx)
        segment_order = sorted(
            by_segment,
            key=lambda segment_id: (-self.active_scores.get(segment_id, 0.0), segment_id),
        )
        selected: list[int] = []
        while len(selected) < budget and segment_order:
            next_order: list[int] = []
            for segment_id in segment_order:
                values = by_segment[segment_id]
                if not values:
                    continue
                selected.append(values.pop(0))
                if len(selected) >= budget:
                    break
                if values:
                    next_order.append(segment_id)
            segment_order = next_order
        if len(selected) < budget:
            selected.extend(inactive[: budget - len(selected)])
        if len(selected) < budget:
            seen = set(selected)
            selected.extend(
                token_idx
                for token_idx in ranked_candidates
                if token_idx not in seen
            )
        return selected[:budget]

    def _select_topic_only_ranked(
        self, candidates: list[int], ranked_candidates: list[int]
    ) -> list[int]:
        return sorted(
            self._topic_ranked_fill(
                ranked_candidates,
                self._selection_budget(candidates),
            )
        )

    def _select_topic_segment_first_ranked(
        self, candidates: list[int], ranked_candidates: list[int]
    ) -> list[int]:
        budget = self._selection_budget(candidates)
        active = {
            segment_id
            for segment_id, score in self.current_topic_scores()
            if score > 0.0
        }
        return sorted(self._topic_ranked_fill(ranked_candidates, budget, active))

    def _select_topic_coverage_ranked(
        self, candidates: list[int], ranked_candidates: list[int]
    ) -> list[int]:
        """Greedily trade topic score against segment coverage."""
        budget = self._selection_budget(candidates)
        if budget <= 0:
            return []
        remaining = list(ranked_candidates)
        selected: list[int] = []
        seen_segments: set[int] = set()
        while remaining and len(selected) < budget:
            best_index = 0
            best_key: tuple[float, int, int] | None = None
            for index, token_idx in enumerate(remaining):
                segment_id = self.token_to_segment.get(token_idx)
                score = self._topic_score(token_idx)
                novelty = 0.25 if segment_id not in seen_segments else 0.0
                key = (-(score + novelty), index, token_idx)
                if best_key is None or key < best_key:
                    best_key = key
                    best_index = index
            token_idx = remaining.pop(best_index)
            selected.append(token_idx)
            segment_id = self.token_to_segment.get(token_idx)
            if segment_id is not None:
                seen_segments.add(segment_id)
        return sorted(selected)

    def _select_topic_contiguous_ranked(
        self, candidates: list[int], ranked_candidates: list[int]
    ) -> list[int]:
        """Prefer locally contiguous token blocks within high-scoring segments."""
        budget = self._selection_budget(candidates)
        if budget <= 0:
            return []
        by_segment: dict[int, list[int]] = {}
        for token_idx in ranked_candidates:
            segment_id = self.token_to_segment.get(token_idx)
            if segment_id is not None and self._topic_score(token_idx) > 0.0:
                by_segment.setdefault(segment_id, []).append(token_idx)
        for values in by_segment.values():
            values.sort()
        order = sorted(
            by_segment,
            key=lambda segment_id: (-self.active_scores.get(segment_id, 0.0), segment_id),
        )
        selected: list[int] = []
        while len(selected) < budget and order:
            next_order: list[int] = []
            for segment_id in order:
                values = by_segment[segment_id]
                if not values:
                    continue
                selected.append(values.pop(0))
                if len(selected) >= budget:
                    break
                if values:
                    next_order.append(segment_id)
            order = next_order
        if len(selected) < budget:
            seen = set(selected)
            selected.extend(
                token_idx
                for token_idx in ranked_candidates
                if token_idx not in seen
            )
        return sorted(selected[:budget])

    def _select_topic_score_fusion_ranked(
        self, candidates: list[int], ranked_candidates: list[int]
    ) -> list[int]:
        budget = self._selection_budget(candidates)
        if budget <= 0:
            return []
        max_score = max(
            (self._topic_score(token_idx) for token_idx in ranked_candidates),
            default=0.0,
        )
        fused: list[tuple[float, int, int]] = []
        for rank, token_idx in enumerate(ranked_candidates):
            normalized = (
                self._topic_score(token_idx) / max_score if max_score > 0.0 else 0.0
            )
            fused.append(
                (rank - self.topic_fusion_weight * normalized, rank, token_idx)
            )
        fused.sort()
        return sorted(token_idx for _, _, token_idx in fused[:budget])

    def _select_topic_confidence_gated_ranked(
        self, candidates: list[int], ranked_candidates: list[int]
    ) -> list[int]:
        scores = [score for _, score in self.current_topic_scores()]
        margin = 0.0
        if len(scores) >= 2 and abs(scores[0]) > 1e-12:
            margin = (scores[0] - scores[1]) / abs(scores[0])
        if margin >= self.topic_confidence_margin:
            return self._select_topic_only_ranked(candidates, ranked_candidates)
        return sorted(self._ranked_subset(candidates, ranked_candidates)[: self._selection_budget(candidates)])

    def _select_topic_chain_ranked(
        self, candidates: list[int], ranked_candidates: list[int]
    ) -> list[int]:
        active = set(self.active_scores)
        expanded = set(active)
        for segment_id in active:
            expanded.update({segment_id - 1, segment_id + 1})
        return sorted(
            self._topic_ranked_fill(
                ranked_candidates,
                self._selection_budget(candidates),
                expanded,
            )
        )

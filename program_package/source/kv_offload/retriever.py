import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Optional, Protocol, Tuple

import torch

from .cpu_cache import CPUKVCache
from .indexer import HierarchicalIndex

logger = logging.getLogger(__name__)


class TokenIndexScheduler(Protocol):
    def select(
        self,
        token_indices: list[int],
        layer_idx: int,
        protected_indices: Optional[list[int]] = None,
        ranked_token_indices: Optional[list[int]] = None,
        ranked_protected_indices: Optional[list[int]] = None,
        ranked_token_indices_by_head: Optional[list[list[int]]] = None,
    ) -> list[int]: ...


@dataclass(frozen=True)
class RetrievedKV:
    keys: torch.Tensor
    values: torch.Tensor
    valid_mask: torch.Tensor
    group_token_indices: list[list[int]]
    per_query_token_indices: list[list[int]]


class KVRetriever:
    """
    Retrieves KV pairs from CPU cache for a given query.
    - Each KV head independently retrieves top-k most similar keys
    - Token indices from all heads are merged (deduplicated)
    - Returns the corresponding KV tensors
    """

    def __init__(
        self,
        cpu_cache: CPUKVCache,
        indexer: HierarchicalIndex,
        top_k_per_head: int = 32,
        trace_callback: Optional[Callable[[int, list[int]], None]] = None,
        token_scheduler: Optional[TokenIndexScheduler] = None,
        candidate_multiplier: int = 1,
    ):
        self.cpu_cache = cpu_cache
        self.indexer = indexer
        self.top_k_per_head = top_k_per_head
        self.trace_callback = trace_callback
        self.token_scheduler = token_scheduler
        self.candidate_multiplier = max(1, int(candidate_multiplier))
        self._perf_stats = self._new_perf_stats()

        self._executor = ThreadPoolExecutor(max_workers=8)
        logger.info(f"KVRetriever initialized: top_k_per_head={top_k_per_head}")

    def retrieve(
        self,
        layer_idx: int,
        query: torch.Tensor,
        num_q_heads: int,
        batch_idx: int = 0,
    ) -> Optional[RetrievedKV]:
        """
        Args:
            query: [1, num_q_heads, 1, head_dim]
        Returns:
            Per-GQA-group KV tensors padded to a common length, plus a validity mask.
        """
        if not self.cpu_cache.has_data(batch_idx):
            return None

        requires_global_index = bool(
            getattr(self.token_scheduler, "requires_global_index", True)
        )
        if requires_global_index and not self.indexer.has_index(layer_idx, batch_idx):
            return None

        retrieve_t0 = time.perf_counter()
        num_kv_heads = self.cpu_cache.num_kv_heads
        n_rep = num_q_heads // num_kv_heads
        returns_all_tokens = bool(
            getattr(self.token_scheduler, "returns_all_tokens", False)
        )

        # Batch all query heads to CPU in one transfer and pre-split per KV head
        query_copy_t0 = time.perf_counter()
        query_gpu = query[0, :, 0, :]
        query_cpu_np = query_gpu.to(
            device="cpu", dtype=torch.float32
        ).contiguous()
        self._perf_stats["query_copy_seconds"] += time.perf_counter() - query_copy_t0
        if query_gpu.device.type == "cuda":
            self._perf_stats["query_d2h_payload_bytes"] += (
                query_gpu.numel() * query_gpu.element_size()
            )

        q_splits = [
            query_cpu_np[i * n_rep : (i + 1) * n_rep] for i in range(num_kv_heads)
        ]

        observe_query = getattr(self.token_scheduler, "observe_query", None)
        if callable(observe_query):
            topic_t0 = time.perf_counter()
            observe_query(layer_idx, q_splits, self.cpu_cache, batch_idx)
            self._perf_stats["topic_identification_seconds"] += (
                time.perf_counter() - topic_t0
            )

        # Search every query head independently, matching Algorithm 2 in HiKV.
        def search_head(kv_head_idx):
            candidate_k = self.top_k_per_head
            if returns_all_tokens:
                _, _, token_indices = self.cpu_cache.get(layer_idx, batch_idx)
                candidate_k = int(token_indices.numel())
            elif self.token_scheduler is not None:
                candidate_k *= self.candidate_multiplier
            rank_candidates = getattr(
                self.token_scheduler, "rank_candidates_per_query", None
            )
            if callable(rank_candidates):
                return rank_candidates(
                    layer_idx=layer_idx,
                    kv_head_idx=kv_head_idx,
                    queries=q_splits[kv_head_idx],
                    top_k=candidate_k,
                    cpu_cache=self.cpu_cache,
                    indexer=self.indexer,
                    batch_idx=batch_idx,
                )
            return self.indexer.search_ranked_per_query(
                layer_idx=layer_idx,
                head_idx=kv_head_idx,
                queries=q_splits[kv_head_idx],
                top_k=candidate_k,
                batch_idx=batch_idx,
            )

        search_t0 = time.perf_counter()
        results = list(self._executor.map(search_head, range(num_kv_heads)))
        self._perf_stats["search_seconds"] += time.perf_counter() - search_t0

        group_token_indices: list[list[int]] = []
        per_query_token_indices: list[list[int]] = []
        expanded_refs = 0
        protected_refs = 0
        scheduler_t0 = time.perf_counter()
        select_per_query = getattr(
            self.token_scheduler, "select_per_query_head", None
        )
        for kv_head_idx, ranked_by_query in enumerate(results):
            group_selected: set[int] = set()
            ranked_by_query = [
                [int(token_idx) for token_idx in ranked]
                for ranked in ranked_by_query
            ]
            for query_in_group, ranked_candidates in enumerate(ranked_by_query):
                expanded_refs += len(ranked_candidates)
                ranked_protected = (
                    ranked_candidates
                    if returns_all_tokens
                    else ranked_candidates[: self.top_k_per_head]
                )
                protected_refs += len(ranked_protected)
                if returns_all_tokens:
                    selected = ranked_candidates
                elif self.token_scheduler is None:
                    selected = ranked_protected
                elif callable(select_per_query):
                    selected = select_per_query(
                        ranked_candidates,
                        layer_idx=layer_idx,
                        budget=self.top_k_per_head,
                        kv_head_idx=kv_head_idx,
                        query_head_idx=kv_head_idx * n_rep + query_in_group,
                        query=q_splits[kv_head_idx][query_in_group],
                        ranked_token_indices_by_head=ranked_by_query,
                    )
                else:
                    selected = self.token_scheduler.select(
                        ranked_candidates,
                        layer_idx=layer_idx,
                        protected_indices=ranked_protected,
                        ranked_token_indices=ranked_candidates,
                        ranked_protected_indices=ranked_protected,
                        ranked_token_indices_by_head=ranked_by_query,
                    )

                candidate_set = set(ranked_candidates)
                selected = list(dict.fromkeys(
                    int(token_idx)
                    for token_idx in selected
                    if int(token_idx) in candidate_set
                ))
                if not returns_all_tokens and len(selected) < self.top_k_per_head:
                    selected_set = set(selected)
                    selected.extend(
                        token_idx
                        for token_idx in ranked_candidates
                        if token_idx not in selected_set
                    )
                if not returns_all_tokens:
                    selected = selected[: self.top_k_per_head]
                per_query_token_indices.append(selected)
                group_selected.update(selected)
            group_token_indices.append(sorted(group_selected))

        if self.token_scheduler is not None:
            self._perf_stats["scheduler_seconds"] += (
                time.perf_counter() - scheduler_t0
            )

        if not any(group_token_indices):
            return None

        retrieve_indices_list = sorted(
            {token_idx for group in group_token_indices for token_idx in group}
        )
        max_group_tokens = max(len(group) for group in group_token_indices)
        self._perf_stats["retrieve_calls"] += 1
        selection_counts = [
            len(selected) for selected in per_query_token_indices
        ]
        previous_events = int(self._perf_stats["query_head_selection_events"])
        self._perf_stats["query_head_selection_events"] += len(selection_counts)
        if not returns_all_tokens:
            self._perf_stats["budget_mismatch_query_selections"] += sum(
                count != self.top_k_per_head for count in selection_counts
            )
        if selection_counts:
            current_min = min(selection_counts)
            current_max = max(selection_counts)
            if previous_events == 0:
                self._perf_stats["min_selected_tokens_per_query"] = current_min
            else:
                self._perf_stats["min_selected_tokens_per_query"] = min(
                    self._perf_stats["min_selected_tokens_per_query"], current_min
                )
            self._perf_stats["max_selected_tokens_per_query"] = max(
                self._perf_stats["max_selected_tokens_per_query"], current_max
            )
        self._perf_stats["selected_per_query_refs"] += sum(
            selection_counts
        )
        self._perf_stats["retrieved_token_refs"] += sum(
            len(group) for group in group_token_indices
        )
        self._perf_stats["protected_token_refs"] += protected_refs
        self._perf_stats["expanded_candidate_refs"] += expanded_refs
        self._perf_stats["padded_token_refs"] += num_kv_heads * max_group_tokens
        if self.trace_callback is not None:
            self.trace_callback(layer_idx, retrieve_indices_list)

        cache_fetch_t0 = time.perf_counter()
        cache_keys, cache_values, cache_indices = self.cpu_cache.get(
            layer_idx, batch_idx
        )
        keys = cache_keys.new_zeros(
            (num_kv_heads, max_group_tokens, self.cpu_cache.head_dim)
        )
        values = cache_values.new_zeros(keys.shape)
        valid_mask = torch.zeros(
            (num_kv_heads, max_group_tokens), dtype=torch.bool
        )
        for kv_head_idx, selected in enumerate(group_token_indices):
            if not selected:
                continue
            selected_tensor = torch.tensor(selected, dtype=torch.long)
            positions = torch.searchsorted(cache_indices, selected_tensor)
            count = len(selected)
            keys[kv_head_idx, :count] = cache_keys[kv_head_idx, positions]
            values[kv_head_idx, :count] = cache_values[kv_head_idx, positions]
            valid_mask[kv_head_idx, :count] = True
        self._perf_stats["cache_fetch_seconds"] += time.perf_counter() - cache_fetch_t0

        # Keep on CPU, cast to float32 for stable CPU attention computation
        postprocess_t0 = time.perf_counter()
        if keys.dtype != torch.float32:
            keys = keys.to(dtype=torch.float32)
            values = values.to(dtype=torch.float32)

        # [num_kv_heads, ...] -> [num_q_heads, ...]
        if n_rep > 1:
            keys = keys.repeat_interleave(n_rep, dim=0)
            values = values.repeat_interleave(n_rep, dim=0)
            valid_mask = valid_mask.repeat_interleave(n_rep, dim=0)
        self._perf_stats["postprocess_seconds"] += (
            time.perf_counter() - postprocess_t0
        )
        self._perf_stats["total_retrieve_seconds"] += time.perf_counter() - retrieve_t0

        # [1, num_q_heads, num_retrieved, head_dim] — stays on CPU
        return RetrievedKV(
            keys=keys.unsqueeze(0),
            values=values.unsqueeze(0),
            valid_mask=valid_mask.unsqueeze(0),
            group_token_indices=group_token_indices,
            per_query_token_indices=per_query_token_indices,
        )

    def update_top_k(self, new_top_k: int):
        self.top_k_per_head = new_top_k
        logger.info(f"Updated top_k_per_head to {new_top_k}")

    def set_trace_callback(
        self, callback: Optional[Callable[[int, list[int]], None]]
    ) -> None:
        self.trace_callback = callback

    def set_token_scheduler(
        self,
        scheduler: Optional[TokenIndexScheduler],
        candidate_multiplier: int = 1,
    ) -> None:
        self.token_scheduler = scheduler
        self.candidate_multiplier = max(1, int(candidate_multiplier))

    def requires_global_index(self) -> bool:
        return bool(getattr(self.token_scheduler, "requires_global_index", True))

    @staticmethod
    def _new_perf_stats() -> dict[str, float]:
        return {
            "retrieve_calls": 0,
            "retrieved_token_refs": 0,
            "selected_per_query_refs": 0,
            "query_head_selection_events": 0,
            "budget_mismatch_query_selections": 0,
            "min_selected_tokens_per_query": 0,
            "max_selected_tokens_per_query": 0,
            "protected_token_refs": 0,
            "expanded_candidate_refs": 0,
            "padded_token_refs": 0,
            "query_copy_seconds": 0.0,
            "query_d2h_payload_bytes": 0,
            "search_seconds": 0.0,
            "scheduler_seconds": 0.0,
            "topic_identification_seconds": 0.0,
            "cache_fetch_seconds": 0.0,
            "postprocess_seconds": 0.0,
            "total_retrieve_seconds": 0.0,
        }

    def reset_perf_stats(self) -> None:
        self._perf_stats = self._new_perf_stats()

    def get_perf_stats(self) -> dict[str, float]:
        stats = dict(self._perf_stats)
        calls = max(1, int(stats["retrieve_calls"]))
        stats["mean_retrieved_tokens_per_call"] = (
            stats["retrieved_token_refs"] / calls
        )
        stats["mean_selected_tokens_per_query_ref_call"] = (
            stats["selected_per_query_refs"] / calls
        )
        stats["mean_expanded_candidates_per_call"] = (
            stats["expanded_candidate_refs"] / calls
        )
        stats["mean_total_retrieve_seconds_per_call"] = (
            stats["total_retrieve_seconds"] / calls
        )
        return stats

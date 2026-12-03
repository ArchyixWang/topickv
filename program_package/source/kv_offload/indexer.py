import logging
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import hnswlib
import numpy as np
import torch

logger = logging.getLogger(__name__)


@dataclass
class BucketEntry:
    hnsw: hnswlib.Index
    num_tokens: int


@dataclass(frozen=True)
class LayerIndexBuildResult:
    cache_hit: bool
    fingerprint_seconds: float
    build_seconds: float
    fingerprint_input_bytes: int


@dataclass
class CachedLayerIndices:
    fingerprint: str
    indices: Dict[int, "LayerHeadIndex"]


class LayerHeadIndex:
    def __init__(
        self,
        keys: torch.Tensor,
        token_indices: torch.Tensor,
        num_buckets: int = 10,
        M: int = 16,
        ef_construction: int = 100,
        ef_search: int = 50,
        random_seed: int = 100,
        num_threads: int = 1,
    ):
        """
        Args:
            keys: [num_tokens, head_dim]
            token_indices: [num_tokens]
            num_buckets: number of norm-based buckets
            M/ef_construction/ef_search: HNSW parameters
        """
        self.ef_search = ef_search
        self.num_threads = num_threads
        self.buckets: List[BucketEntry] = []
        self.norm_ranges: List[Tuple[float, float]] = []

        head_dim = keys.shape[1]
        keys_cpu = keys.cpu()
        token_indices_cpu = token_indices.cpu()

        norms = torch.norm(keys_cpu, p=2, dim=-1)
        def build_hnsw(
            bucket_keys: torch.Tensor, bucket_indices: torch.Tensor
        ) -> BucketEntry:
            n = bucket_keys.size(0)
            index = hnswlib.Index(space="ip", dim=head_dim)
            index.init_index(
                max_elements=n,
                ef_construction=ef_construction,
                M=M,
                random_seed=random_seed,
            )
            index.set_num_threads(num_threads)
            index.set_ef(ef_search)

            keys_np = bucket_keys.float().numpy()
            keys_np /= np.linalg.norm(keys_np, axis=1, keepdims=True).clip(min=1e-12)

            # Pass token positions as ids so knn_query returns token positions directly
            index.add_items(
                keys_np,
                bucket_indices.numpy().astype(np.int64),
                num_threads=num_threads,
            )
            return BucketEntry(hnsw=index, num_tokens=n)

        # HiKV Algorithm 1 uses per-head quantile boundaries, not equal-width
        # norm ranges. Quantiles keep the HNSW subindices balanced when the
        # key-norm distribution is skewed.
        quantiles = torch.linspace(0.0, 1.0, num_buckets + 1)
        edges = torch.quantile(norms.float(), quantiles)
        bucket_ids = torch.bucketize(norms, edges[1:-1])
        for i in range(num_buckets):
            idx = torch.nonzero(bucket_ids == i, as_tuple=False).squeeze(-1)
            if idx.numel() > 0:
                self.buckets.append(build_hnsw(keys_cpu[idx], token_indices_cpu[idx]))
                self.norm_ranges.append((edges[i].item(), edges[i + 1].item()))

    def search_ranked_per_query(
        self, queries: torch.Tensor, top_k: int
    ) -> List[List[int]]:
        """
        Args:
            queries: [n_queries, head_dim] on CPU (batch of q heads for this KV head)
        Returns:
            One exact Top-k list per query head, ranked by approximate inner product.
        """
        if queries.ndim != 2:
            raise ValueError("queries must have shape [n_queries, head_dim]")
        if top_k <= 0:
            return [[] for _ in range(queries.size(0))]

        queries_np = queries.float().numpy()
        queries_np /= np.linalg.norm(queries_np, axis=1, keepdims=True).clip(min=1e-12)

        mid_norms = [(lo + hi) / 2.0 for lo, hi in self.norm_ranges]
        total_weight = sum(mid_norms)
        if total_weight <= 0.0:
            mid_norms = [1.0 for _ in self.buckets]
            total_weight = float(len(mid_norms))
        token_scores: List[Dict[int, float]] = [
            {} for _ in range(queries_np.shape[0])
        ]

        for bucket, mid_norm in zip(self.buckets, mid_norms):
            k = max(1, round(top_k * mid_norm / total_weight))
            k = min(k, bucket.num_tokens)
            # batch knn_query: labels shape [n_queries, k], releases GIL internally
            labels, distances = bucket.hnsw.knn_query(
                queries_np, k=k, num_threads=self.num_threads
            )
            for query_idx, (query_labels, query_distances) in enumerate(
                zip(labels, distances)
            ):
                for label, distance in zip(query_labels, query_distances):
                    token_idx = int(label)
                    # hnswlib IP distance is 1 - cosine for normalized vectors.
                    # HiKV re-scores across norm buckets with midpoint * cosine.
                    score = float(mid_norm) * (1.0 - float(distance))
                    previous = token_scores[query_idx].get(token_idx)
                    if previous is None or score > previous:
                        token_scores[query_idx][token_idx] = score

        return [
            [
                token_idx
                for token_idx, _ in sorted(
                    scores.items(), key=lambda item: (-item[1], item[0])
                )[:top_k]
            ]
            for scores in token_scores
        ]

    def search_ranked(self, queries: torch.Tensor, top_k: int) -> List[int]:
        """Return the rank-preserving union of independent per-query Top-k lists."""
        ranked_by_query = self.search_ranked_per_query(queries, top_k)
        rank_keys: Dict[int, Tuple[int, int, int]] = {}
        for query_idx, ranked in enumerate(ranked_by_query):
            for rank, token_idx in enumerate(ranked):
                key = (rank, query_idx, token_idx)
                if token_idx not in rank_keys or key < rank_keys[token_idx]:
                    rank_keys[token_idx] = key
        return [
            token_idx
            for token_idx, _ in sorted(rank_keys.items(), key=lambda item: item[1])
        ]

    def search(self, queries: torch.Tensor, top_k: int) -> torch.Tensor:
        """
        Args:
            queries: [n_queries, head_dim] on CPU (batch of q heads for this KV head)
        Returns:
            token_indices: union of top-k results across all queries
        """
        return torch.tensor(sorted(self.search_ranked(queries, top_k)), dtype=torch.long)

    def get_num_buckets(self) -> int:
        return len(self.buckets)

    def get_bucket_num_tokens(self) -> List[int]:
        return [b.num_tokens for b in self.buckets]

    def get_index_size_bytes(self) -> int:
        return sum(int(bucket.hnsw.index_file_size()) for bucket in self.buckets)


class HierarchicalIndex:
    """
    Builds a two-level hierarchical index for each KV head independently.
    - Level 1: partition keys into buckets by L2 norm
    - Level 2: build an HNSW cosine similarity index within each bucket
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        num_norm_buckets: int = 10,
        M: int = 16,
        ef_construction: int = 100,
        ef_search: int = 50,
        random_seed: int = 100,
        num_threads: int = 1,
        build_workers: int = 1,
        device: str = "cpu",
    ):
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.num_norm_buckets = num_norm_buckets
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.random_seed = random_seed
        self.num_threads = num_threads
        self.build_workers = max(1, int(build_workers))
        self.device = device

        # {batch_idx: {layer_idx: {head_idx: LayerHeadIndex}}}
        self.indices: Dict[int, Dict[int, Dict[int, LayerHeadIndex]]] = {}
        # Bounded to the most recent prefix for each batch/layer pair.
        self._reuse_cache: Dict[Tuple[int, int], CachedLayerIndices] = {}

        logger.info(
            f"HierarchicalIndex initialized: {num_layers} layers, "
            f"{num_kv_heads} heads, {num_norm_buckets} norm buckets, "
            f"M={M}, ef_construction={ef_construction}, ef_search={ef_search}, "
            f"random_seed={random_seed}, num_threads={num_threads}, "
            f"build_workers={self.build_workers}"
        )

    def _create_index(
        self, keys: torch.Tensor, token_indices: torch.Tensor
    ) -> LayerHeadIndex:
        return LayerHeadIndex(
            keys=keys,
            token_indices=token_indices,
            num_buckets=self.num_norm_buckets,
            M=self.M,
            ef_construction=self.ef_construction,
            ef_search=self.ef_search,
            random_seed=self.random_seed,
            num_threads=self.num_threads,
        )

    def build_index(
        self,
        layer_idx: int,
        head_idx: int,
        keys: torch.Tensor,
        token_indices: torch.Tensor,
        batch_idx: int = 0,
    ):
        """
        Args:
            keys: [num_tokens, head_dim]
            token_indices: [num_tokens]
        """
        index = self._create_index(keys, token_indices)
        self.indices.setdefault(batch_idx, {}).setdefault(layer_idx, {})[head_idx] = (
            index
        )

    def build_layer_indices(
        self,
        layer_idx: int,
        keys: torch.Tensor,
        token_indices: torch.Tensor,
        batch_idx: int = 0,
        reuse: bool = False,
        reuse_identity: Optional[str] = None,
    ) -> LayerIndexBuildResult:
        """Build each KV-head index independently, optionally in parallel."""

        if keys.size(0) != self.num_kv_heads:
            raise ValueError(
                f"Expected {self.num_kv_heads} KV heads, found {keys.size(0)}"
            )

        fingerprint = ""
        fingerprint_seconds = 0.0
        fingerprint_input_bytes = 0
        cache_key = (batch_idx, layer_idx)
        if reuse:
            fingerprint_t0 = time.perf_counter()
            if reuse_identity is None:
                fingerprint, fingerprint_input_bytes = self._fingerprint_layer(
                    keys, token_indices
                )
            else:
                fingerprint = f"content:{reuse_identity}"
            fingerprint_seconds = time.perf_counter() - fingerprint_t0
            cached = self._reuse_cache.get(cache_key)
            if cached is not None and cached.fingerprint == fingerprint:
                self.indices.setdefault(batch_idx, {})[layer_idx] = cached.indices
                return LayerIndexBuildResult(
                    cache_hit=True,
                    fingerprint_seconds=fingerprint_seconds,
                    build_seconds=0.0,
                    fingerprint_input_bytes=fingerprint_input_bytes,
                )

        def build_head(head_idx: int) -> tuple[int, LayerHeadIndex]:
            return head_idx, self._create_index(keys[head_idx], token_indices)

        build_t0 = time.perf_counter()
        head_indices = range(self.num_kv_heads)
        if self.build_workers == 1:
            built = [build_head(head_idx) for head_idx in head_indices]
        else:
            with ThreadPoolExecutor(
                max_workers=min(self.build_workers, self.num_kv_heads)
            ) as executor:
                built = list(executor.map(build_head, head_indices))

        layer_indices = self.indices.setdefault(batch_idx, {}).setdefault(
            layer_idx, {}
        )
        layer_indices.clear()
        layer_indices.update(built)
        build_seconds = time.perf_counter() - build_t0
        if reuse:
            self._reuse_cache[cache_key] = CachedLayerIndices(
                fingerprint=fingerprint,
                indices=layer_indices,
            )
        return LayerIndexBuildResult(
            cache_hit=False,
            fingerprint_seconds=fingerprint_seconds,
            build_seconds=build_seconds,
            fingerprint_input_bytes=fingerprint_input_bytes,
        )

    @staticmethod
    def _fingerprint_layer(
        keys: torch.Tensor, token_indices: torch.Tensor
    ) -> tuple[str, int]:
        if keys.device.type != "cpu" or token_indices.device.type != "cpu":
            raise ValueError("Index reuse fingerprints require CPU tensors")

        keys_bytes = keys.detach().contiguous().view(torch.uint8).numpy()
        indices_bytes = token_indices.detach().contiguous().view(torch.uint8).numpy()
        digest = hashlib.sha256()
        digest.update(str(tuple(keys.shape)).encode("ascii"))
        digest.update(str(keys.dtype).encode("ascii"))
        digest.update(memoryview(keys_bytes))
        digest.update(str(tuple(token_indices.shape)).encode("ascii"))
        digest.update(str(token_indices.dtype).encode("ascii"))
        digest.update(memoryview(indices_bytes))
        input_bytes = keys.numel() * keys.element_size()
        input_bytes += token_indices.numel() * token_indices.element_size()
        return digest.hexdigest(), input_bytes

    def search(
        self,
        layer_idx: int,
        head_idx: int,
        queries: torch.Tensor,
        top_k: int,
        batch_idx: int = 0,
    ) -> torch.Tensor:
        """
        Args:
            queries: [n_queries, head_dim] on CPU
        Returns:
            token_indices: [<=top_k]
        """
        return self.indices[batch_idx][layer_idx][head_idx].search(queries, top_k)

    def search_ranked(
        self,
        layer_idx: int,
        head_idx: int,
        queries: torch.Tensor,
        top_k: int,
        batch_idx: int = 0,
    ) -> List[int]:
        """
        Args:
            queries: [n_queries, head_dim] on CPU
        Returns:
            token indices ranked by approximate similarity
        """
        return self.indices[batch_idx][layer_idx][head_idx].search_ranked(
            queries, top_k
        )

    def search_ranked_per_query(
        self,
        layer_idx: int,
        head_idx: int,
        queries: torch.Tensor,
        top_k: int,
        batch_idx: int = 0,
    ) -> List[List[int]]:
        """Return an independent ranked Top-k list for every query head."""
        return self.indices[batch_idx][layer_idx][head_idx].search_ranked_per_query(
            queries, top_k
        )

    def has_index(self, layer_idx: int, batch_idx: int = 0) -> bool:
        return batch_idx in self.indices and layer_idx in self.indices[batch_idx]

    def clear(
        self,
        batch_idx: Optional[int] = None,
        preserve_reuse_cache: bool = False,
    ):
        if batch_idx is not None:
            self.indices.pop(batch_idx, None)
            if not preserve_reuse_cache:
                for key in [
                    key for key in self._reuse_cache if key[0] == batch_idx
                ]:
                    self._reuse_cache.pop(key, None)
        else:
            self.indices.clear()
            if not preserve_reuse_cache:
                self._reuse_cache.clear()

    def get_reuse_cache_entries(self) -> int:
        return len(self._reuse_cache)

    def get_reuse_cache_size_bytes(self) -> int:
        return sum(
            head_index.get_index_size_bytes()
            for cached in self._reuse_cache.values()
            for head_index in cached.indices.values()
        )

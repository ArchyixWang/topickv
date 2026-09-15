import logging
import math
import time
from typing import Literal, Optional

import torch

try:
    import flashinfer

    _HAS_FLASHINFER = True
except ModuleNotFoundError:
    flashinfer = None
    _HAS_FLASHINFER = False

from .cpu_cache import CPUKVCache
from .gpu_cache import GPUKVCache
from .indexer import HierarchicalIndex
from .retriever import KVRetriever

# log2(e): converts natural log LSE to log2 base, aligning with flashinfer.merge_state
_LOG2E = math.log2(math.e)

logger = logging.getLogger(__name__)


def _flashinfer_supported(device: torch.device) -> bool:
    """Return whether this device can build FlashInfer's sm75 kernels."""
    if not _HAS_FLASHINFER or torch.device(device).type != "cuda":
        return False
    return torch.cuda.get_device_capability(device) >= (7, 5)


def _merge_state_torch(
    o_gpu: torch.Tensor,
    lse_gpu: torch.Tensor,
    o_cpu: torch.Tensor,
    lse_cpu: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    lse_merged = torch.logaddexp(lse_gpu, lse_cpu)
    gpu_weight = torch.exp(lse_gpu - lse_merged).unsqueeze(-1)
    cpu_weight = torch.exp(lse_cpu - lse_merged).unsqueeze(-1)
    output = (gpu_weight * o_gpu.float() + cpu_weight * o_cpu.float()).to(o_gpu.dtype)
    return output, lse_merged


class HybridKVCacheManager:
    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        max_batch_size: int = 1,
        max_seq_len: int = 8192,
        dtype: torch.dtype = torch.float32,
        device: torch.device = torch.device("cuda"),
        offload_ratio: float = 0.9,
        top_k_per_head: int = 8,
        num_norm_buckets: int = 10,
        hnsw_M: int = 16,
        hnsw_ef_construction: int = 100,
        hnsw_ef_search: int = 50,
        hnsw_random_seed: int = 100,
        hnsw_num_threads: int = 1,
        hnsw_build_workers: int = 1,
        hnsw_reuse_cache: bool = False,
    ):
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.dtype = dtype
        self.device = device
        self.offload_ratio = offload_ratio
        self.top_k_per_head = top_k_per_head
        self.hnsw_reuse_cache = bool(hnsw_reuse_cache)

        self.gpu_cache = GPUKVCache(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            max_batch_size=max_batch_size,
            max_seq_len=max_seq_len,
            dtype=dtype,
            device=device,
        )

        self.cpu_cache = CPUKVCache(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            pin_memory=True,
        )

        self.indexer = HierarchicalIndex(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            num_norm_buckets=num_norm_buckets,
            M=hnsw_M,
            ef_construction=hnsw_ef_construction,
            ef_search=hnsw_ef_search,
            random_seed=hnsw_random_seed,
            num_threads=hnsw_num_threads,
            build_workers=hnsw_build_workers,
            device="cpu",
        )

        self.retriever = KVRetriever(
            cpu_cache=self.cpu_cache,
            indexer=self.indexer,
            top_k_per_head=top_k_per_head,
        )
        self._perf_stats = self._new_perf_stats()

        self.is_offloaded = False

        logger.info(
            f"HybridKVCacheManager initialized:\n"
            f"  Layers: {num_layers}, KV Heads: {num_kv_heads}, Head Dim: {head_dim}\n"
            f"  Max Seq Len: {max_seq_len}, Offload Ratio: {offload_ratio}\n"
            f"  Top-k per head: {top_k_per_head}, HNSW M={hnsw_M}, "
            f"ef_search={hnsw_ef_search}, random_seed={hnsw_random_seed}, "
            f"num_threads={hnsw_num_threads}, build_workers={hnsw_build_workers}, "
            f"reuse_cache={self.hnsw_reuse_cache}, "
            f"num_norm_buckets={num_norm_buckets}"
        )

    def prefill(
        self,
        layer_idx: int,
        query: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        batch_idx: int = 0,
    ) -> torch.Tensor:
        """
        Args:
            query: [batch_size, num_q_heads, seq_len, head_dim]
            key_states: [batch_size, num_kv_heads, seq_len, head_dim]
            value_states: [batch_size, num_kv_heads, seq_len, head_dim]
        Returns:
            attn_output: [1, seq_len, num_q_heads, head_dim]
        """
        self.gpu_cache.update(layer_idx, key_states, value_states, batch_idx)
        attn_output, _ = self.gpu_cache.compute_attention(
            layer_idx=layer_idx,
            query=query,
            is_prefill=True,
            batch_idx=batch_idx,
        )
        return attn_output

    def _select_offload_indices(
        self,
        seq_len: int,
        eligible_seq_len: Optional[int],
        strategy: Literal["middle", "random", "first"],
    ) -> torch.Tensor:
        eligible_tokens = (
            seq_len
            if eligible_seq_len is None
            else min(max(int(eligible_seq_len), 0), seq_len)
        )
        num_offload = int(eligible_tokens * self.offload_ratio)
        if num_offload == 0:
            return torch.empty(0, dtype=torch.long)
        if strategy == "middle":
            start_idx = (eligible_tokens - num_offload) // 2
            return torch.arange(
                start_idx, start_idx + num_offload, dtype=torch.long
            )
        if strategy == "random":
            return torch.randperm(eligible_tokens)[:num_offload].sort()[0]
        if strategy == "first":
            return torch.arange(num_offload, dtype=torch.long)
        raise ValueError(f"Unknown offload strategy: {strategy}")

    def trigger_offload(
        self,
        strategy: Literal["middle", "random", "first"] = "middle",
        batch_idx: int = 0,
        eligible_seq_len: Optional[int] = None,
        index_reuse_identity: Optional[str] = None,
    ):
        logger.info(
            "Triggering offload with strategy=%s, eligible_seq_len=%s",
            strategy,
            eligible_seq_len,
        )
        self._perf_stats["offload_calls"] += 1

        reference_seq_len = self.gpu_cache.get_seq_len(0, batch_idx)
        reference_indices = self._select_offload_indices(
            seq_len=reference_seq_len,
            eligible_seq_len=eligible_seq_len,
            strategy=strategy,
        )
        prepare_offload = getattr(
            self.retriever.token_scheduler, "prepare_offload", None
        )
        if callable(prepare_offload) and reference_indices.numel() > 0:
            prepare_offload(reference_indices.cpu(), batch_idx=batch_idx)

        requires_global_index = self.retriever.requires_global_index()

        for layer_idx in range(self.num_layers):
            seq_len = self.gpu_cache.get_seq_len(layer_idx, batch_idx)

            if seq_len == 0:
                continue

            eligible_tokens = (
                seq_len
                if eligible_seq_len is None
                else min(max(int(eligible_seq_len), 0), seq_len)
            )
            num_offload = int(eligible_tokens * self.offload_ratio)
            self._perf_stats["offload_eligible_token_refs"] += eligible_tokens
            self._perf_stats["offload_selected_token_refs"] += num_offload

            offload_indices = self._select_offload_indices(
                seq_len=seq_len,
                eligible_seq_len=eligible_seq_len,
                strategy=strategy,
            )
            if offload_indices.numel() == 0:
                continue

            full_keys, full_values = self.gpu_cache.get(layer_idx, batch_idx)
            # [1, num_kv_heads, seq_len, head_dim]

            offload_keys = full_keys[
                0, :, offload_indices, :
            ]  # [heads, num_offload, dim]
            offload_values = full_values[0, :, offload_indices, :]

            # Preprocess on CPU to ensure cpu_cache and index use identical data
            d2h_t0 = time.perf_counter()
            offload_keys_cpu = offload_keys.to(device="cpu", dtype=self.dtype)
            offload_values_cpu = offload_values.to(device="cpu", dtype=self.dtype)
            if offload_keys.device.type == "cuda":
                self._perf_stats["offload_gather_d2h_seconds"] += (
                    time.perf_counter() - d2h_t0
                )
                self._perf_stats["offload_d2h_payload_bytes"] += (
                    offload_keys.numel() * offload_keys.element_size()
                    + offload_values.numel() * offload_values.element_size()
                )
            offload_indices_cpu = offload_indices.cpu()

            cache_store_t0 = time.perf_counter()
            self.cpu_cache.store(
                layer_idx=layer_idx,
                keys=offload_keys_cpu,
                values=offload_values_cpu,
                token_indices=offload_indices_cpu,
                batch_idx=batch_idx,
            )
            self._perf_stats["cpu_cache_store_seconds"] += (
                time.perf_counter() - cache_store_t0
            )
            self.gpu_cache.mark_offloaded(layer_idx, offload_indices, batch_idx)

            register_layer_keys = getattr(
                self.retriever.token_scheduler, "register_layer_keys", None
            )
            if callable(register_layer_keys):
                register_layer_keys(
                    layer_idx,
                    offload_keys_cpu,
                    offload_indices_cpu,
                    batch_idx=batch_idx,
                )

            if not requires_global_index:
                continue

            index_result = self.indexer.build_layer_indices(
                layer_idx=layer_idx,
                keys=offload_keys_cpu,
                token_indices=offload_indices_cpu,
                batch_idx=batch_idx,
                reuse=self.hnsw_reuse_cache,
                reuse_identity=index_reuse_identity,
            )
            self._perf_stats["index_fingerprint_seconds"] += (
                index_result.fingerprint_seconds
            )
            self._perf_stats["index_fingerprint_input_bytes"] += (
                index_result.fingerprint_input_bytes
            )
            if index_result.cache_hit:
                self._perf_stats["index_cache_hit_layers"] += 1
                self._perf_stats["index_build_calls_avoided"] += self.num_kv_heads
            else:
                if self.hnsw_reuse_cache:
                    self._perf_stats["index_cache_miss_layers"] += 1
                self._perf_stats["index_build_seconds"] += index_result.build_seconds
                self._perf_stats["index_build_calls"] += self.num_kv_heads
                self._perf_stats["index_input_bytes"] += (
                    offload_keys_cpu.numel() * offload_keys_cpu.element_size()
                    + self.num_kv_heads
                    * offload_indices_cpu.numel()
                    * offload_indices_cpu.element_size()
                )

        self.is_offloaded = True
        cpu_memory = self.cpu_cache.get_memory_usage_mb()
        logger.info(f"Offload completed. CPU cache size: {cpu_memory:.2f} MB")

    def decode(
        self,
        layer_idx: int,
        query: torch.Tensor,
        num_q_heads: int,
        batch_idx: int = 0,
    ) -> torch.Tensor:
        """
        Args:
            query: [batch_size, num_q_heads, 1, head_dim]
            num_q_heads: query heads数量（GQA时 > num_kv_heads）
        Returns:
            output: [batch_size, num_q_heads, 1, head_dim]
        """
        if not self.is_offloaded:
            output, _ = self.gpu_cache.compute_attention(
                layer_idx=layer_idx,
                query=query,
                is_prefill=False,
                batch_idx=batch_idx,
                return_lse=False,
            )
            return output

        o_gpu, lse_gpu = self.gpu_cache.compute_attention(
            layer_idx=layer_idx,
            query=query,
            is_prefill=False,
            batch_idx=batch_idx,
            return_lse=True,
        )
        # o_gpu:   [1, 1, num_q_heads, head_dim]
        # lse_gpu: [1, num_q_heads, 1]

        retrieved = self.retriever.retrieve(
            layer_idx=layer_idx,
            query=query,
            num_q_heads=num_q_heads,
            batch_idx=batch_idx,
        )

        if retrieved is None:
            return o_gpu

        keys = retrieved.keys
        values = retrieved.values
        valid_mask = retrieved.valid_mask

        # keys/values: [1, num_q_heads, num_retrieved, head_dim] — on CPU, float32
        scale = 1.0 / (self.head_dim**0.5)
        # Move only query to CPU for attention computation
        q = query[0, :, 0, :].to(
            device="cpu", dtype=torch.float32
        )  # [num_q_heads, head_dim]
        k = keys[0]  # [num_q_heads, num_retrieved, head_dim]
        v = values[0]  # [num_q_heads, num_retrieved, head_dim]

        scores = (q.unsqueeze(1) @ k.transpose(1, 2)).squeeze(1) * scale
        # [num_q_heads, num_retrieved]
        scores = scores.masked_fill(~valid_mask[0], float("-inf"))
        max_s = scores.max(dim=-1, keepdim=True).values  # [num_q_heads, 1]
        exp_shifted = torch.exp(scores - max_s)
        sum_exp = exp_shifted.sum(dim=-1, keepdim=True)  # [num_q_heads, 1]
        attn_w = exp_shifted / sum_exp  # [num_q_heads, num_retrieved]

        # Attention output and LSE computed on CPU, then move small results to GPU
        o_cpu_host = (attn_w.unsqueeze(1) @ v).squeeze(1).unsqueeze(0)
        lse_cpu_host = (max_s + torch.log(sum_exp)).squeeze(-1)
        flashinfer_supported = _flashinfer_supported(self.device)
        if flashinfer_supported:
            lse_cpu_host = lse_cpu_host * _LOG2E
        lse_cpu_host = lse_cpu_host.unsqueeze(0)
        if torch.device(self.device).type == "cuda":
            self._perf_stats["decode_result_h2d_payload_bytes"] += (
                o_cpu_host.numel() * o_cpu_host.element_size()
                + lse_cpu_host.numel() * lse_cpu_host.element_size()
            )
        o_cpu = o_cpu_host.to(
            device=self.device, dtype=o_gpu.dtype, non_blocking=True
        )
        lse_cpu = lse_cpu_host.to(device=self.device, non_blocking=True)
        # o_cpu: [1, num_q_heads, head_dim]
        # lse_cpu: [1, num_q_heads]

        if flashinfer_supported:
            o_merged, _ = flashinfer.merge_state(
                o_gpu.squeeze(1),  # [1, num_q_heads, head_dim]
                lse_gpu.squeeze(2).float(),  # [1, num_q_heads]
                o_cpu,
                lse_cpu,
            )
        else:
            o_merged, _ = _merge_state_torch(
                o_gpu.squeeze(1),  # [1, num_q_heads, head_dim]
                lse_gpu.squeeze(2).float(),  # [1, num_q_heads]
                o_cpu,
                lse_cpu.float(),
            )
        return o_merged.unsqueeze(1)

    def append_kv(
        self,
        layer_idx: int,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        batch_idx: int = 0,
    ):
        """
        Args:
            key_states: [batch_size, num_kv_heads, 1, head_dim]
            value_states: [batch_size, num_kv_heads, 1, head_dim]
        """
        self.gpu_cache.update(layer_idx, key_states, value_states, batch_idx)

    def clear(
        self,
        batch_idx: Optional[int] = None,
        preserve_index_cache: bool = False,
    ):
        self.gpu_cache.clear(batch_idx)
        self.cpu_cache.clear(batch_idx)
        self.indexer.clear(
            batch_idx, preserve_reuse_cache=preserve_index_cache
        )
        clear_scheduler = getattr(self.retriever.token_scheduler, "clear", None)
        if callable(clear_scheduler):
            clear_scheduler(batch_idx)
        self.is_offloaded = False
        logger.info(
            "Cache cleared (preserve_index_cache=%s)", preserve_index_cache
        )

    @staticmethod
    def _new_perf_stats() -> dict[str, float]:
        return {
            "offload_calls": 0,
            "offload_eligible_token_refs": 0,
            "offload_selected_token_refs": 0,
            "offload_gather_d2h_seconds": 0.0,
            "offload_d2h_payload_bytes": 0,
            "cpu_cache_store_seconds": 0.0,
            "index_build_seconds": 0.0,
            "index_build_calls": 0,
            "index_input_bytes": 0,
            "index_fingerprint_seconds": 0.0,
            "index_fingerprint_input_bytes": 0,
            "index_cache_hit_layers": 0,
            "index_cache_miss_layers": 0,
            "index_build_calls_avoided": 0,
            "decode_result_h2d_payload_bytes": 0,
        }

    def reset_perf_stats(self) -> None:
        self._perf_stats = self._new_perf_stats()
        self.retriever.reset_perf_stats()

    def set_prefill_hidden_states(
        self, hidden_states: torch.Tensor, batch_idx: int = 0
    ) -> None:
        setter = getattr(
            self.retriever.token_scheduler, "set_prefill_hidden_states", None
        )
        if callable(setter):
            setter(hidden_states, batch_idx=batch_idx)

    def set_decode_hidden_state(
        self, hidden_states: torch.Tensor, batch_idx: int = 0
    ) -> None:
        setter = getattr(
            self.retriever.token_scheduler, "set_decode_hidden_state", None
        )
        if callable(setter):
            setter(hidden_states, batch_idx=batch_idx)

    def get_offload_perf_stats(self) -> dict[str, float]:
        stats = dict(self._perf_stats)
        stats["index_reuse_cache_entries"] = self.indexer.get_reuse_cache_entries()
        stats["index_reuse_cache_size_bytes"] = (
            self.indexer.get_reuse_cache_size_bytes()
        )
        return stats

    def get_pcie_transfer_stats(self) -> dict[str, float]:
        query_d2h_bytes = int(
            self.retriever.get_perf_stats().get("query_d2h_payload_bytes", 0)
        )
        offload_d2h_bytes = int(self._perf_stats["offload_d2h_payload_bytes"])
        result_h2d_bytes = int(
            self._perf_stats["decode_result_h2d_payload_bytes"]
        )
        return {
            "accounting_basis": "source_tensor_numel_x_element_size",
            "offload_d2h_payload_bytes": offload_d2h_bytes,
            "decode_query_d2h_payload_bytes": query_d2h_bytes,
            "decode_result_h2d_payload_bytes": result_h2d_bytes,
            "total_d2h_payload_bytes": offload_d2h_bytes + query_d2h_bytes,
            "total_h2d_payload_bytes": result_h2d_bytes,
            "total_payload_bytes": offload_d2h_bytes
            + query_d2h_bytes
            + result_h2d_bytes,
        }

    def get_seq_len(self, layer_idx: int, batch_idx: int = 0) -> int:
        return self.gpu_cache.get_seq_len(batch_idx=batch_idx, layer_idx=layer_idx)

    def get_statistics(self, batch_idx: int = 0) -> dict:
        stats = {
            "is_offloaded": self.is_offloaded,
            "layers": {},
        }

        for layer_idx in range(self.num_layers):
            seq_len = self.gpu_cache.get_seq_len(layer_idx, batch_idx)
            num_gpu = self.gpu_cache.get_num_valid_tokens(layer_idx, batch_idx)
            num_cpu = self.cpu_cache.get_num_tokens(batch_idx)

            stats["layers"][layer_idx] = {
                "total_tokens": seq_len,
                "gpu_tokens": num_gpu,
                "cpu_tokens": num_cpu,
                "offload_ratio": num_cpu / seq_len if seq_len > 0 else 0,
            }

        stats["cpu_memory_mb"] = self.cpu_cache.get_memory_usage_mb()

        return stats

    def print_statistics(self, batch_idx: int = 0):
        stats = self.get_statistics(batch_idx)

        print("\n" + "=" * 60)
        print("KV Cache Statistics")
        print("=" * 60)
        print(f"Offload Status: {'Enabled' if stats['is_offloaded'] else 'Disabled'}")
        print(f"CPU Memory Usage: {stats['cpu_memory_mb']:.2f} MB")
        print("\nPer-Layer Breakdown:")
        print(f"{'Layer':<8} {'Total':<8} {'GPU':<8} {'CPU':<8} {'Offload%':<10}")
        print("-" * 60)

        for layer_idx, layer_stats in stats["layers"].items():
            print(
                f"{layer_idx:<8} "
                f"{layer_stats['total_tokens']:<8} "
                f"{layer_stats['gpu_tokens']:<8} "
                f"{layer_stats['cpu_tokens']:<8} "
                f"{layer_stats['offload_ratio'] * 100:<10.1f}"
            )

        print("=" * 60 + "\n")

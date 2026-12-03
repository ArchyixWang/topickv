"""Run a HiKV generation while recording Topic-KV trace signals.

This entrypoint does not change retrieval behavior. It records where HiKV's
retrieved tokens land in prompt segments and how those segments relate to a
simple text-topic working set.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Literal

try:
    import resource
except ImportError:  # pragma: no cover - unavailable on Windows
    resource = None

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.llama import LlamaInference, LlamaInferenceConfig
from models.ministral import MinstralInference, MinstralInferenceConfig
from models.qwen import Qwen3Inference, Qwen3InferenceConfig
from models.utils import sample_token
from topic_kv import (
    NaiveRandomKVScheduler,
    NaiveOffloadKVScheduler,
    MagicPIGKVScheduler,
    SharedHiddenTopicKVScheduler,
    StandaloneTopicKVScheduler,
    TextTopicScorer,
    TopicWorkingSetPolicy,
    TraceRecorder,
    build_fixed_token_segments,
    token_to_segment_map,
)


def synchronize_cuda(device: torch.device | str) -> None:
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def peak_rss_bytes() -> int | None:
    if resource is None:
        return None
    # ru_maxrss is KiB on Linux, which is the target execution environment.
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Topic-KV trace experiment.")
    parser.add_argument(
        "--model-family",
        choices=["qwen", "llama", "mistral", "ministral"],
        required=True,
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default=None)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--warmup-tokens", type=int, default=0)
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--offload-ratio", type=float, default=0.9)
    parser.add_argument("--top-k-per-head", type=int, default=8)
    parser.add_argument("--topic-leaf-size", type=int, default=64)
    parser.add_argument("--topic-max-region-size", type=int, default=256)
    parser.add_argument("--topic-scan-fraction", type=float, default=0.25)
    parser.add_argument("--topic-fallback-fraction", type=float, default=0.0)
    parser.add_argument("--topic-length-penalty", type=float, default=0.05)
    parser.add_argument("--num-norm-buckets", type=int, default=10)
    parser.add_argument("--hnsw-m", type=int, default=16)
    parser.add_argument("--hnsw-ef-search", type=int, default=50)
    parser.add_argument("--hnsw-random-seed", type=int, default=100)
    parser.add_argument("--hnsw-num-threads", type=int, default=1)
    parser.add_argument("--hnsw-build-workers", type=int, default=1)
    parser.add_argument("--hnsw-reuse-cache", action="store_true")
    parser.add_argument("--segment-size", type=int, default=256)
    parser.add_argument("--topic-top-m", type=int, default=8)
    parser.add_argument(
        "--topic-scorer",
        choices=[
            "tf_cosine",
            "tfidf_query_aware",
            "bm25_query_aware",
            "query_only_tfidf",
            "entity_relation",
        ],
        default="tf_cosine",
    )
    parser.add_argument(
        "--topic-query-file",
        type=Path,
        default=None,
        help="Question/query text used by query-aware topic scorers.",
    )
    parser.add_argument("--topic-query-weight", type=float, default=2.0)
    parser.add_argument(
        "--topic-min-score",
        type=float,
        default=None,
        help="Drop segments at or below this score; use 0 to reject zero hits.",
    )
    parser.add_argument(
        "--topic-min-margin",
        type=float,
        default=0.0,
        help="Disable topic selection when the relative top-1/top-2 margin is lower.",
    )
    parser.add_argument(
        "--scheduler",
        choices=[
            "original",
            "random",
            "recent",
            "topic_boost",
            "topic_quota",
            "protected_original",
            "protected_recent",
            "hybrid_topic",
            "hybrid_topic_recency",
            "hybrid_topic_rr",
            "protected_ranked",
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
            "topic_hierarchical",
            "topic_shared_hierarchical",
            "topic_shared_shuffled",
            "topic_shared_fixed",
            "topic_shared_uniform",
            "topic_shared_fixed_oracle",
            "topic_shared_fusion_static_w05",
            "topic_shared_fusion_latest_w05",
            "topic_shared_fusion_ema_w05",
            "topic_shared_fusion_ema_w10",
            "topic_shared_fixed_radius_a05",
            "topic_shared_fixed_radius_a10",
            "topic_shared_bound_w64_a05",
            "topic_shared_bound_w64_a10",
            "topic_shared_bound_w128_a05",
            "topic_shared_centered_w64_b025",
            "topic_shared_centered_w64_b05",
            "topic_shared_centered_w128_b05",
            "topic_shared_centered_latest_w64_b025",
            "topic_shared_centered_ema_w64_b025",
            "topic_shared_centered_latest_w128_b05",
            "topic_shared_lexical_centered_b025",
            "topic_shared_lexical_bonus_b025",
            "topic_shared_guarded_mips_f050",
            "topic_shared_guarded_mips_f075",
            "topic_shared_flat_page",
            "naive_random",
            "naive_offload",
            "magicpig_l8_k90",
            "magicpig_l10_k220",
        ],
        default="original",
    )
    parser.add_argument("--candidate-multiplier", type=int, default=1)
    parser.add_argument("--max-retrieved-tokens", type=int, default=0)
    parser.add_argument("--topic-quota-fraction", type=float, default=0.75)
    parser.add_argument("--topic-vote-decay", type=float, default=0.8)
    parser.add_argument("--topic-prototypes-per-segment", type=int, default=4)
    parser.add_argument("--topic-min-segments", type=int, default=20)
    parser.add_argument("--topic-protected-fraction", type=float, default=1.0)
    parser.add_argument("--topic-fusion-weight", type=float, default=8.0)
    parser.add_argument("--topic-confidence-margin", type=float, default=0.15)
    parser.add_argument("--advanced-topic-weight", type=float, default=0.5)
    parser.add_argument(
        "--advanced-topic-scales",
        type=int,
        nargs="+",
        default=[32, 128, 512],
    )
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--stream", action="store_true")
    return parser.parse_args()


def build_engine(args: argparse.Namespace):
    common = dict(
        model_path=args.model_path,
        max_seq_len=args.max_seq_len,
        offload_ratio=args.offload_ratio,
        top_k_per_head=args.top_k_per_head,
        num_norm_buckets=args.num_norm_buckets,
        hnsw_M=args.hnsw_m,
        hnsw_ef_search=args.hnsw_ef_search,
        hnsw_random_seed=args.hnsw_random_seed,
        hnsw_num_threads=args.hnsw_num_threads,
        hnsw_build_workers=args.hnsw_build_workers,
        hnsw_reuse_cache=args.hnsw_reuse_cache,
        offload_strategy="middle",
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    )
    if args.dtype is not None:
        common["dtype"] = getattr(torch, args.dtype)
    if args.model_family == "qwen":
        return Qwen3Inference(Qwen3InferenceConfig(**common))
    if args.model_family == "llama":
        return LlamaInference(LlamaInferenceConfig(**common))
    if args.model_family == "mistral":
        # Mistral-7B-Instruct-v0.3 uses the standard Llama-style decoder stack
        # and has sliding_window=null. Its projections, RMSNorm, MLP, and RoPE
        # path are therefore compatible with this implementation.
        return LlamaInference(LlamaInferenceConfig(**common))
    if args.model_family == "ministral":
        return MinstralInference(MinstralInferenceConfig(**common))
    raise ValueError(f"Unsupported model family: {args.model_family}")


def tokenize_prompt(
    engine, prompt: str, model_family: Literal["qwen", "llama", "mistral", "ministral"]
):
    messages = [{"role": "user", "content": prompt}]
    if model_family == "qwen":
        tokenized = engine.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            enable_thinking=False,
        )
    else:
        tokenized = engine.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
    input_ids = tokenized.input_ids if hasattr(tokenized, "input_ids") else tokenized
    return input_ids.to(engine.device)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    prompt = args.prompt_file.read_text(encoding="utf-8")
    engine = build_engine(args)

    warmup_s = 0.0
    if args.warmup_tokens > 0:
        warmup_t0 = time.perf_counter()
        warmup_ids = tokenize_prompt(engine, prompt, args.model_family)[
            :, : args.warmup_tokens
        ]
        warmup_logits = engine.prefill(warmup_ids)
        if args.offload_ratio > 0:
            engine.kv_cache.trigger_offload(strategy="middle")
        warmup_token = sample_token(
            warmup_logits[:, -1, :], args.temperature, args.top_p, args.top_k
        )
        engine.decode_step(warmup_token.unsqueeze(-1))
        synchronize_cuda(engine.device)
        engine.kv_cache.clear()
        engine.kv_cache.reset_perf_stats()
        warmup_s = time.perf_counter() - warmup_t0

    cuda_enabled = torch.cuda.is_available() and torch.device(engine.device).type == "cuda"
    if cuda_enabled:
        synchronize_cuda(engine.device)
        torch.cuda.reset_peak_memory_stats(engine.device)
        gpu_allocated_before_run = torch.cuda.memory_allocated(engine.device)
        gpu_reserved_before_run = torch.cuda.memory_reserved(engine.device)
    else:
        gpu_allocated_before_run = None
        gpu_reserved_before_run = None

    engine.kv_cache.clear()
    engine.kv_cache.reset_perf_stats()
    input_ids = tokenize_prompt(engine, prompt, args.model_family)
    prompt_token_ids = input_ids[0].detach().cpu().tolist()
    segments = build_fixed_token_segments(
        prompt_token_ids, engine.tokenizer, args.segment_size
    )
    topic_query = (
        args.topic_query_file.read_text(encoding="utf-8")
        if args.topic_query_file is not None
        else ""
    )
    effective_topic_min_score = (
        args.topic_min_score
        if args.topic_min_score is not None
        else (0.0 if args.topic_scorer != "tf_cosine" else None)
    )
    topic_scorer = TextTopicScorer(
        segments,
        method=args.topic_scorer,
        query_text=topic_query,
        query_weight=args.topic_query_weight,
        min_score=effective_topic_min_score,
        min_margin=args.topic_min_margin,
    )
    recorder = TraceRecorder(args.output_dir, segments)
    if args.scheduler == "topic_hierarchical":
        scheduler = StandaloneTopicKVScheduler()
    elif args.scheduler in {
        "topic_shared_hierarchical",
        "topic_shared_shuffled",
        "topic_shared_fixed",
        "topic_shared_uniform",
        "topic_shared_fixed_oracle",
        "topic_shared_fusion_static_w05",
        "topic_shared_fusion_latest_w05",
        "topic_shared_fusion_ema_w05",
        "topic_shared_fusion_ema_w10",
        "topic_shared_fixed_radius_a05",
        "topic_shared_fixed_radius_a10",
        "topic_shared_bound_w64_a05",
        "topic_shared_bound_w64_a10",
        "topic_shared_bound_w128_a05",
        "topic_shared_centered_w64_b025",
        "topic_shared_centered_w64_b05",
        "topic_shared_centered_w128_b05",
        "topic_shared_centered_latest_w64_b025",
        "topic_shared_centered_ema_w64_b025",
        "topic_shared_centered_latest_w128_b05",
        "topic_shared_lexical_centered_b025",
        "topic_shared_lexical_bonus_b025",
        "topic_shared_guarded_mips_f050",
        "topic_shared_guarded_mips_f075",
        "topic_shared_flat_page",
    }:
        shared_config = {
            "topic_shared_hierarchical": ("semantic", "key_bound", 0.0, 0.8, 1, 0.0, 0),
            "topic_shared_shuffled": ("shuffled", "key_bound", 0.0, 0.8, 1, 0.0, 0),
            "topic_shared_fixed": ("fixed", "key_bound", 0.0, 0.8, 1, 0.0, 0),
            "topic_shared_uniform": ("fixed", "uniform", 0.0, 0.8, 1, 0.0, 0),
            "topic_shared_fixed_oracle": ("fixed", "key_bound", 0.0, 0.8, 1, 0.0, 1),
            "topic_shared_fusion_static_w05": (
                "fixed", "semantic_fusion", 0.5, 1.0, 1, 0.0, 1
            ),
            "topic_shared_fusion_latest_w05": (
                "fixed", "semantic_fusion", 0.5, 0.0, 1, 0.0, 1
            ),
            "topic_shared_fusion_ema_w05": (
                "fixed", "semantic_fusion", 0.5, 0.8, 1, 0.0, 1
            ),
            "topic_shared_fusion_ema_w10": (
                "fixed", "semantic_fusion", 1.0, 0.8, 1, 0.0, 1
            ),
            "topic_shared_fixed_radius_a05": (
                "fixed", "radius_calibrated", 0.0, 1.0, 1, 0.5, 1
            ),
            "topic_shared_fixed_radius_a10": (
                "fixed", "radius_calibrated", 0.0, 1.0, 1, 1.0, 1
            ),
            "topic_shared_bound_w64_a05": (
                "fixed", "semantic_bound", 0.0, 1.0, 64, 0.5, 1
            ),
            "topic_shared_bound_w64_a10": (
                "fixed", "semantic_bound", 0.0, 1.0, 64, 1.0, 1
            ),
            "topic_shared_bound_w128_a05": (
                "fixed", "semantic_bound", 0.0, 1.0, 128, 0.5, 1
            ),
            "topic_shared_centered_w64_b025": (
                "fixed", "semantic_centered_bound", 0.25, 1.0, 64, 0.5, 1
            ),
            "topic_shared_centered_w64_b05": (
                "fixed", "semantic_centered_bound", 0.5, 1.0, 64, 0.5, 1
            ),
            "topic_shared_centered_w128_b05": (
                "fixed", "semantic_centered_bound", 0.5, 1.0, 128, 0.5, 1
            ),
            "topic_shared_centered_latest_w64_b025": (
                "fixed", "semantic_centered_bound", 0.25, 0.0, 64, 0.5, 1
            ),
            "topic_shared_centered_ema_w64_b025": (
                "fixed", "semantic_centered_bound", 0.25, 0.8, 64, 0.5, 1
            ),
            "topic_shared_centered_latest_w128_b05": (
                "fixed", "semantic_centered_bound", 0.5, 0.0, 128, 0.5, 1
            ),
            "topic_shared_lexical_centered_b025": (
                "fixed", "lexical_centered_bound", 0.25, 1.0, 1, 0.5, 1
            ),
            "topic_shared_lexical_bonus_b025": (
                "fixed", "lexical_bonus_bound", 0.25, 1.0, 1, 0.5, 1
            ),
            # Guarded routes keep an exact-MIPS fallback pool and only let the
            # topic tree replace a bounded fraction of candidates.  The final
            # per-query B and exact rerank are unchanged.
            "topic_shared_guarded_mips_f050": (
                "fixed", "semantic_centered_bound", 0.25, 0.8, 64, 0.5, 1, 0.50
            ),
            "topic_shared_guarded_mips_f075": (
                "fixed", "semantic_centered_bound", 0.25, 0.8, 64, 0.5, 1, 0.75
            ),
            # Flat-page control: score every 256-token page independently,
            # with the same semantic-radius route signal and exact reranking.
            "topic_shared_flat_page": (
                "fixed", "flat_page", 0.25, 0.8, 64, 0.5, 0, 0.50
            ),
        }
        shared_values = shared_config[args.scheduler]
        (
            topology_mode,
            routing_mode,
            semantic_fusion_weight,
            semantic_query_decay,
            semantic_query_window,
            radius_penalty,
            oracle_audit_kv_heads,
            *fallback_override,
        ) = shared_values
        fallback_fraction = (
            float(fallback_override[0]) if fallback_override else args.topic_fallback_fraction
        )
        scheduler = SharedHiddenTopicKVScheduler(
            leaf_size=(
                args.topic_max_region_size
                if args.scheduler == "topic_shared_flat_page"
                else args.topic_leaf_size
            ),
            max_region_size=args.topic_max_region_size,
            scan_fraction=args.topic_scan_fraction,
            fallback_fraction=fallback_fraction,
            length_penalty=args.topic_length_penalty,
            topology_mode=topology_mode,
            routing_mode=routing_mode,
            semantic_fusion_weight=semantic_fusion_weight,
            semantic_query_decay=semantic_query_decay,
            semantic_query_window=semantic_query_window,
            radius_penalty=radius_penalty,
            token_to_segment=token_to_segment_map(segments),
            oracle_audit_k=4,
            oracle_audit_kv_heads=oracle_audit_kv_heads,
            random_seed=args.seed,
        )
    elif args.scheduler in {"naive_random", "naive_offload"}:
        scheduler_cls = (
            NaiveOffloadKVScheduler
            if args.scheduler == "naive_offload"
            else NaiveRandomKVScheduler
        )
        scheduler = scheduler_cls(seed=args.seed)
    elif args.scheduler in {"magicpig_l8_k90", "magicpig_l10_k220"}:
        scheduler = MagicPIGKVScheduler(
            num_tables=8 if args.scheduler.endswith("l8_k90") else 10,
            hash_bits=90 if args.scheduler.endswith("l8_k90") else 220,
            seed=args.seed,
        )
    else:
        scheduler = TopicWorkingSetPolicy(
            token_to_segment=token_to_segment_map(segments),
            strategy=args.scheduler,
            max_tokens=args.max_retrieved_tokens or None,
            topic_quota_fraction=args.topic_quota_fraction,
            topic_top_m=args.topic_top_m,
            topic_vote_decay=args.topic_vote_decay,
            topic_prototypes_per_segment=args.topic_prototypes_per_segment,
            topic_min_segments=args.topic_min_segments,
            topic_protected_fraction=args.topic_protected_fraction,
            topic_fusion_weight=args.topic_fusion_weight,
            topic_confidence_margin=args.topic_confidence_margin,
            segment_texts={segment.segment_id: segment.text for segment in segments},
            query_text=topic_query,
            advanced_topic_weight=args.advanced_topic_weight,
            advanced_topic_scales=tuple(args.advanced_topic_scales),
            seed=args.seed,
        )
    engine.kv_cache.retriever.set_token_scheduler(
        scheduler if args.scheduler != "original" else None,
        candidate_multiplier=args.candidate_multiplier,
    )

    generated_token_ids: list[int] = []
    decode_step = -1

    def trace_callback(layer_idx: int, retrieved_token_indices: list[int]) -> None:
        live_scores = scheduler.current_topic_scores()
        live_segments = {
            segment_id for segment_id, score in live_scores if score > 0.0
        }
        recorder.record_retrieval(
            decode_step=decode_step,
            layer_idx=layer_idx,
            retrieved_token_indices=retrieved_token_indices,
            active_segment_ids=live_segments,
            topic_scores=live_scores,
            topic_source=scheduler.topic_source,
        )

    engine.kv_cache.retriever.set_trace_callback(trace_callback)

    meta = {
        "model_family": args.model_family,
        "model_path": args.model_path,
        "dtype": args.dtype or str(engine.config.dtype).removeprefix("torch."),
        "prompt_file": str(args.prompt_file),
        "max_new_tokens": args.max_new_tokens,
        "warmup_tokens": args.warmup_tokens,
        "ignore_eos": args.ignore_eos,
        "max_seq_len": args.max_seq_len,
        "offload_ratio": args.offload_ratio,
        "top_k_per_head": args.top_k_per_head,
        "topic_leaf_size": args.topic_leaf_size,
        "topic_max_region_size": args.topic_max_region_size,
        "topic_scan_fraction": args.topic_scan_fraction,
        "topic_fallback_fraction": args.topic_fallback_fraction,
        "topic_length_penalty": args.topic_length_penalty,
        "num_norm_buckets": args.num_norm_buckets,
        "hnsw_m": args.hnsw_m,
        "hnsw_ef_search": args.hnsw_ef_search,
        "hnsw_random_seed": args.hnsw_random_seed,
        "hnsw_num_threads": args.hnsw_num_threads,
        "hnsw_build_workers": args.hnsw_build_workers,
        "hnsw_reuse_cache": args.hnsw_reuse_cache,
        "segment_size": args.segment_size,
        "topic_top_m": args.topic_top_m,
        "topic_scorer": args.topic_scorer,
        "topic_query_file": (
            str(args.topic_query_file) if args.topic_query_file is not None else None
        ),
        "topic_query_weight": args.topic_query_weight,
        "topic_min_score": effective_topic_min_score,
        "topic_min_margin": args.topic_min_margin,
        "scheduler": args.scheduler,
        "candidate_multiplier": args.candidate_multiplier,
        "max_retrieved_tokens": args.max_retrieved_tokens,
        "topic_quota_fraction": args.topic_quota_fraction,
        "topic_vote_decay": args.topic_vote_decay,
        "topic_prototypes_per_segment": args.topic_prototypes_per_segment,
        "topic_min_segments": args.topic_min_segments,
        "topic_protected_fraction": args.topic_protected_fraction,
        "topic_fusion_weight": args.topic_fusion_weight,
        "topic_confidence_margin": args.topic_confidence_margin,
        "advanced_topic_weight": args.advanced_topic_weight,
        "advanced_topic_scales": args.advanced_topic_scales,
        "budget_semantics": "per_query_head_then_gqa_group_union",
        "seed": args.seed,
        "num_prompt_tokens": len(prompt_token_ids),
        "num_segments": len(segments),
        "torch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "cuda_synchronized_timing": cuda_enabled,
        "cuda_device_name": (
            torch.cuda.get_device_name(engine.device) if cuda_enabled else None
        ),
    }
    (args.output_dir / "run_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    synchronize_cuda(engine.device)
    end_to_end_t0 = time.perf_counter()
    t0 = time.perf_counter()
    logits = engine.prefill(input_ids)
    synchronize_cuda(engine.device)
    prefill_s = time.perf_counter() - t0

    if args.offload_ratio > 0:
        synchronize_cuda(engine.device)
        t1 = time.perf_counter()
        engine.kv_cache.trigger_offload(strategy="middle")
        synchronize_cuda(engine.device)
        offload_s = time.perf_counter() - t1
    else:
        offload_s = 0.0

    next_token = sample_token(
        logits[:, -1, :], args.temperature, args.top_p, args.top_k
    )
    generated_token_ids.append(next_token.item())
    synchronize_cuda(engine.device)
    time_to_first_token_s = time.perf_counter() - end_to_end_t0

    if args.stream:
        print(engine.tokenizer.decode([next_token.item()], skip_special_tokens=True), end="", flush=True)

    engine.kv_cache.retriever.reset_perf_stats()
    synchronize_cuda(engine.device)
    decode_t0 = time.perf_counter()
    for step in range(args.max_new_tokens - 1):
        decode_step = step
        recent_text = engine.tokenizer.decode(
            generated_token_ids[-32:], skip_special_tokens=True
        )
        topic_scores = topic_scorer.score_pairs(recent_text or prompt, args.topic_top_m)
        scheduler.update_active_segments(decode_step, topic_scores)
        recorder.record_topic_state(
            decode_step=decode_step,
            recent_text=recent_text,
            topic_scores=scheduler.current_topic_scores(),
        )

        logits = engine.decode_step(next_token.unsqueeze(-1))
        next_token = sample_token(
            logits[:, -1, :], args.temperature, args.top_p, args.top_k
        )
        generated_token_ids.append(next_token.item())

        if args.stream:
            print(engine.tokenizer.decode([next_token.item()], skip_special_tokens=True), end="", flush=True)

        if not args.ignore_eos and next_token.item() == engine.tokenizer.eos_token_id:
            break

    if args.stream:
        print()

    synchronize_cuda(engine.device)
    decode_s = time.perf_counter() - decode_t0
    end_to_end_s = time.perf_counter() - end_to_end_t0
    generated_text = engine.tokenizer.decode(
        generated_token_ids, skip_special_tokens=True
    )
    (args.output_dir / "generated.txt").write_text(generated_text, encoding="utf-8")

    summary = {
        "prompt_tokens": len(prompt_token_ids),
        "warmup_seconds": warmup_s,
        "prefill_seconds": prefill_s,
        "offload_seconds": offload_s,
        "decode_seconds": decode_s,
        "time_to_first_token_seconds": time_to_first_token_s,
        "end_to_end_seconds": end_to_end_s,
        "generated_tokens": len(generated_token_ids),
        "prefill_tokens_per_second": (
            len(prompt_token_ids) / prefill_s if prefill_s > 0 else None
        ),
        "tokens_per_second": (
            max(len(generated_token_ids) - 1, 0) / decode_s
            if decode_s > 0
            else None
        ),
        "gpu_memory_allocated_before_run_bytes": gpu_allocated_before_run,
        "gpu_memory_reserved_before_run_bytes": gpu_reserved_before_run,
        "gpu_peak_memory_allocated_bytes": (
            torch.cuda.max_memory_allocated(engine.device) if cuda_enabled else None
        ),
        "gpu_peak_memory_reserved_bytes": (
            torch.cuda.max_memory_reserved(engine.device) if cuda_enabled else None
        ),
        "cpu_peak_rss_bytes": peak_rss_bytes(),
        "offload_perf": engine.kv_cache.get_offload_perf_stats(),
        "pcie_transfer": engine.kv_cache.get_pcie_transfer_stats(),
        "retriever_perf": engine.kv_cache.retriever.get_perf_stats(),
        "candidate_scheduler_perf": (
            scheduler.get_stats() if hasattr(scheduler, "get_stats") else None
        ),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    recorder.close()
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

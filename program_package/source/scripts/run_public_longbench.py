"""Run Topic-KV schedulers on public LongBench samples.

This is intentionally a small, auditable runner rather than a full leaderboard
script. It reuses ``run_topic_trace.py`` so every public-benchmark sample keeps
the same trace artifacts as the controlled Topic-KV stress tests.
"""

from __future__ import annotations

import argparse
import json
import re
import string
import sys
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from transformers import AutoTokenizer

import scripts.run_topic_trace as runner


LONG_BENCH_PROMPTS = {
    "passage_retrieval_en": (
        "Here are 30 passages. Each passage has an identifier and a short text.\n\n"
        "{context}\n\n"
        "Question: {input}\n"
        "Return only the identifier of the passage that answers the question."
    ),
    "passage_count": (
        "Read the following passages carefully.\n\n"
        "{context}\n\n"
        "Question: {input}\n"
        "Return only the final number."
    ),
    "hotpotqa": (
        "Answer the question based on the given documents.\n\n"
        "{context}\n\n"
        "Question: {input}\n"
        "Give a short answer. Do not add explanation."
    ),
    "2wikimqa": (
        "Answer the question based on the given documents.\n\n"
        "{context}\n\n"
        "Question: {input}\n"
        "Give a short answer. Do not add explanation."
    ),
    "multifieldqa_en": (
        "Read the document and answer the question.\n\n"
        "{context}\n\n"
        "Question: {input}\n"
        "Give a short answer. Do not add explanation."
    ),
    "qasper": (
        "Read the paper excerpt and answer the question.\n\n"
        "{context}\n\n"
        "Question: {input}\n"
        "Give a short answer. Do not add explanation."
    ),
    "mmlu": (
        "{context}\n\n{input}\n"
        "Return only one letter: A, B, C, or D. Do not explain.\nAnswer:"
    ),
    "gsm8k": "{context}\n\nQuestion: {input}\nAnswer:",
}


def parse_strategy(raw: str) -> dict[str, object]:
    parts = raw.split(":")
    if len(parts) not in {4, 5, 6, 7}:
        raise ValueError(
            "strategy must be name:scheduler:candidate_multiplier:max_tokens"
            "[:topic_scorer[:topic_protected_fraction[:offload_ratio]]]"
        )
    name, scheduler, candidate_multiplier, max_retrieved_tokens = parts[:4]
    result: dict[str, object] = {
        "name": name,
        "scheduler": scheduler,
        "candidate_multiplier": int(candidate_multiplier),
        "max_retrieved_tokens": int(max_retrieved_tokens),
    }
    if len(parts) == 5:
        result["topic_scorer"] = parts[4]
    if len(parts) == 6:
        result["topic_scorer"] = parts[4]
        result["topic_protected_fraction"] = float(parts[5])
    if len(parts) == 7:
        result["topic_scorer"] = parts[4]
        result["topic_protected_fraction"] = float(parts[5])
        result["offload_ratio"] = float(parts[6])
    return result


def parse_adaptive_strategy(raw: str) -> dict[str, object]:
    name, threshold, short_budget, long_budget = raw.split(":")
    return {
        "name": name,
        "scheduler": "hybrid_topic_rr",
        "candidate_multiplier": 4,
        "max_retrieved_tokens": None,
        "adaptive_threshold": int(threshold),
        "short_budget": int(short_budget),
        "long_budget": int(long_budget),
    }


def resolve_strategy(
    strategy: dict[str, object], prompt_tokens: int
) -> dict[str, object]:
    resolved = dict(strategy)
    threshold = strategy.get("adaptive_threshold")
    if threshold is not None:
        resolved["max_retrieved_tokens"] = (
            strategy["short_budget"]
            if prompt_tokens < int(threshold)
            else strategy["long_budget"]
        )
    return resolved


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def longbench_normalize_answer(text: str) -> str:
    """English QA normalization used by the official LongBench evaluator."""

    def remove_articles(value: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", value)

    def remove_punc(value: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in value if ch not in exclude)

    return " ".join(remove_articles(remove_punc(text.lower())).split())


def answer_aliases(answer: str) -> set[str]:
    normalized = normalize_text(answer)
    aliases = {normalized} if normalized else set()
    match = re.fullmatch(r"paragraph ([0-9]+)", normalized)
    if match:
        aliases.add(match.group(1))
    return aliases


def exact_or_contains_score(generated: str, answers: list[str]) -> dict[str, Any]:
    pred = normalize_text(generated)
    normalized_answers = sorted(
        {alias for answer in answers for alias in answer_aliases(str(answer))}
    )
    hit = any(answer == pred or answer in pred for answer in normalized_answers)
    f1_scores = [
        token_f1(pred, normalize_text(str(answer))) for answer in answers
    ]
    return {
        "score": int(hit),
        "metric": "contains_normalized_answer",
        "token_f1": max(f1_scores) if f1_scores else 0.0,
        "normalized_prediction": pred,
        "normalized_answers": normalized_answers,
    }


def token_f1(prediction: str, answer: str) -> float:
    pred_tokens = prediction.split()
    answer_tokens = answer.split()
    if not pred_tokens and not answer_tokens:
        return 1.0
    if not pred_tokens or not answer_tokens:
        return 0.0
    common = 0
    answer_counts: dict[str, int] = {}
    for token in answer_tokens:
        answer_counts[token] = answer_counts.get(token, 0) + 1
    for token in pred_tokens:
        count = answer_counts.get(token, 0)
        if count > 0:
            common += 1
            answer_counts[token] = count - 1
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(answer_tokens)
    return 2 * precision * recall / (precision + recall)


def longbench_qa_f1_score(prediction: str, answer: str) -> float:
    return token_f1(
        longbench_normalize_answer(prediction),
        longbench_normalize_answer(answer),
    )


def longbench_count_score(prediction: str, answer: str) -> float:
    numbers = re.findall(r"\d+", prediction)
    if not numbers:
        return 0.0
    return sum(1 for number in numbers if str(number) == str(answer)) / len(numbers)


def longbench_retrieval_score(prediction: str, answer: str) -> float:
    matches = re.findall(r"Paragraph (\d+)", answer)
    if not matches:
        return 0.0
    return longbench_count_score(prediction, matches[0])


def extract_mmlu_choice(prediction: str) -> str | None:
    """Extract a final A/B/C/D answer without matching letters inside words."""

    explicit_patterns = (
        r"(?:final\s+answer|answer|option|choice)\s*(?:is|:|=)?\s*\(?([ABCD])\)?",
        r"\b([ABCD])\s+is\s+(?:the\s+)?(?:correct|best)\b",
    )
    for pattern in explicit_patterns:
        matches = re.findall(pattern, prediction, flags=re.IGNORECASE)
        if matches:
            return matches[-1].upper()

    leading = re.match(r"^\s*\(?([ABCD])\)?(?:[.):\s]|$)", prediction, flags=re.IGNORECASE)
    if leading:
        return leading.group(1).upper()

    standalone = re.findall(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])", prediction)
    return standalone[-1].upper() if standalone else None


def mmlu_accuracy_score(prediction: str, answer: str) -> float:
    expected = str(answer).strip().upper()
    choice = extract_mmlu_choice(prediction)
    return float(choice == expected) if expected in {"A", "B", "C", "D"} else 0.0


def normalize_numeric_answer(value: str) -> str | None:
    cleaned = value.strip().replace(",", "").replace("$", "")
    cleaned = cleaned.rstrip(".")
    try:
        number = Decimal(cleaned)
    except InvalidOperation:
        return None
    if not number.is_finite():
        return None
    normalized = format(number.normalize(), "f")
    return "0" if normalized in {"-0", "+0"} else normalized


def extract_gsm8k_answer(prediction: str) -> str | None:
    preferred_patterns = (
        r"####\s*([-+]?\$?[0-9][0-9,]*(?:\.[0-9]+)?)",
        r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*([-+]?\$?[0-9][0-9,]*(?:\.[0-9]+)?)",
    )
    for pattern in preferred_patterns:
        matches = re.findall(pattern, prediction, flags=re.IGNORECASE)
        if matches:
            return normalize_numeric_answer(matches[-1])

    numbers = re.findall(r"[-+]?\$?[0-9][0-9,]*(?:\.[0-9]+)?", prediction)
    return normalize_numeric_answer(numbers[-1]) if numbers else None


def gsm8k_pass_at_1_score(prediction: str, answer: str) -> float:
    expected = normalize_numeric_answer(str(answer))
    predicted = extract_gsm8k_answer(prediction)
    return float(expected is not None and predicted == expected)


def longbench_score(generated: str, row: dict[str, Any], task: str) -> dict[str, Any]:
    answers = [str(answer) for answer in row.get("answers", [])]
    if task == "mmlu":
        scores = [mmlu_accuracy_score(generated, answer) for answer in answers]
        metric = "mmlu_accuracy"
    elif task == "gsm8k":
        scores = [gsm8k_pass_at_1_score(generated, answer) for answer in answers]
        metric = "gsm8k_pass_at_1"
    elif task == "passage_count":
        scores = [longbench_count_score(generated, answer) for answer in answers]
        metric = "longbench_count_score"
    elif task == "passage_retrieval_en":
        scores = [longbench_retrieval_score(generated, answer) for answer in answers]
        metric = "longbench_retrieval_score"
    else:
        scores = [longbench_qa_f1_score(generated, answer) for answer in answers]
        metric = "longbench_qa_f1_score"
    return {
        "longbench_metric": metric,
        "longbench_score": max(scores) if scores else 0.0,
    }


def format_longbench_prompt(row: dict[str, Any], task: str) -> str:
    template = LONG_BENCH_PROMPTS.get(
        task,
        "Context:\n{context}\n\nQuestion: {input}\nAnswer with a short answer.",
    )
    return template.format(context=row["context"], input=row["input"])


def middle_truncate_by_tokens(
    tokenizer: Any, text: str, max_prompt_tokens: int | None
) -> tuple[str, int, bool]:
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    original_tokens = len(token_ids)
    if max_prompt_tokens is None or max_prompt_tokens <= 0:
        return text, original_tokens, False
    if original_tokens <= max_prompt_tokens:
        return text, original_tokens, False

    keep_head = max_prompt_tokens // 2
    keep_tail = max_prompt_tokens - keep_head
    truncated_ids = token_ids[:keep_head] + token_ids[-keep_tail:]
    return tokenizer.decode(truncated_ids, skip_special_tokens=True), original_tokens, True


def load_longbench_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    scan_samples = args.scan_samples or args.num_samples
    requested_indices = args.source_indices
    if args.local_jsonl is not None:
        rows: list[dict[str, Any]] = []
        selected_by_source: dict[int, dict[str, Any]] = {}
        with args.local_jsonl.open(encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if idx < args.start_index:
                    continue
                if requested_indices is not None and idx not in requested_indices:
                    continue
                if idx in args.exclude_indices:
                    continue
                if not line.strip():
                    continue
                row = json.loads(line)
                if args.min_length and int(row.get("length", 0)) < args.min_length:
                    continue
                if args.max_length and int(row.get("length", 0)) > args.max_length:
                    continue
                selected_by_source[idx] = dict(row, sample_index=idx)
                if requested_indices is not None and len(selected_by_source) >= len(requested_indices):
                    break
                if requested_indices is None and len(rows) + len(selected_by_source) >= scan_samples:
                    break
        if requested_indices is not None:
            missing = [idx for idx in requested_indices if idx not in selected_by_source]
            if missing:
                raise ValueError(f"Requested source indices not found: {missing}")
            rows = [selected_by_source[idx] for idx in requested_indices]
        else:
            rows = list(selected_by_source.values())
        return rows

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: datasets. Install it with `pip install datasets`."
        ) from exc

    data = load_dataset(args.dataset_name, args.task, split=args.split)
    rows: list[dict[str, Any]] = []
    selected_by_source: dict[int, dict[str, Any]] = {}
    for idx, row in enumerate(data):
        if idx < args.start_index:
            continue
        if requested_indices is not None and idx not in requested_indices:
            continue
        if idx in args.exclude_indices:
            continue
        if args.min_length and int(row.get("length", 0)) < args.min_length:
            continue
        if args.max_length and int(row.get("length", 0)) > args.max_length:
            continue
        selected_by_source[idx] = dict(row, sample_index=idx)
        if requested_indices is not None and len(selected_by_source) >= len(requested_indices):
            break
        if requested_indices is None and len(rows) + len(selected_by_source) >= scan_samples:
            break
    if requested_indices is not None:
        missing = [idx for idx in requested_indices if idx not in selected_by_source]
        if missing:
            raise ValueError(f"Requested source indices not found: {missing}")
        rows = [selected_by_source[idx] for idx in requested_indices]
    else:
        rows = list(selected_by_source.values())
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run public LongBench samples.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument(
        "--model-family",
        choices=["qwen", "llama", "mistral", "ministral"],
        default="qwen",
        help="Inference adapter matching the checkpoint architecture.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-name", default="THUDM/LongBench")
    parser.add_argument(
        "--local-jsonl",
        type=Path,
        default=None,
        help="Optional local LongBench jsonl file; bypasses datasets/HF loading.",
    )
    parser.add_argument("--task", default="passage_retrieval_en")
    parser.add_argument("--split", default="test")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Skip dataset rows before this zero-based source index.",
    )
    parser.add_argument(
        "--scan-samples",
        type=int,
        default=0,
        help="Rows to scan before tokenizer-level skip/truncation filtering.",
    )
    parser.add_argument(
        "--exclude-indices",
        type=lambda raw: {int(value) for value in raw.split(",") if value},
        default=set(),
        help="Comma-separated source indices to exclude before selection.",
    )
    parser.add_argument(
        "--source-indices",
        type=lambda raw: [int(value) for value in raw.split(",") if value],
        default=None,
        help="Explicit ordered comma-separated source indices; bypasses scan selection.",
    )
    parser.add_argument("--min-length", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=0)
    parser.add_argument("--max-prompt-tokens", type=int, default=7000)
    parser.add_argument(
        "--skip-truncated",
        action="store_true",
        help="Skip samples whose formatted prompt exceeds max_prompt_tokens.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument(
        "--dtype", choices=["float16", "bfloat16"], default="bfloat16"
    )
    parser.add_argument("--offload-ratio", type=float, default=0.9)
    parser.add_argument("--top-k-per-head", type=int, default=4)
    parser.add_argument("--topic-leaf-size", type=int, default=64)
    parser.add_argument("--topic-max-region-size", type=int, default=256)
    parser.add_argument("--topic-scan-fraction", type=float, default=0.25)
    parser.add_argument("--topic-fallback-fraction", type=float, default=0.0)
    parser.add_argument("--topic-length-penalty", type=float, default=0.05)
    parser.add_argument("--hnsw-m", type=int, default=16)
    parser.add_argument("--hnsw-ef-search", type=int, default=50)
    parser.add_argument("--hnsw-random-seed", type=int, default=100)
    parser.add_argument("--hnsw-num-threads", type=int, default=1)
    parser.add_argument("--hnsw-build-workers", type=int, default=1)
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
    parser.add_argument("--topic-query-weight", type=float, default=2.0)
    parser.add_argument("--topic-min-score", type=float, default=None)
    parser.add_argument("--topic-min-margin", type=float, default=0.0)
    parser.add_argument("--topic-vote-decay", type=float, default=0.8)
    parser.add_argument("--topic-prototypes-per-segment", type=int, default=4)
    parser.add_argument("--topic-min-segments", type=int, default=20)
    parser.add_argument("--topic-protected-fraction", type=float, default=1.0)
    parser.add_argument("--topic-fusion-weight", type=float, default=8.0)
    parser.add_argument("--topic-confidence-margin", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20260708)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed per-strategy outputs and run only missing entries.",
    )
    parser.add_argument(
        "--strategy",
        action="append",
        default=None,
        help="name:scheduler:candidate_multiplier:max_retrieved_tokens",
    )
    parser.add_argument(
        "--adaptive-strategy",
        action="append",
        default=None,
        help="name:prompt_token_threshold:short_budget:long_budget",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    strategy_args = args.strategy or [
        "original:original:1:0",
        "hybrid_m4_b32:hybrid_topic:4:32",
        "hybrid_rr_m4_b32:hybrid_topic_rr:4:32",
        "hybrid_recency_m4_b32:hybrid_topic_recency:4:32",
    ]
    strategies = [parse_strategy(item) for item in strategy_args]
    strategies.extend(
        parse_adaptive_strategy(item) for item in (args.adaptive_strategy or [])
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    rows = load_longbench_rows(args)
    (args.output_dir / "benchmark_meta.json").write_text(
        json.dumps(
            {
                "dataset_name": args.dataset_name,
                "model_family": args.model_family,
                "model_path": str(args.model_path),
                "task": args.task,
                "split": args.split,
                "num_loaded_samples": len(rows),
                "start_index": args.start_index,
                "scan_samples": args.scan_samples or args.num_samples,
                "source_indices": args.source_indices,
                "exclude_indices": sorted(args.exclude_indices),
                "strategies": strategies,
                "max_prompt_tokens": args.max_prompt_tokens,
                "dtype": args.dtype,
                "topic_leaf_size": args.topic_leaf_size,
                "topic_max_region_size": args.topic_max_region_size,
                "topic_scan_fraction": args.topic_scan_fraction,
                "topic_fallback_fraction": args.topic_fallback_fraction,
                "topic_length_penalty": args.topic_length_penalty,
                "resume": args.resume,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary: list[dict[str, Any]] = []
    selected_count = 0
    skipped_truncated = 0
    for source_order, row in enumerate(rows):
        prompt = format_longbench_prompt(row, args.task)
        prompt, original_prompt_tokens, was_truncated = middle_truncate_by_tokens(
            tokenizer, prompt, args.max_prompt_tokens
        )
        if args.skip_truncated and was_truncated:
            skipped_truncated += 1
            continue
        if selected_count >= args.num_samples:
            break
        local_idx = selected_count
        selected_count += 1
        sample_id = str(row.get("_id") or row.get("sample_index") or local_idx)
        safe_sample_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", sample_id)[:80]
        prompt_path = args.output_dir / f"sample{local_idx:03d}_{safe_sample_id}.txt"
        prompt_path.write_text(prompt, encoding="utf-8")
        query_path = args.output_dir / f"sample{local_idx:03d}_{safe_sample_id}.query.txt"
        query_path.write_text(str(row.get("input", "")), encoding="utf-8")

        sample_meta = {
            "sample_index": local_idx,
            "sample_id": sample_id,
            "source_index": row.get("sample_index"),
            "source_order": source_order,
            "length": row.get("length"),
            "answers": row.get("answers", []),
            "input": row.get("input", ""),
            "original_prompt_tokens": original_prompt_tokens,
            "prompt_truncated": was_truncated,
            "prompt_file": str(prompt_path),
        }
        (args.output_dir / f"sample{local_idx:03d}_{safe_sample_id}.meta.json").write_text(
            json.dumps(sample_meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        for strategy in strategies:
            resolved_strategy = resolve_strategy(strategy, original_prompt_tokens)
            run_name = f"sample{local_idx:03d}__{strategy['name']}"
            out = args.output_dir / run_name
            out.mkdir(parents=True, exist_ok=True)
            score_file = out / "public_score.json"
            if args.resume and score_file.exists() and (out / "summary.json").exists():
                result = json.loads(score_file.read_text(encoding="utf-8"))
                summary.append(result)
                print(f"===== REUSE {run_name} =====", flush=True)
                continue
            print(f"===== RUN {run_name} =====", flush=True)
            t0 = time.time()
            sys.argv = [
                "run_topic_trace.py",
                "--model-family",
                args.model_family,
                "--model-path",
                args.model_path,
                "--prompt-file",
                str(prompt_path),
                "--output-dir",
                str(out),
                "--max-new-tokens",
                str(args.max_new_tokens),
                "--max-seq-len",
                str(args.max_seq_len),
                "--dtype",
                args.dtype,
                "--offload-ratio",
                str(resolved_strategy.get("offload_ratio", args.offload_ratio)),
                "--top-k-per-head",
                str(args.top_k_per_head),
                "--topic-leaf-size",
                str(args.topic_leaf_size),
                "--topic-max-region-size",
                str(args.topic_max_region_size),
                "--topic-scan-fraction",
                str(args.topic_scan_fraction),
                "--topic-fallback-fraction",
                str(args.topic_fallback_fraction),
                "--topic-length-penalty",
                str(args.topic_length_penalty),
                "--hnsw-m",
                str(args.hnsw_m),
                "--hnsw-ef-search",
                str(args.hnsw_ef_search),
                "--hnsw-random-seed",
                str(args.hnsw_random_seed),
                "--hnsw-num-threads",
                str(args.hnsw_num_threads),
                "--hnsw-build-workers",
                str(args.hnsw_build_workers),
                "--segment-size",
                str(args.segment_size),
                "--topic-top-m",
                str(args.topic_top_m),
                "--topic-scorer",
                str(strategy.get("topic_scorer", args.topic_scorer)),
                "--topic-query-file",
                str(query_path),
                "--topic-query-weight",
                str(args.topic_query_weight),
                "--topic-vote-decay",
                str(args.topic_vote_decay),
                "--topic-prototypes-per-segment",
                str(args.topic_prototypes_per_segment),
                "--topic-min-segments",
                str(args.topic_min_segments),
                "--topic-protected-fraction",
                str(strategy.get("topic_protected_fraction", args.topic_protected_fraction)),
                "--topic-fusion-weight",
                str(args.topic_fusion_weight),
                "--topic-confidence-margin",
                str(args.topic_confidence_margin),
                "--scheduler",
                str(resolved_strategy["scheduler"]),
                "--candidate-multiplier",
                str(resolved_strategy["candidate_multiplier"]),
                "--max-retrieved-tokens",
                str(resolved_strategy["max_retrieved_tokens"]),
                "--seed",
                str(args.seed),
            ]
            if args.topic_min_score is not None:
                sys.argv.extend(["--topic-min-score", str(args.topic_min_score)])
            if args.topic_min_margin > 0.0:
                sys.argv.extend(["--topic-min-margin", str(args.topic_min_margin)])
            runner.main()
            generated = (out / "generated.txt").read_text(encoding="utf-8")
            score = exact_or_contains_score(generated, list(row.get("answers", [])))
            result = {
                **sample_meta,
                "strategy": strategy["name"],
                "effective_scheduler": resolved_strategy["scheduler"],
                "effective_candidate_multiplier": resolved_strategy[
                    "candidate_multiplier"
                ],
                "effective_max_retrieved_tokens": resolved_strategy[
                    "max_retrieved_tokens"
                ],
                "effective_topic_scorer": strategy.get(
                    "topic_scorer", args.topic_scorer
                ),
                "effective_topic_prototypes_per_segment": (
                    args.topic_prototypes_per_segment
                ),
                "effective_topic_min_segments": args.topic_min_segments,
                "effective_topic_protected_fraction": strategy.get(
                    "topic_protected_fraction", args.topic_protected_fraction
                ),
                "effective_topic_fusion_weight": args.topic_fusion_weight,
                "effective_topic_confidence_margin": args.topic_confidence_margin,
                "effective_offload_ratio": resolved_strategy.get(
                    "offload_ratio", args.offload_ratio
                ),
                "generated": generated,
                "seconds": time.time() - t0,
                **score,
                **longbench_score(generated, row, args.task),
            }
            score_file.write_text(
                json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            summary.append(result)
            (args.output_dir / "public_summary.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(json.dumps(result, ensure_ascii=False), flush=True)

    (args.output_dir / "public_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    run_status = {
        "requested_rows": len(rows),
        "selected_samples": selected_count,
        "skipped_truncated": skipped_truncated,
        "num_results": len(summary),
    }
    (args.output_dir / "run_status.json").write_text(
        json.dumps(run_status, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

"""Re-score public LongBench experiment outputs with official-compatible metrics."""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import string
from pathlib import Path
from typing import Any


def normalize_answer(text: str) -> str:
    def remove_articles(value: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", value)

    def remove_punc(value: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in value if ch not in exclude)

    return " ".join(remove_articles(remove_punc(text.lower())).split())


def token_f1(prediction: str, answer: str) -> float:
    pred_tokens = prediction.split()
    answer_tokens = answer.split()
    if not pred_tokens and not answer_tokens:
        return 1.0
    if not pred_tokens or not answer_tokens:
        return 0.0

    answer_counts: dict[str, int] = {}
    for token in answer_tokens:
        answer_counts[token] = answer_counts.get(token, 0) + 1

    common = 0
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


def qa_f1_score(prediction: str, answer: str) -> float:
    return token_f1(normalize_answer(prediction), normalize_answer(answer))


def count_score(prediction: str, answer: str) -> float:
    numbers = re.findall(r"\d+", prediction)
    if not numbers:
        return 0.0
    return sum(1 for number in numbers if str(number) == str(answer)) / len(numbers)


def retrieval_score(prediction: str, answer: str) -> float:
    matches = re.findall(r"Paragraph (\d+)", answer)
    if not matches:
        return 0.0
    return count_score(prediction, matches[0])


def score_prediction(prediction: str, answers: list[str], task: str) -> tuple[str, float]:
    if task == "passage_count":
        scores = [count_score(prediction, answer) for answer in answers]
        return "longbench_count_score", max(scores) if scores else 0.0
    if task == "passage_retrieval_en":
        scores = [retrieval_score(prediction, answer) for answer in answers]
        return "longbench_retrieval_score", max(scores) if scores else 0.0
    scores = [qa_f1_score(prediction, answer) for answer in answers]
    return "longbench_qa_f1_score", max(scores) if scores else 0.0


def load_task(exp_dir: Path, explicit_task: str | None) -> str:
    if explicit_task:
        return explicit_task
    meta_path = exp_dir / "benchmark_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        task = meta.get("task")
        if task:
            return str(task)
    raise SystemExit("Task is missing. Pass --task or keep benchmark_meta.json.")


def score_rows(exp_dir: Path, task: str) -> list[dict[str, Any]]:
    summary_path = exp_dir / "public_summary.json"
    if not summary_path.exists():
        raise SystemExit(f"Missing {summary_path}")
    rows = json.loads(summary_path.read_text(encoding="utf-8"))
    scored: list[dict[str, Any]] = []
    for row in rows:
        metric, score = score_prediction(
            str(row.get("generated", "")),
            [str(answer) for answer in row.get("answers", [])],
            task,
        )
        scored.append(
            {
                **row,
                "runner_longbench_score": row.get(
                    "runner_longbench_score", row.get("longbench_score")
                ),
                "longbench_metric": metric,
                "longbench_score": score,
            }
        )
    return scored


def aggregate(scored: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_strategy: dict[str, list[dict[str, Any]]] = {}
    for row in scored:
        by_strategy.setdefault(str(row["strategy"]), []).append(row)

    out: list[dict[str, Any]] = []
    for strategy, rows in sorted(by_strategy.items()):
        scores = [float(row["longbench_score"]) for row in rows]
        token_f1s = [float(row.get("token_f1", 0.0)) for row in rows]
        seconds = [float(row.get("seconds", 0.0)) for row in rows]
        out.append(
            {
                "strategy": strategy,
                "n": len(rows),
                "mean_longbench_score": statistics.mean(scores) if scores else 0.0,
                "mean_token_f1": statistics.mean(token_f1s) if token_f1s else 0.0,
                "median_seconds": statistics.median(seconds) if seconds else 0.0,
            }
        )
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", type=Path, required=True)
    parser.add_argument("--task", default=None)
    args = parser.parse_args()

    task = load_task(args.exp_dir, args.task)
    scored = score_rows(args.exp_dir, task)
    # Keep the runner's pre-existing score for audit, while making the official
    # LongBench-compatible score the canonical value consumed by aggregators.
    canonical_path = args.exp_dir / "public_summary.json"
    canonical_path.write_text(
        json.dumps(scored, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    aggregate_rows = aggregate(scored)
    (args.exp_dir / "public_summary.longbench_official.json").write_text(
        json.dumps(scored, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.exp_dir / "aggregate.longbench_official.json").write_text(
        json.dumps(aggregate_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_csv(args.exp_dir / "aggregate.longbench_official.csv", aggregate_rows)
    print(json.dumps({"task": task, "aggregate": aggregate_rows}, indent=2))


if __name__ == "__main__":
    main()

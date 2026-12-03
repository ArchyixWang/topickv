"""Audit completeness and metric invariants for a system-performance matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


BYTE_FIELDS = (
    "offload_d2h_payload_bytes",
    "decode_query_d2h_payload_bytes",
    "decode_result_h2d_payload_bytes",
    "total_d2h_payload_bytes",
    "total_h2d_payload_bytes",
    "total_payload_bytes",
)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", type=Path, required=True)
    parser.add_argument("--expected-index-build-calls", type=int, default=288)
    args = parser.parse_args()

    execution = load_json(args.exp_dir / "execution_manifest.json")
    manifest = execution["manifest"]
    expected_runs = (
        len(manifest["prompts"])
        * len(manifest["strategies"])
        * int(manifest["repetitions"])
    )
    errors: list[str] = []
    prompt_payloads: dict[str, dict[str, int]] = {}
    run_count = 0

    for prompt in manifest["prompts"]:
        prompt_name = str(prompt["name"])
        reference_payload: dict[str, int] | None = None
        for strategy in manifest["strategies"]:
            strategy_name = str(strategy["name"])
            for repetition in range(1, int(manifest["repetitions"]) + 1):
                run_name = f"{prompt_name}__{strategy_name}__rep{repetition:02d}"
                run_dir = args.exp_dir / run_name
                summary_path = run_dir / "summary.json"
                validation_path = args.exp_dir / "metrics_validation" / f"{run_name}.json"
                if not summary_path.exists():
                    errors.append(f"{run_name}: missing summary.json")
                    continue
                if not validation_path.exists():
                    errors.append(f"{run_name}: missing metrics validation")
                    continue
                run_count += 1
                summary = load_json(summary_path)
                validation = load_json(validation_path)
                if validation.get("status") != "passed":
                    errors.append(f"{run_name}: metrics validation failed")
                if int(summary.get("generated_tokens", -1)) != int(
                    manifest["settings"]["max_new_tokens"]
                ):
                    errors.append(f"{run_name}: generated-token count mismatch")
                offload = summary.get("offload_perf") or {}
                if int(offload.get("index_build_calls", -1)) != int(
                    args.expected_index_build_calls
                ):
                    errors.append(f"{run_name}: index-build call count mismatch")
                payload = {
                    field: int((summary.get("pcie_transfer") or {}).get(field, -1))
                    for field in BYTE_FIELDS
                }
                if reference_payload is None:
                    reference_payload = payload
                elif payload != reference_payload:
                    errors.append(
                        f"{run_name}: PCIe payload differs within prompt {prompt_name}"
                    )
        if reference_payload is not None:
            prompt_payloads[prompt_name] = reference_payload

    if run_count != expected_runs:
        errors.append(f"expected {expected_runs} validated runs, found {run_count}")
    failed_execution = [
        row.get("run_name")
        for row in execution.get("runs", [])
        if row.get("status") not in {"completed", "existing"}
    ]
    if failed_execution:
        errors.append(f"failed execution records: {failed_execution}")

    report = {
        "status": "passed" if not errors else "failed",
        "errors": errors,
        "expected_runs": expected_runs,
        "validated_runs": run_count,
        "expected_index_build_calls_per_run": args.expected_index_build_calls,
        "prompt_pcie_payloads": prompt_payloads,
    }
    output_path = args.exp_dir / "audit.system_metrics.json"
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

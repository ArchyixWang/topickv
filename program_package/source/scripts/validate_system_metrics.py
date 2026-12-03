"""Validate offload timing and logical PCIe-payload accounting invariants."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def validate(
    summary: dict[str, Any], expected_index_build_calls: int | None = None
) -> dict[str, Any]:
    errors: list[str] = []
    offload = summary.get("offload_perf") or {}
    pcie = summary.get("pcie_transfer") or {}
    retriever = summary.get("retriever_perf") or {}

    required_offload = {
        "offload_calls",
        "offload_gather_d2h_seconds",
        "offload_d2h_payload_bytes",
        "cpu_cache_store_seconds",
        "index_build_seconds",
        "index_build_calls",
        "index_input_bytes",
        "decode_result_h2d_payload_bytes",
    }
    required_pcie = {
        "offload_d2h_payload_bytes",
        "decode_query_d2h_payload_bytes",
        "decode_result_h2d_payload_bytes",
        "total_d2h_payload_bytes",
        "total_h2d_payload_bytes",
        "total_payload_bytes",
    }
    for group_name, group, required in (
        ("offload_perf", offload, required_offload),
        ("pcie_transfer", pcie, required_pcie),
    ):
        missing = sorted(required - set(group))
        if missing:
            errors.append(f"{group_name} missing fields: {missing}")

    if not errors:
        offload_d2h = int(pcie["offload_d2h_payload_bytes"])
        query_d2h = int(pcie["decode_query_d2h_payload_bytes"])
        result_h2d = int(pcie["decode_result_h2d_payload_bytes"])
        if int(pcie["total_d2h_payload_bytes"]) != offload_d2h + query_d2h:
            errors.append("total_d2h_payload_bytes does not equal its components")
        if int(pcie["total_h2d_payload_bytes"]) != result_h2d:
            errors.append("total_h2d_payload_bytes does not equal result H2D")
        if int(pcie["total_payload_bytes"]) != offload_d2h + query_d2h + result_h2d:
            errors.append("total_payload_bytes does not equal all transfer components")
        if int(offload["offload_d2h_payload_bytes"]) != offload_d2h:
            errors.append("offload D2H bytes disagree between metric groups")
        if int(offload["decode_result_h2d_payload_bytes"]) != result_h2d:
            errors.append("result H2D bytes disagree between metric groups")
        if int(retriever.get("query_d2h_payload_bytes", -1)) != query_d2h:
            errors.append("query D2H bytes disagree with retriever metrics")

        measured_components = sum(
            float(offload[key])
            for key in (
                "offload_gather_d2h_seconds",
                "cpu_cache_store_seconds",
                "index_build_seconds",
            )
        )
        total_offload = float(summary.get("offload_seconds", 0.0))
        if measured_components > total_offload * 1.01:
            errors.append("offload timing components exceed total offload time")
        if expected_index_build_calls is not None and int(
            offload["index_build_calls"]
        ) != int(expected_index_build_calls):
            errors.append(
                f"expected {expected_index_build_calls} index builds, "
                f"found {offload['index_build_calls']}"
            )

    return {
        "status": "passed" if not errors else "failed",
        "errors": errors,
        "offload_component_seconds": (
            float(offload.get("offload_gather_d2h_seconds", 0.0))
            + float(offload.get("cpu_cache_store_seconds", 0.0))
            + float(offload.get("index_build_seconds", 0.0))
        ),
        "offload_seconds": float(summary.get("offload_seconds", 0.0)),
        "total_pcie_payload_bytes": int(pcie.get("total_payload_bytes", 0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("--expected-index-build-calls", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = validate(
        json.loads(args.summary.read_text(encoding="utf-8")),
        expected_index_build_calls=args.expected_index_build_calls,
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

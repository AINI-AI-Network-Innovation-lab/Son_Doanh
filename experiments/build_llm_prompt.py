"""CLI for Prompt Phase: builds 12-Algorithm (`T1..T6`) System Prompt & Privacy-Safe Client-Signal Context JSON.

Supports:
  - Default dataset: `result/llm_ClientSignals_All12_550.jsonl` (550 privacy-safe `[X_signals | A_mean(12)]` samples).
  - Live `t = 0` model-free query extraction via `llm_selector.client_signals` (milliseconds, zero model training),
    `--query-sample-key` holdout lookup (automatically excludes the query sample from few-shot examples to prevent
    data leakage!), or `--query-json`.
  - Output validation (`--validate-response`) for `selected_algo_id` in `1..12`, `selected_algo_name`, and optional
    `predicted_scores`.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
VENV_SITE = REPO_ROOT / ".venv" / "Lib" / "site-packages"
for _p in (str(REPO_ROOT), str(VENV_SITE)):
    if pathlib.Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

if "--offline" in sys.argv:
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

from common.dynamic_data import PARTITION_REGISTRY, TRANSFORM_REGISTRY
from experiments.extract_client_signals_550 import invoke_client_signal_extractor
from llm_selector.algo_catalog import ALL12_CATALOG
from llm_selector.merger import load_jsonl_samples, merge_session_files
from llm_selector.prompt_builder import (
    build_client_signals_prompt_bundle,
    build_prompt_bundle,
    parse_and_validate_llm_choice,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Privacy-Safe Client-Signal -> 12-Algorithm System Prompt + Context JSON"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(REPO_ROOT / "result" / "llm_ClientSignals_All12_550.jsonl"),
        help="Merged privacy-safe 12-algorithm dataset JSONL (default: result/llm_ClientSignals_All12_550.jsonl)",
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=None,
        help="Optional multiple input .jsonl files to load/merge",
    )
    parser.add_argument(
        "--merged-out",
        type=str,
        default=None,
        help="Optional path to write merged JSONL when --inputs has multiple session files",
    )
    parser.add_argument(
        "--signal-repr",
        choices=["summary", "matrix", "both"],
        default="summary",
        help="How in-context [X | A_mean(12)] examples represent client signals (default: summary)",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Optional cap on number of embedded reference examples (default: all 550 examples)",
    )
    parser.add_argument(
        "--include-predicted-scores",
        action="store_true",
        help="Require 12-float predicted_scores vector in the LLM output JSON schema",
    )
    parser.add_argument(
        "--query-sample-key",
        type=str,
        default=None,
        help="Use a sample_key from --dataset as query (automatically held out from reference examples)",
    )
    parser.add_argument(
        "--query-json",
        type=str,
        default=None,
        help="Optional JSON file containing query `{\"X_signals\": ..., \"signal_names\": ...}`",
    )
    parser.add_argument(
        "--query-partition",
        choices=sorted(PARTITION_REGISTRY.keys()),
        default="inner_dirichlet",
        help="Partitioner for live t=0 privacy-safe query extraction if --query-json/--query-sample-key not set",
    )
    parser.add_argument(
        "--query-transform",
        choices=sorted(TRANSFORM_REGISTRY.keys()),
        default="identity",
        help="Transform for live t=0 privacy-safe query extraction if --query-json/--query-sample-key not set",
    )
    parser.add_argument(
        "--query-seed",
        type=int,
        default=2026,
        help="Seed for live t=0 privacy-safe query extraction",
    )
    parser.add_argument("--num-partitions", type=int, default=10, help="Number of clients K")
    parser.add_argument("--alpha", type=float, default=0.3, help="Dirichlet concentration alpha")
    parser.add_argument("--subsample-ratio", type=float, default=1.0, help="Subsample ratio for live query")
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="cpu",
        help="Device for live t=0 query signal extraction",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(REPO_ROOT / "result" / "llm_prompts"),
        help="Directory to write system_prompt.txt, context_query.json, and prompt_bundle.json",
    )
    parser.add_argument(
        "--validate-response",
        type=str,
        default=None,
        help="Optional raw LLM JSON string to validate against 12-algorithm Output Schema",
    )
    parser.add_argument("--offline", action="store_true", help="Offline HuggingFace cache mode")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.validate_response is not None:
        validated = parse_and_validate_llm_choice(
            args.validate_response,
            entries=ALL12_CATALOG,
            require_predicted_scores=args.include_predicted_scores,
        )
        print("Valid 12-algorithm LLM choice JSON:", json.dumps(validated, ensure_ascii=False))
        return

    if args.inputs:
        in_paths = [pathlib.Path(p) for p in args.inputs]
        if args.merged_out:
            merged_path = pathlib.Path(args.merged_out)
            merge_session_files(
                in_paths,
                merged_jsonl=merged_path,
                summary_json=merged_path.with_name(f"{merged_path.stem}_summary.json"),
            )
            examples = load_jsonl_samples([merged_path])
        else:
            examples = load_jsonl_samples(in_paths)
        print(f"Loaded {len(examples)} examples from --inputs")
    else:
        ds_path = pathlib.Path(args.dataset)
        if ds_path.is_file():
            examples = load_jsonl_samples([ds_path])
            print(f"Loaded {len(examples)} privacy-safe 12-algorithm examples from {ds_path}")
        else:
            examples = []
            print(f"Warning: dataset {ds_path} not found yet; building prompt with 0 examples.")

    # Resolve query payload (holdout sample, JSON file, or live t=0 extraction)
    legacy_query_y: list[list[float]] | None = None
    legacy_client_n: list[int] | None = None
    query_x: list[list[float]] | None = None
    query_sig_names: list[str] | None = None
    query_x_summary: dict[str, dict[str, float]] | None = None

    if args.query_sample_key:
        matched = [s for s in examples if str(s.get("sample_key")) == args.query_sample_key]
        if not matched:
            raise KeyError(f"--query-sample-key '{args.query_sample_key}' not found in dataset")
        q_sample = matched[0]
        examples = [s for s in examples if str(s.get("sample_key")) != args.query_sample_key]
        query_x = q_sample["X_signals"]
        query_sig_names = list(q_sample["signal_names"])
        query_x_summary = q_sample.get("X_summary")
        print(
            f"Using held-out query sample '{args.query_sample_key}' "
            f"(ground-truth winner: #{q_sample['best_algo_id']} {q_sample['best_algo_name']}); "
            f"{len(examples)} reference examples retained."
        )
    elif args.query_json:
        q_obj = json.loads(pathlib.Path(args.query_json).read_text(encoding="utf-8"))
        if isinstance(q_obj, dict) and "X_signals" in q_obj:
            query_x = q_obj["X_signals"]
            query_sig_names = list(
                q_obj.get("signal_names")
                or (examples[0]["signal_names"] if examples and "signal_names" in examples[0] else [])
            )
            query_x_summary = q_obj.get("X_summary")
        elif isinstance(q_obj, dict) and "Y" in q_obj:
            legacy_query_y = q_obj["Y"]
            legacy_client_n = q_obj.get("client_num_examples")
        else:
            raise ValueError("--query-json must contain 'X_signals' (and 'signal_names') or legacy 'Y'")
    else:
        dev = "cuda" if (args.device == "auto" and os.environ.get("CUDA_VISIBLE_DEVICES") != "-1") else args.device
        if dev == "auto":
            import torch

            dev = "cuda" if torch.cuda.is_available() else "cpu"
        extracted = invoke_client_signal_extractor(
            partition_name=args.query_partition,
            transform_name=args.query_transform,
            seed=args.query_seed,
            num_partitions=args.num_partitions,
            alpha=args.alpha,
            subsample_ratio=args.subsample_ratio,
            device=dev,
        )
        query_x = extracted["X_signals"]
        query_sig_names = extracted["signal_names"]
        query_x_summary = extracted["X_summary"]

    if args.max_examples is not None and args.max_examples >= 0:
        examples = examples[: int(args.max_examples)]

    if legacy_query_y is not None:
        bundle: dict[str, Any] = build_prompt_bundle(
            examples_samples=examples,
            query_Y=legacy_query_y,
            client_num_examples=legacy_client_n,
        )
    else:
        assert query_x is not None and query_sig_names is not None
        bundle = build_client_signals_prompt_bundle(
            examples_samples=examples,
            query_X=query_x,
            signal_names=query_sig_names,
            query_X_summary=query_x_summary,
            entries=ALL12_CATALOG,
            signal_repr=args.signal_repr,
            include_predicted_scores=args.include_predicted_scores,
        )

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "system_prompt.txt").write_text(bundle["system_prompt"], encoding="utf-8")
    (out_dir / "context_query.json").write_text(bundle["context_json_str"], encoding="utf-8")
    (out_dir / "prompt_bundle.json").write_text(
        json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Saved 12-algorithm privacy-safe LLM prompt bundle "
        f"(system_prompt={len(bundle['system_prompt']):,} chars, examples={len(examples)}) -> {out_dir}"
    )


if __name__ == "__main__":
    main()

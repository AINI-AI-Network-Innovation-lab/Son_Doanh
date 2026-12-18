"""CLI for Prompt Phase: builds 12-Algorithm (`T1..T6`) System Prompt, Context JSON & optional Gemini API call.

Supports:
  - Default dataset auto-discovery via `resolve_default_dataset_path()`:
      1. `experiments/result/llm_ClientSignals_All12_550.jsonl`
      2. `result/llm_ClientSignals_All12_550.jsonl`
      3. `/content/drive/MyDrive/FL_Prep_All12_550/llm_ClientSignals_All12_550.jsonl` (Google Colab Drive)
  - Reference example retrieval (`--retrieval-mode {all,knn,stratified}`, `--top-k-examples`) with strict
    zero-leakage holdout (`--holdout-level {sample,combo}`) when `--query-sample-key` is used.
  - Direct Gemini API execution (`--call-gemini`, `--gemini-model gemini-2.5-flash`) with Structured JSON
    Output validation across all 12 `T1..T6` algorithms (`1..12`).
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

from common.dynamic_data import PARTITION_REGISTRY, SUPPORTED_DATASETS, TRANSFORM_REGISTRY
from experiments.extract_client_signals_550 import invoke_client_signal_extractor
from llm_selector.algo_catalog import ALL12_CATALOG
from llm_selector.claude_client import DEFAULT_CLAUDE_MODEL, create_llm_selector
from llm_selector.gemini_client import DEFAULT_GEMINI_MODEL
from llm_selector.merger import load_jsonl_samples, merge_session_files
from llm_selector.prompt_builder import (
    build_client_signals_prompt_bundle,
    build_prompt_bundle,
    parse_and_validate_llm_choice,
    resolve_default_dataset_path,
    select_reference_examples,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Privacy-Safe Client-Signal -> 12-Algorithm System Prompt + Context JSON (+ Gemini API)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Merged privacy-safe 12-algorithm dataset JSONL (auto-detects experiments/result/ or result/)",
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
        "--retrieval-mode",
        choices=["all", "knn", "stratified"],
        default="all",
        help="Reference example selection mode: 'all' (550), 'knn' (nearest X_summary), or 'stratified'",
    )
    parser.add_argument(
        "--top-k-examples",
        type=int,
        default=60,
        help="Number of reference examples when --retrieval-mode is 'knn' or 'stratified' (default: 60)",
    )
    parser.add_argument(
        "--holdout-level",
        choices=["sample", "combo"],
        default="sample",
        help="When --query-sample-key is set: exclude only that seed ('sample') or all 10 seeds of its combo ('combo')",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Optional hard cap on number of embedded reference examples",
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
        "--query-dataset-name",
        choices=list(SUPPORTED_DATASETS),
        default="cifar10",
        help="Dataset for live t=0 privacy-safe query extraction: cifar10 or cifar100 (default: cifar10)",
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
        default=str(REPO_ROOT / "experiments" / "result" / "llm_prompts"),
        help="Directory to write system_prompt.txt, context_query.json, and prompt_bundle.json",
    )
    parser.add_argument(
        "--validate-response",
        type=str,
        default=None,
        help="Optional raw LLM JSON string to validate against 12-algorithm Output Schema",
    )
    parser.add_argument(
        "--provider",
        choices=["claude", "anthropic", "gemini", "auto"],
        default="claude",
        help="LLM API provider when calling live API (default: claude)",
    )
    parser.add_argument(
        "--call-claude",
        "--call-llm",
        dest="call_claude",
        action="store_true",
        help="Send the built prompt bundle directly to Anthropic Claude API (or --provider) and validate choice",
    )
    parser.add_argument(
        "--call-gemini",
        action="store_true",
        help="Send the built prompt bundle to Google Gemini API (sets provider=gemini if --provider not explicit)",
    )
    parser.add_argument(
        "--llm-model",
        "--claude-model",
        dest="llm_model",
        type=str,
        default=None,
        help=f"Model ID (default: {DEFAULT_CLAUDE_MODEL} for Claude, {DEFAULT_GEMINI_MODEL} for Gemini)",
    )
    parser.add_argument(
        "--gemini-model",
        type=str,
        default=DEFAULT_GEMINI_MODEL,
        help=f"Legacy Gemini model flag (default: {DEFAULT_GEMINI_MODEL})",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Gemini sampling temperature (default: 0.0 for deterministic selection)",
    )
    parser.add_argument(
        "--thinking-budget",
        type=int,
        default=None,
        help="Optional Gemini 2.5 thinking token budget (e.g., 0 for fastest response, 512 for light reasoning)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass Gemini JSONL response disk cache",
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
        ds_path = resolve_default_dataset_path(args.dataset)
        if ds_path.is_file():
            examples = load_jsonl_samples([ds_path])
            print(f"Loaded {len(examples)} privacy-safe 12-algorithm examples from {ds_path}")
        else:
            examples = []
            print(f"Warning: dataset {ds_path} not found yet; building prompt with 0 examples.")

    legacy_query_y: list[list[float]] | None = None
    legacy_client_n: list[int] | None = None
    query_x: list[list[float]] | None = None
    query_sig_names: list[str] | None = None
    query_x_summary: dict[str, dict[str, float]] | None = None
    held_out_ground_truth: dict[str, Any] | None = None
    exclude_key: str | None = None
    exclude_combo: int | None = None

    if args.query_sample_key:
        matched = [s for s in examples if str(s.get("sample_key")) == args.query_sample_key]
        if not matched:
            raise KeyError(f"--query-sample-key '{args.query_sample_key}' not found in dataset")
        q_sample = matched[0]
        held_out_ground_truth = q_sample
        exclude_key = str(args.query_sample_key)
        if args.holdout_level == "combo" and q_sample.get("combo_id") is not None:
            exclude_combo = int(q_sample["combo_id"])
        query_x = q_sample["X_signals"]
        query_sig_names = list(q_sample["signal_names"])
        query_x_summary = q_sample.get("X_summary")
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
            dataset_name=args.query_dataset_name,
        )
        query_x = extracted["X_signals"]
        query_sig_names = extracted["signal_names"]
        query_x_summary = extracted["X_summary"]

    if legacy_query_y is not None:
        if args.max_examples is not None and args.max_examples >= 0:
            examples = examples[: int(args.max_examples)]
        bundle: dict[str, Any] = build_prompt_bundle(
            examples_samples=examples,
            query_Y=legacy_query_y,
            client_num_examples=legacy_client_n,
        )
    else:
        assert query_x is not None and query_sig_names is not None
        examples = select_reference_examples(
            examples,
            query_X=query_x,
            signal_names=query_sig_names,
            query_X_summary=query_x_summary,
            retrieval_mode=args.retrieval_mode,
            top_k=args.top_k_examples,
            exclude_sample_key=exclude_key,
            exclude_combo_id=exclude_combo,
        )
        if args.max_examples is not None and args.max_examples >= 0:
            examples = examples[: int(args.max_examples)]
        if held_out_ground_truth is not None:
            print(
                f"Using held-out query sample '{args.query_sample_key}' "
                f"(holdout={args.holdout_level}, retrieval={args.retrieval_mode}, "
                f"ground-truth winner: #{held_out_ground_truth['best_algo_id']} "
                f"{held_out_ground_truth['best_algo_name']}); "
                f"{len(examples)} reference examples embedded."
            )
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

    if args.call_claude or args.call_gemini:
        prov = "gemini" if (args.call_gemini and not args.call_claude) else args.provider
        req_model = args.llm_model if args.llm_model else (args.gemini_model if prov == "gemini" else None)
        selector = create_llm_selector(
            provider=prov,
            model=req_model,
            entries=ALL12_CATALOG,
            temperature=args.temperature,
            thinking_budget=args.thinking_budget,
            include_predicted_scores=args.include_predicted_scores,
            use_cache=not args.no_cache,
        )
        choice = selector.select_from_prompt_bundle(
            bundle,
            metadata={"query_sample_key": args.query_sample_key},
        )
        prov_tag = str(choice.get("provider", prov)).upper()
        print(
            f"[{prov_tag}] Model={choice['model']} (cached={choice['cached']}, latency={choice['latency_sec']:.2f}s) "
            f"-> Selected #{choice['selected_algo_id']} {choice['selected_algo_name']}"
        )
        if held_out_ground_truth is not None and "A_mean" in held_out_ground_truth:
            a_vec = [float(v) for v in held_out_ground_truth["A_mean"]]
            sel_acc = a_vec[int(choice["selected_algo_id"]) - 1]
            oracle_acc = max(a_vec)
            regret = oracle_acc - sel_acc
            in_top3 = int(choice["selected_algo_id"]) in [
                int(x) for x in held_out_ground_truth.get("top3_algo_ids", [])
            ]
            print(
                f"[GROUND TRUTH] Selected Acc={sel_acc*100:.2f}% | Oracle Best={oracle_acc*100:.2f}% "
                f"(#{held_out_ground_truth['best_algo_id']} {held_out_ground_truth['best_algo_name']}) | "
                f"Regret={regret*100:.2f}% | In Top-3={in_top3}"
            )
        (out_dir / "llm_response.json").write_text(
            json.dumps(choice, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()

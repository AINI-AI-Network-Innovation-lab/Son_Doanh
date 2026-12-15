"""CLI for Prompt Phase (`thuật toán.txt` lines 27-39): merges [Y|A] sessions & builds LLM prompt."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
VENV_SITE = REPO_ROOT / ".venv" / "Lib" / "site-packages"
for _p in (str(REPO_ROOT), str(VENV_SITE)):
    if pathlib.Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

if "--offline" in sys.argv:
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

from common.dynamic_data import PARTITION_REGISTRY, TRANSFORM_REGISTRY
from common.models import MODEL_REGISTRY, get_model_class
from common.training import get_device
from llm_selector.merger import load_jsonl_samples, merge_session_files
from llm_selector.prompt_builder import build_prompt_bundle, parse_and_validate_llm_choice
from llm_selector.signal_extractor import build_combo_client_data, run_round1_and_extract_signals


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge parallel session [Y|A] files and build System Prompt + Context JSON"
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=None,
        help="Input .jsonl files (default: all result/prep_sessions/*.jsonl)",
    )
    parser.add_argument(
        "--merged-out",
        type=str,
        default=str(REPO_ROOT / "result" / "prep_sessions" / "dataset_550.jsonl"),
        help="Path to write merged [Y|A] dataset JSONL",
    )
    parser.add_argument(
        "--query-json",
        type=str,
        default=None,
        help="Optional JSON file containing query matrix `{\"Y\": [[...], ...]}`",
    )
    parser.add_argument(
        "--query-partition",
        choices=sorted(PARTITION_REGISTRY.keys()),
        default="inner_dirichlet",
        help="Partitioner to extract live Round-1 signal matrix Y if --query-json is not given",
    )
    parser.add_argument(
        "--query-transform",
        choices=sorted(TRANSFORM_REGISTRY.keys()),
        default="identity",
        help="Transform to extract live Round-1 signal matrix Y if --query-json is not given",
    )
    parser.add_argument("--query-seed", type=int, default=2026, help="Seed for live query Y extraction")
    parser.add_argument(
        "--model",
        choices=sorted(MODEL_REGISTRY.keys()),
        default="resnet20",
        help="Backbone model for live query Round-1 extraction",
    )
    parser.add_argument("--num-partitions", type=int, default=10, help="Number of clients k")
    parser.add_argument("--local-epochs", type=int, default=2, help="Round-1 local epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Round-1 mini-batch size")
    parser.add_argument("--lr", type=float, default=0.03, help="Round-1 client learning rate")
    parser.add_argument("--subsample-ratio", type=float, default=1.0, help="Subsample ratio for live query")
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
        help="Optional raw LLM JSON string to validate against Output Schema",
    )
    parser.add_argument("--offline", action="store_true", help="Offline HuggingFace cache mode")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.validate_response is not None:
        validated = parse_and_validate_llm_choice(args.validate_response)
        print("Valid LLM choice JSON:", json.dumps(validated, ensure_ascii=False))
        return

    if args.inputs:
        in_paths = [pathlib.Path(p) for p in args.inputs]
    else:
        sess_dir = REPO_ROOT / "result" / "prep_sessions"
        in_paths = sorted(p for p in sess_dir.glob("*.jsonl") if p.name != "dataset_550.jsonl")

    merged_path = pathlib.Path(args.merged_out)
    summary_path = merged_path.with_name("dataset_550_summary.json")
    if in_paths:
        summary = merge_session_files(in_paths, merged_jsonl=merged_path, summary_json=summary_path)
        examples = load_jsonl_samples([merged_path])
        print(
            f"Merged {summary['total_samples']}/{summary['expected_full_grid_samples']} [Y|A] samples "
            f"(missing={summary['missing_count']}) -> {merged_path}"
        )
    elif merged_path.is_file():
        examples = load_jsonl_samples([merged_path])
        print(f"Loaded {len(examples)} existing [Y|A] samples from {merged_path}")
    else:
        examples = []
        print("Warning: no [Y|A] JSONL files found yet; building prompt template with 0 examples.")

    client_n = None
    if args.query_json:
        q_obj = json.loads(pathlib.Path(args.query_json).read_text(encoding="utf-8"))
        if isinstance(q_obj, dict):
            query_Y = q_obj["Y"]
            client_n = q_obj.get("client_num_examples")
        else:
            query_Y = q_obj
    else:
        device = get_device()
        model_cls = get_model_class(args.model)
        init_sd = {k: v.detach().cpu().clone() for k, v in model_cls().state_dict().items()}
        clients = build_combo_client_data(
            partition_name=args.query_partition,
            transform_name=args.query_transform,
            seed=args.query_seed,
            num_partitions=args.num_partitions,
            batch_size=args.batch_size,
            subsample_ratio=args.subsample_ratio,
            device=device,
        )
        query_Y, _, client_meta = run_round1_and_extract_signals(
            model_cls=model_cls,
            initial_sd=init_sd,
            clients=clients,
            local_epochs=args.local_epochs,
            lr=args.lr,
            weight_decay=5e-4,
            device=device,
            seed=args.query_seed,
        )
        client_n = client_meta["client_num_examples"]

    bundle = build_prompt_bundle(
        examples_samples=examples, query_Y=query_Y, client_num_examples=client_n
    )
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "system_prompt.txt").write_text(bundle["system_prompt"], encoding="utf-8")
    (out_dir / "context_query.json").write_text(bundle["context_json_str"], encoding="utf-8")
    (out_dir / "prompt_bundle.json").write_text(
        json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved LLM prompt files to {out_dir}")


if __name__ == "__main__":
    main()

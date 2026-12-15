"""Utilities to merge and audit preparation JSONL outputs across parallel Colab sessions."""

from __future__ import annotations

import collections
import json
import pathlib
from typing import Any

from llm_selector.algo_catalog import DEFAULT_10_SEEDS, build_55_combos


def load_jsonl_samples(paths: list[pathlib.Path]) -> list[dict[str, Any]]:
    """Load, deduplicate by `sample_key`, and sort samples from one or more `.jsonl` files."""
    by_key: dict[str, dict[str, Any]] = {}
    for p in paths:
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                key = str(
                    obj.get(
                        "sample_key",
                        f"{obj['partition_name']}__{obj['transform_name']}__seed{obj['seed']}",
                    )
                )
                by_key[key] = obj

    samples = list(by_key.values())
    samples.sort(key=lambda s: (int(s.get("combo_id", 0)), int(s.get("seed", 0))))
    return samples


def merge_session_files(
    input_paths: list[pathlib.Path],
    merged_jsonl: pathlib.Path,
    summary_json: pathlib.Path | None = None,
    expected_seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Merge parallel session `.jsonl` files into one canonical dataset and audit 550-sample coverage."""
    samples = load_jsonl_samples(input_paths)
    merged_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with merged_jsonl.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    seeds = expected_seeds if expected_seeds is not None else DEFAULT_10_SEEDS
    expected_keys = {
        f"{c['partition_name']}__{c['transform_name']}__seed{sd}"
        for c in build_55_combos()
        for sd in seeds
    }
    present_keys = {str(s["sample_key"]) for s in samples}
    missing_keys = sorted(expected_keys - present_keys)

    win_counts = collections.Counter(str(s["best_algo_name"]) for s in samples)
    summary = {
        "total_samples": len(samples),
        "expected_full_grid_samples": len(expected_keys),
        "missing_count": len(missing_keys),
        "winner_distribution": dict(win_counts.most_common()),
        "missing_sample_keys_preview": missing_keys[:20],
    }
    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return summary

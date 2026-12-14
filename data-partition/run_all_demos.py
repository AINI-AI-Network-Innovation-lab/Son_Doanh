"""Run all 12 Non-IID data partitioning demos and print a PASS/FAIL summary table."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent


def discover_demos() -> List[Path]:
    return sorted(ROOT.glob("[0-9][0-9]_*/**/demo.py"))


def main() -> int:
    demos = discover_demos()
    if len(demos) != 12:
        print(f"WARNING: Expected 12 demos, found {len(demos)}")

    results: List[Tuple[str, str, float, str]] = []
    passed = 0

    print("=" * 92)
    print("FEDERATED LEARNING NON-IID DATA PARTITIONING — 12-GROUP BENCHMARK DEMO RUNNER")
    print("=" * 92)

    for demo_path in demos:
        rel_name = str(demo_path.parent.relative_to(ROOT)).replace("\\", "/")
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(demo_path)],
            cwd=str(demo_path.parent),
            capture_output=True,
            text=True,
        )
        elapsed = time.perf_counter() - t0
        if proc.returncode == 0:
            status = "PASS"
            passed += 1
            detail = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "OK"
        else:
            status = "FAIL"
            err_lines = (proc.stderr or proc.stdout).strip().splitlines()
            detail = err_lines[-1] if err_lines else f"Exit code {proc.returncode}"
        results.append((rel_name, status, elapsed, detail))

    print(f"{'Group / Algorithm':<52} | {'Status':<6} | {'Time':>6}")
    print("-" * 92)
    for rel_name, status, elapsed, detail in results:
        print(f"{rel_name:<52} | {status:<6} | {elapsed:5.2f}s")
        print(f"   -> {detail}")

    print("=" * 92)
    print(f"SUMMARY: {passed}/{len(demos)} PASSED")
    print("=" * 92)
    return 0 if passed == len(demos) else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Claude API CLI entry-point for 12-Algorithm (`T1..T6`) Offline Evaluation & Live CIFAR-10 / CIFAR-100 FL."""

from __future__ import annotations

import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.run_gemini_selector import main

if __name__ == "__main__":
    main()

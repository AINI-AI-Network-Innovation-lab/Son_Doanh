"""ShapFed-WA Flower app package."""

from pathlib import Path
import sys

for _parent in Path(__file__).resolve().parents:
    if (_parent / "common" / "__init__.py").is_file():
        if str(_parent) not in sys.path:
            sys.path.insert(0, str(_parent))
        break

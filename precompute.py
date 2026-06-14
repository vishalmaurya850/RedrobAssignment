"""Workspace-root wrapper for the optional Pre_Computation step (see ranking/precompute.py)."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is importable when invoked as ``python precompute.py``.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ranking.precompute import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

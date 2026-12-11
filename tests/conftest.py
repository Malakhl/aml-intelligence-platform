"""Shared Pytest fixtures and path setup."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_SRC = PROJECT_ROOT / "backend" / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

for path_entry in (str(BACKEND_SRC), str(SCRIPTS_DIR)):
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)

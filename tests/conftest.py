"""Shared Pytest fixtures and path setup."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_SRC = PROJECT_ROOT / "backend" / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

for path_entry in (str(BACKEND_SRC), str(SCRIPTS_DIR)):
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)


@pytest.fixture(autouse=True)
def _isolated_runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Point default settings at a temporary database and keep every LLM key out of the tests."""
    from core.config import get_settings

    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "default_ops.db"))
    monkeypatch.setenv("LLM_PROVIDER", "deterministic")
    for name in ("GEMINI_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, "")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()

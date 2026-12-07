import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    """Every test gets its own SQLite file."""
    monkeypatch.setenv("MOVESAFE_DB", str(tmp_path / "test.db"))


@pytest.fixture
def no_llm(monkeypatch):
    """Force the deterministic fallbacks (no Ollama calls)."""
    from agents import llm
    monkeypatch.setattr(llm, "available_model", lambda *a, **k: None)

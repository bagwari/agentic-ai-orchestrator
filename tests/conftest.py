import pytest

from email_orchestrator import llm, store
from email_orchestrator.config import get_settings


@pytest.fixture(autouse=True)
def fresh_env(tmp_path, monkeypatch):
    """Each test gets its own audit DB and re-reads config from env."""
    monkeypatch.setenv("AUDIT_DB_PATH", str(tmp_path / "audit.db"))
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    for fn in (get_settings, store.get_store, llm.get_llm_service):
        fn.cache_clear()
    yield
    for fn in (get_settings, store.get_store, llm.get_llm_service):
        fn.cache_clear()

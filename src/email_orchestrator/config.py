"""
Centralized configuration (pydantic-settings).

Every value can be overridden with an environment variable or a `.env` file.
Model selection is fully configurable:

    LLM_PROVIDER=ollama     LLM_MODEL=llama3.1:8b          (default, local)
    LLM_PROVIDER=openai     LLM_MODEL=gpt-4o-mini          (needs OPENAI_API_KEY + `uv sync --extra openai`)
    LLM_PROVIDER=anthropic  LLM_MODEL=claude-haiku-5-5     (needs ANTHROPIC_API_KEY + `uv sync --extra anthropic`)
    LLM_PROVIDER=mock                                       (no model at all: deterministic rules, for demos/tests)
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()

PACKAGE_DIR = Path(__file__).parent
DATA_DIR = PACKAGE_DIR / "data"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- LLM selection -------------------------------------------------------
    llm_provider: Literal["ollama", "openai", "anthropic", "mock"] = "ollama"
    llm_model: str = "llama3.1:8b"
    llm_temperature: float = 0.0
    llm_timeout_s: int = 120
    ollama_base_url: str = "http://localhost:11434"

    # Optional: a separate (often bigger) model just for drafting replies.
    # Leave empty to reuse llm_model.
    llm_draft_model: str = ""

    # --- Orchestration knobs -------------------------------------------------
    confidence_threshold: float = 0.75
    max_draft_revisions: int = 2

    # --- Storage -------------------------------------------------------------
    audit_db_path: str = "email_audit.db"
    checkpoint_db_path: str = "checkpoints.db"   # LangGraph state for paused (awaiting review) emails
    tool_config_path: str = str(DATA_DIR / "tool_config.json")
    customers_path: str = str(DATA_DIR / "customers.json")

    # --- Observability -------------------------------------------------------
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()

"""TruLens judge provider and session helpers for RAG evaluation."""

from __future__ import annotations

import os
from pathlib import Path

from trulens.core import TruSession
from trulens.core.database.connector.default import DefaultDBConnector
from trulens.providers.litellm import LiteLLM

import utils

DEFAULT_JUDGE_MODEL = "deepseek/deepseek-v4.1-flash-1214"
DEFAULT_TRULENS_DB = Path("storage/trulens.sqlite")


def get_judge_model_slug(model: str | None = None) -> str:
    """Resolve the configured TruLens judge model slug from arg, env, or default."""
    utils.load_env()
    return (model or os.getenv("TRULENS_JUDGE_MODEL") or DEFAULT_JUDGE_MODEL).strip()


def get_trulens_provider(model: str | None = None) -> LiteLLM:
    """Instantiate the TruLens LiteLLM judge backed by OpenRouter."""
    utils.get_openrouter_api_key()
    slug = get_judge_model_slug(model)
    model_engine = slug if slug.startswith("openrouter/") else f"openrouter/{slug}"
    return LiteLLM(model_engine=model_engine)


def get_trulens_session(
    db_path: str | Path = DEFAULT_TRULENS_DB,
    reset: bool = False,
) -> TruSession:
    """Create or reuse a TruLens session backed by a local SQLite database."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    connector = DefaultDBConnector(
        database_url=f"sqlite:///{target}",
        database_redact_keys=True,
    )
    session = TruSession(connector=connector)
    if reset:
        session.reset_database()
    return session

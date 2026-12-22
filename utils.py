"""Shared configuration, corpus loading, and Basic RAG helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from dotenv import find_dotenv, load_dotenv
from llama_index.core import (
    Document,
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openrouter import OpenRouter

DEFAULT_RAG_MODEL = "nvidia/nemotron-3-super-120b-a12b"
DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_DATA_DIR = Path("data/raw")
DEFAULT_EVAL_PATH = Path("data/eval_questions.json")
DEFAULT_STORAGE_DIR = Path("storage")


def load_env() -> None:
    """Load variables from .env, overriding any stale shell env vars."""
    load_dotenv(find_dotenv(usecwd=True), override=True)


def get_openrouter_api_key() -> str:
    """Return OPENROUTER_API_KEY from env/.env or raise a helpful error."""
    load_env()
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key or key == "sk-or-replace-me":
        raise RuntimeError(
            "OPENROUTER_API_KEY is missing or still set to the placeholder value. "
            "Export it in your shell or add it to a local .env file (see .env.example)."
        )
    return key


def get_rag_llm(
    model: str | None = None,
    temperature: float = 0.1,
    max_tokens: int = 2048,
    context_window: int = 32768,
) -> OpenRouter:
    """Instantiate the pinned OpenRouter generator LLM."""
    load_env()
    resolved_model = (model or os.getenv("RAG_LLM_MODEL") or DEFAULT_RAG_MODEL).strip()
    return OpenRouter(
        model=resolved_model,
        api_key=get_openrouter_api_key(),
        temperature=temperature,
        max_tokens=max_tokens,
        context_window=context_window,
    )


def get_embed_model(model_name: str | None = None) -> HuggingFaceEmbedding:
    """Instantiate the local HuggingFace embedding model."""
    load_env()
    raw_name = (model_name or os.getenv("EMBED_MODEL") or DEFAULT_EMBED_MODEL).strip()
    clean_name = raw_name.removeprefix("local:")
    return HuggingFaceEmbedding(model_name=clean_name)


def configure_settings(
    llm_model: str | None = None,
    embed_model: str | None = None,
    temperature: float = 0.1,
    max_tokens: int = 2048,
    context_window: int = 32768,
) -> tuple[OpenRouter, HuggingFaceEmbedding]:
    """Configure LlamaIndex global Settings for the RAG pipeline."""
    llm = get_rag_llm(
        model=llm_model,
        temperature=temperature,
        max_tokens=max_tokens,
        context_window=context_window,
    )
    embed = get_embed_model(model_name=embed_model)
    Settings.llm = llm
    Settings.embed_model = embed
    return llm, embed


def load_corpus(data_dir: str | Path = DEFAULT_DATA_DIR) -> list[Document]:
    """Load compliance PDFs from data_dir preserving page/file metadata."""
    data_path = Path(data_dir)
    pdfs = sorted(data_path.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(
            f"No PDF files found in {data_path}. "
            "Run `uv run python scripts/fetch_corpus.py` first."
        )
    return SimpleDirectoryReader(input_files=[str(p) for p in pdfs]).load_data()


def load_eval_questions(path: str | Path = DEFAULT_EVAL_PATH) -> list[dict]:
    """Load the golden compliance evaluation questions JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_basic_index(
    documents: list[Document] | None = None,
    save_dir: str | Path = DEFAULT_STORAGE_DIR / "basic_index",
) -> VectorStoreIndex:
    """Load persisted basic VectorStoreIndex or build and persist it."""
    persist_path = Path(save_dir)
    if (persist_path / "docstore.json").is_file():
        storage_context = StorageContext.from_defaults(persist_dir=str(persist_path))
        return load_index_from_storage(storage_context)

    docs = documents if documents is not None else load_corpus()
    persist_path.mkdir(parents=True, exist_ok=True)
    index = VectorStoreIndex.from_documents(docs)
    index.storage_context.persist(persist_dir=str(persist_path))
    return index


def get_basic_query_engine(index: VectorStoreIndex, similarity_top_k: int = 2):
    """Return a basic vector query engine with default response synthesis."""
    return index.as_query_engine(similarity_top_k=similarity_top_k)

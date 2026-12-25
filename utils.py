"""Shared configuration, corpus loading, and Basic / Sentence-Window / Auto-Merging / Structure-Aware RAG helpers."""

from __future__ import annotations

import json
import os
import re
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
from llama_index.core.node_parser import (
    HierarchicalNodeParser,
    SentenceSplitter,
    SentenceWindowNodeParser,
    get_leaf_nodes,
)
from llama_index.core.postprocessor import (
    MetadataReplacementPostProcessor,
    SentenceTransformerRerank,
)
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import AutoMergingRetriever, QueryFusionRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openrouter import OpenRouter
from llama_index.retrievers.bm25 import BM25Retriever

DEFAULT_RAG_MODEL = "nvidia/nemotron-3-super-120b-a12b"
DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-base"
DEFAULT_AUTOMERGING_CHUNK_SIZES = (2048, 512, 128)
DEFAULT_STRUCTURE_MAX_TOKENS = 1024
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


def get_rerank_model_name(model_name: str | None = None) -> str:
    """Resolve the local cross-encoder reranker model name from arg, env, or default."""
    load_env()
    return (model_name or os.getenv("RERANK_MODEL") or DEFAULT_RERANK_MODEL).strip()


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


def load_corpus_by_file(
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> tuple[list[Document], dict[str, list[tuple[int, int, str]]]]:
    """Join per-page PDF documents into one Document per file plus char-offset page maps."""
    raw_docs = load_corpus(data_dir=data_dir)
    by_file: dict[str, list[Document]] = {}
    for doc in raw_docs:
        file_name = str(doc.metadata.get("file_name", "unknown"))
        by_file.setdefault(file_name, []).append(doc)

    joined_docs: list[Document] = []
    page_maps: dict[str, list[tuple[int, int, str]]] = {}
    for file_name, pages in by_file.items():
        parts: list[str] = []
        spans: list[tuple[int, int, str]] = []
        cursor = 0
        for idx, page in enumerate(pages):
            if idx > 0:
                parts.append("\n\n")
                cursor += 2
            start = cursor
            parts.append(page.text)
            cursor += len(page.text)
            spans.append((start, cursor, str(page.metadata.get("page_label", "?"))))
        joined_docs.append(
            Document(text="".join(parts), metadata={"file_name": file_name})
        )
        page_maps[file_name] = spans
    return joined_docs, page_maps


def stamp_page_labels(
    nodes: list,
    page_maps: dict[str, list[tuple[int, int, str]]],
) -> None:
    """Stamp exact page numbers or ranges (e.g. '115-116') onto hierarchical nodes.

    HierarchicalNodeParser records start_char_idx/end_char_idx relative to each node's
    immediate parent chunk, so we accumulate ancestor start_char_idx up to the root
    document before mapping offsets to PDF page spans.
    """
    by_id = {node.node_id: node for node in nodes}
    for node in nodes:
        file_name = str((node.metadata or {}).get("file_name", ""))
        spans = page_maps.get(file_name)
        start = getattr(node, "start_char_idx", None)
        end = getattr(node, "end_char_idx", None)
        if not spans or start is None or end is None:
            continue

        offset = 0
        cur = node
        seen: set[str] = {node.node_id}
        while cur.parent_node is not None and cur.parent_node.node_id in by_id:
            parent_id = cur.parent_node.node_id
            if parent_id in seen:
                break
            seen.add(parent_id)
            parent = by_id[parent_id]
            parent_start = getattr(parent, "start_char_idx", None)
            if parent_start is None:
                break
            offset += parent_start
            cur = parent

        abs_start = offset + start
        abs_end = offset + end
        matched = [lbl for s, e, lbl in spans if e > abs_start and s < abs_end]
        if matched:
            node.metadata["page_label"] = (
                matched[0] if matched[0] == matched[-1] else f"{matched[0]}-{matched[-1]}"
            )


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


def build_sentence_window_index(
    documents: list[Document] | None = None,
    window_size: int = 3,
    save_dir: str | Path | None = None,
) -> VectorStoreIndex:
    """Load persisted Sentence-Window index or build and persist it.

    Encodes window_size in the default storage path so sweeps never load a stale index.
    """
    persist_path = (
        Path(save_dir)
        if save_dir is not None
        else DEFAULT_STORAGE_DIR / f"sentence_index_w{window_size}"
    )
    if (persist_path / "docstore.json").is_file():
        storage_context = StorageContext.from_defaults(persist_dir=str(persist_path))
        return load_index_from_storage(storage_context)

    docs = documents if documents is not None else load_corpus()
    node_parser = SentenceWindowNodeParser.from_defaults(
        window_size=window_size,
        window_metadata_key="window",
        original_text_metadata_key="original_text",
    )
    nodes = node_parser.get_nodes_from_documents(docs)
    persist_path.mkdir(parents=True, exist_ok=True)
    index = VectorStoreIndex(nodes)
    index.storage_context.persist(persist_dir=str(persist_path))
    return index


def get_sentence_window_query_engine(
    index: VectorStoreIndex,
    similarity_top_k: int = 6,
    rerank_top_n: int = 2,
    rerank_model: str | None = None,
):
    """Return a Sentence-Window query engine (expand window -> cross-encoder rerank)."""
    postproc = MetadataReplacementPostProcessor(target_metadata_key="window")
    rerank = SentenceTransformerRerank(
        top_n=rerank_top_n,
        model=get_rerank_model_name(rerank_model),
    )
    return index.as_query_engine(
        similarity_top_k=similarity_top_k,
        node_postprocessors=[postproc, rerank],
    )


def build_automerging_index(
    documents: list[Document] | None = None,
    chunk_sizes: tuple[int, ...] | list[int] = DEFAULT_AUTOMERGING_CHUNK_SIZES,
    save_dir: str | Path | None = None,
) -> VectorStoreIndex:
    """Load persisted Auto-Merging index or build one with all hierarchy nodes in docstore.

    Joins pages per PDF by default so parent chunks can span page breaks while preserving
    exact page numbers/ranges via char-offset mapping.
    """
    sizes = tuple(int(c) for c in chunk_sizes)
    persist_path = (
        Path(save_dir)
        if save_dir is not None
        else DEFAULT_STORAGE_DIR / f"automerging_index_{'_'.join(str(c) for c in sizes)}"
    )
    if (persist_path / "docstore.json").is_file():
        storage_context = StorageContext.from_defaults(persist_dir=str(persist_path))
        return load_index_from_storage(storage_context)

    page_maps: dict[str, list[tuple[int, int, str]]] | None = None
    if documents is None:
        docs, page_maps = load_corpus_by_file()
    else:
        docs = documents

    node_parser = HierarchicalNodeParser.from_defaults(chunk_sizes=list(sizes))
    all_nodes = node_parser.get_nodes_from_documents(docs)
    if page_maps is not None:
        stamp_page_labels(all_nodes, page_maps)
    leaf_nodes = get_leaf_nodes(all_nodes)

    storage_context = StorageContext.from_defaults()
    storage_context.docstore.add_documents(all_nodes)
    persist_path.mkdir(parents=True, exist_ok=True)
    index = VectorStoreIndex(leaf_nodes, storage_context=storage_context)
    index.storage_context.persist(persist_dir=str(persist_path))
    return index


def get_automerging_query_engine(
    index: VectorStoreIndex,
    similarity_top_k: int = 12,
    rerank_top_n: int = 2,
    rerank_model: str | None = None,
    simple_ratio_thresh: float = 0.5,
    verbose: bool = False,
) -> RetrieverQueryEngine:
    """Return an Auto-Merging query engine (leaf retrieval -> parent merge -> rerank)."""
    base_retriever = index.as_retriever(similarity_top_k=similarity_top_k)
    retriever = AutoMergingRetriever(
        base_retriever,
        index.storage_context,
        simple_ratio_thresh=simple_ratio_thresh,
        verbose=verbose,
    )
    rerank = SentenceTransformerRerank(
        top_n=rerank_top_n,
        model=get_rerank_model_name(rerank_model),
    )
    return RetrieverQueryEngine.from_args(retriever, node_postprocessors=[rerank])


def _page_label_for_span(
    spans: list[tuple[int, int, str]],
    start: int,
    end: int,
) -> str:
    """Resolve an exact page number or page range (e.g. '115-116') for a char span."""
    matched = [lbl for s, e, lbl in spans if e > start and s < end]
    if not matched:
        return "?"
    return matched[0] if matched[0] == matched[-1] else f"{matched[0]}-{matched[-1]}"


def _split_eu_ai_act_sections(text: str) -> list[tuple[int, int, str, str]]:
    """Split EU AI Act text into (start, end, section_type, section_title) spans."""
    art1_match = re.search(r"(?m)^Article\s+1\s*$", text)
    annex1_match = re.search(r"(?m)^ANNEX\s+I\s*$", text)
    if art1_match is None or annex1_match is None:
        return [(0, len(text), "document", "EU AI Act")]

    art1_pos = art1_match.start()
    annex1_pos = annex1_match.start()
    sections: list[tuple[int, int, str, str]] = []

    # Monotonic Recitals (1)..(180) before Article 1
    expected_rec = 1
    rec_starts: list[tuple[int, int]] = []
    for m in re.finditer(r"(?m)^\((\d+)\)\s+", text[:art1_pos]):
        num = int(m.group(1))
        if num == expected_rec:
            rec_starts.append((num, m.start()))
            expected_rec += 1

    if rec_starts:
        if rec_starts[0][1] > 0:
            sections.append((0, rec_starts[0][1], "preamble", "EU AI Act Preamble"))
        for idx, (num, start) in enumerate(rec_starts):
            end = rec_starts[idx + 1][1] if idx + 1 < len(rec_starts) else art1_pos
            sections.append((start, end, "recital", f"Recital ({num})"))
    elif art1_pos > 0:
        sections.append((0, art1_pos, "preamble", "EU AI Act Preamble"))

    # Operative Articles 1..113 before ANNEX I
    art_matches = list(re.finditer(r"(?m)^Article\s+(\d+)\s*$", text[:annex1_pos]))
    for idx, m in enumerate(art_matches):
        start = m.start()
        end = art_matches[idx + 1].start() if idx + 1 < len(art_matches) else annex1_pos
        lines = [ln.strip() for ln in text[start:end].splitlines() if ln.strip()]
        subtitle = lines[1].rstrip("`") if len(lines) > 1 else ""
        title = f"Article {m.group(1)} — {subtitle}" if subtitle else f"Article {m.group(1)}"
        sections.append((start, end, "article", title))

    # Annexes I..XIII
    annex_matches = list(re.finditer(r"(?m)^ANNEX\s+[IVX]+\s*$", text[annex1_pos:]))
    for idx, m in enumerate(annex_matches):
        start = annex1_pos + m.start()
        end = (
            annex1_pos + annex_matches[idx + 1].start()
            if idx + 1 < len(annex_matches)
            else len(text)
        )
        lines = [ln.strip() for ln in text[start:end].splitlines() if ln.strip()]
        heading = lines[0]
        subtitle = lines[1] if len(lines) > 1 else ""
        title = f"{heading} — {subtitle}" if subtitle else heading
        sections.append((start, end, "annex", title))

    return sections


def _split_nist_rmf_sections(text: str) -> list[tuple[int, int, str, str]]:
    """Split NIST AI RMF 1.0 text into (start, end, section_type, section_title) spans."""
    body_start = text.find("1. Framing Risk")
    app_a = text.find("\nAppendix A:\n", max(0, body_start))
    if body_start == -1 or app_a == -1:
        return [(0, len(text), "document", "NIST AI RMF 1.0")]

    sections: list[tuple[int, int, str, str]] = []
    if body_start > 0:
        sections.append(
            (0, body_start, "front_matter", "NIST AI RMF 1.0 Front Matter & Executive Summary")
        )

    sec_pat = re.compile(r"(?m)^(?:[1-6]\.\s+[A-Z][^\n]+|[1-6]\.\d+\s+[A-Z][^\n]+)$")
    sec_matches = list(sec_pat.finditer(text, pos=body_start, endpos=app_a))
    for idx, m in enumerate(sec_matches):
        start = m.start()
        end = sec_matches[idx + 1].start() if idx + 1 < len(sec_matches) else app_a
        sections.append((start, end, "section", m.group(0).strip()))

    app_pat = re.compile(r"(?m)^Appendix\s+[A-D]:$")
    app_matches = list(app_pat.finditer(text, pos=app_a))
    for idx, m in enumerate(app_matches):
        start = m.start()
        end = app_matches[idx + 1].start() if idx + 1 < len(app_matches) else len(text)
        lines = [ln.strip() for ln in text[start:end].splitlines() if ln.strip()]
        heading = lines[0].rstrip(":")
        subtitle = lines[1] if len(lines) > 1 else ""
        title = f"{heading} — {subtitle}" if subtitle else heading
        sections.append((start, end, "appendix", title))

    return sections


def build_structure_aware_nodes(
    documents: list[Document] | None = None,
    page_maps: dict[str, list[tuple[int, int, str]]] | None = None,
    max_chunk_tokens: int = DEFAULT_STRUCTURE_MAX_TOKENS,
    chunk_overlap: int = 64,
) -> list:
    """Parse compliance PDFs along real Article/Section boundaries with bounded sub-splitting."""
    if documents is None:
        docs, resolved_maps = load_corpus_by_file()
    else:
        docs = documents
        resolved_maps = page_maps or {}

    splitter = SentenceSplitter(chunk_size=max_chunk_tokens, chunk_overlap=chunk_overlap)
    all_nodes: list = []
    for doc in docs:
        file_name = str((doc.metadata or {}).get("file_name", "unknown"))
        spans = resolved_maps.get(file_name, [])
        if "eu_ai" in file_name:
            sec_spans = _split_eu_ai_act_sections(doc.text)
        elif "nist" in file_name:
            sec_spans = _split_nist_rmf_sections(doc.text)
        else:
            sec_spans = [(0, len(doc.text), "document", file_name)]

        for sec_start, sec_end, sec_type, sec_title in sec_spans:
            sec_text = doc.text[sec_start:sec_end].strip()
            if not sec_text:
                continue
            lead_trim = doc.text[sec_start:sec_end].find(sec_text[0])
            base_offset = sec_start + max(0, lead_trim)
            sec_doc = Document(
                text=sec_text,
                metadata={
                    "file_name": file_name,
                    "section_type": sec_type,
                    "section_title": sec_title,
                },
            )
            sub_nodes = splitter.get_nodes_from_documents([sec_doc])
            for part_idx, node in enumerate(sub_nodes, 1):
                sub_start = getattr(node, "start_char_idx", None)
                sub_end = getattr(node, "end_char_idx", None)
                if spans and sub_start is not None and sub_end is not None:
                    node.metadata["page_label"] = _page_label_for_span(
                        spans, base_offset + sub_start, base_offset + sub_end
                    )
                elif spans:
                    node.metadata["page_label"] = _page_label_for_span(
                        spans, sec_start, sec_end
                    )
                else:
                    node.metadata["page_label"] = "?"
                if len(sub_nodes) > 1:
                    node.metadata["section_part"] = f"{part_idx}/{len(sub_nodes)}"
                all_nodes.append(node)
    return all_nodes


def build_structure_aware_index(
    documents: list[Document] | None = None,
    max_chunk_tokens: int = DEFAULT_STRUCTURE_MAX_TOKENS,
    chunk_overlap: int = 64,
    save_dir: str | Path | None = None,
) -> VectorStoreIndex:
    """Load persisted structure-aware VectorStoreIndex or build and persist it."""
    persist_path = (
        Path(save_dir)
        if save_dir is not None
        else DEFAULT_STORAGE_DIR / f"structure_index_{max_chunk_tokens}"
    )
    if (persist_path / "docstore.json").is_file():
        storage_context = StorageContext.from_defaults(persist_dir=str(persist_path))
        return load_index_from_storage(storage_context)

    nodes = build_structure_aware_nodes(
        documents=documents,
        max_chunk_tokens=max_chunk_tokens,
        chunk_overlap=chunk_overlap,
    )
    persist_path.mkdir(parents=True, exist_ok=True)
    index = VectorStoreIndex(nodes)
    index.storage_context.persist(persist_dir=str(persist_path))
    return index


def get_structure_aware_query_engine(
    index: VectorStoreIndex,
    similarity_top_k: int = 2,
):
    """Return a structure-aware vector query engine (apples-to-apples with basic_v1)."""
    return index.as_query_engine(similarity_top_k=similarity_top_k)


def get_hybrid_query_engine(
    index: VectorStoreIndex,
    candidate_top_k: int = 10,
    similarity_top_k: int = 2,
    mode: FUSION_MODES = FUSION_MODES.RECIPROCAL_RANK,
) -> RetrieverQueryEngine:
    """Return a Hybrid (Dense + BM25) RRF query engine over an existing index.

    Explicitly sets mode=FUSION_MODES.RECIPROCAL_RANK (default in LlamaIndex is
    FUSION_MODES.SIMPLE min-max fusion) and num_queries=1 (no extra LLM query expansion).
    Notes:
    - QueryFusionRetriever._reciprocal_rerank_fusion hardcodes k=60.0 with 0-indexed ranks.
    - BM25Retriever.from_defaults(docstore=index.docstore) builds the BM25 index in memory
      on each call and assumes a flat leaf-node docstore (not hierarchical parent+leaf
      docstores like Auto-Merging).
    """
    dense_retriever = index.as_retriever(similarity_top_k=candidate_top_k)
    bm25_retriever = BM25Retriever.from_defaults(
        docstore=index.docstore,
        similarity_top_k=candidate_top_k,
    )
    fusion_retriever = QueryFusionRetriever(
        [dense_retriever, bm25_retriever],
        similarity_top_k=similarity_top_k,
        num_queries=1,
        mode=mode,
        use_async=False,
    )
    return RetrieverQueryEngine.from_args(fusion_retriever)

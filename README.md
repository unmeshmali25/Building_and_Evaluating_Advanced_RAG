# Building and Evaluating Advanced RAG

Compares **Basic**, **Sentence-Window**, and **Auto-Merging** RAG pipelines using LlamaIndex and TruLens (RAG Triad: Context Relevance, Groundedness, Answer Relevance) over two public AI compliance documents:

- **EU AI Act** (Regulation (EU) 2024/1689 — 144 pages)
- **NIST AI RMF 1.0** (NIST AI 100-1 — 48 pages)

Adapted from DeepLearning.AI's *Building and Evaluating Advanced RAG Applications* short course with a modern `uv` stack, OpenRouter models, and a fixed compliance evaluation set. See [NOTES.md](NOTES.md) for the PR log and mental-model takeaways.

## Stack

- **Environment:** `uv` + Python `3.12` (`pyproject.toml`, `uv.lock`)
- **RAG framework:** LlamaIndex (`Settings` API)
- **Generator LLM (student):** `nvidia/nemotron-3-super-120b-a12b` via OpenRouter
- **Embeddings:** local `BAAI/bge-small-en-v1.5`
- **Evaluator (teacher):** `deepseek/deepseek-v4.1-flash-1214` via TruLens `LiteLLM` (OpenRouter)
- **Tracing:** TruLens `TruLlama` OTEL spans persisted to `storage/trulens.sqlite`

## Quickstart

```bash
uv sync
cp .env.example .env   # add your OPENROUTER_API_KEY
uv run python scripts/fetch_corpus.py
```

`data/raw/` and `storage/` are gitignored and regenerated locally.

## Progress & Notebooks

- [x] `01_basic_rag.ipynb` — Basic RAG baseline over the 192 compliance PDF pages
- [x] `02a_judge_calibration.ipynb` — TruLens judge sanity check (`1.0` good / `0.0` bad across all 3 Triad metrics)
- [x] `02b_rag_triad_setup.ipynb` — `TruLlama` OTEL wiring and 2-question smoke test (`q02`, `q14`)
- [x] `02c_basic_rag_baseline_eval.ipynb` — Full 15-question Basic RAG baseline (`results/basic_rag_baseline.json`)
- [x] `02d_expected_points_coverage.ipynb` — Reference-based Expected Points Coverage metric (calibration + `basic_v1` gap analysis)
- [ ] `03_sentence_window_rag.ipynb` — Sentence-Window Retrieval + reranking *(upcoming)*
- [ ] `04_automerging_rag.ipynb` — Auto-Merging Retrieval + 3-way comparison *(upcoming)*

## Evaluation Results (`data/eval_questions.json` — 15 Questions)

### Overall Leaderboard

| Pipeline | Version | Context Rel | Groundedness | Answer Rel | Triad Mean | Coverage |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Basic RAG** (`top_k=2`) | `basic_v1` | `0.6556` | `0.8622` | `0.8667` | `0.7948` | `0.6583` |
| Sentence-Window + Rerank | *TBD* | — | — | — | — | — |
| Auto-Merging + Rerank | *TBD* | — | — | — | — | — |

### `basic_v1` by Category

| Category | Count | Context Rel | Groundedness | Answer Rel | Triad Mean | Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `direct_lookup` | 3 | `0.8333` | `1.0000` | `1.0000` | `0.9444` | `0.8056` |
| `exception_carveout` | 4 | `0.7084` | `0.7916` | `1.0000` | `0.8333` | `0.7396` |
| `temporal_trap` | 4 | `0.5833` | `0.7083` | `1.0000` | `0.7639` | `0.6979` |
| `cross_clause` | 4 | `0.5417` | `0.9833` | `0.5000` | `0.6750` | `0.4271` |

## Repository Layout

- `utils.py` — `.env` loading, OpenRouter LLM, local embeddings, corpus loader, and index builders
- `eval_utils.py` — TruLens provider, SQLite session, `TruLlama` RAG Triad metrics, `Expected Points Coverage` scorer, and JSON report helpers
- `scripts/fetch_corpus.py` — Reproducible downloader for EU AI Act and NIST AI RMF 1.0 PDFs
- `data/eval_questions.json` — 15 PDF-verified compliance questions with `expected_points` and `source_hint`
- `results/basic_rag_baseline.json` — Saved `basic_v1` scores, retrieved pages, and judge CoT traces
- `NOTES.md` — Concise PR history and conceptual notes
- `archive/blog_v1/` — Original Feb 2024 personal blog prototype

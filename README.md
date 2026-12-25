# Building and Evaluating Advanced RAG

Compares **Basic**, **Sentence-Window**, **Auto-Merging**, and **Structure-Aware** RAG pipelines using LlamaIndex and TruLens (RAG Triad: Context Relevance, Groundedness, Answer Relevance) plus reference-based Expected Points Coverage over two public AI compliance documents:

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
- [x] `03_sentence_window_rag.ipynb` — Sentence-Window (`w=3`) + reranking (`results/sentence_window_w3.json`: `Triad=0.6463`, `Cov=0.5194` — regressed vs. `basic_v1`, root causes diagnosed)
- [x] `04_automerging_rag.ipynb` — Auto-Merging (`[2048, 512, 128]`, `k=12→2`, `ratio>0.5`) + 3-way comparison (`results/automerging_rag.json`: `Triad=0.7473`, `Cov=0.5639` — beat `sentence_window_w3` across all metrics and set new best on `cross_clause` Coverage & `exception_carveout` Triad)
- [x] `05_structure_aware_rag.ipynb` — Structure-Aware `Article`/`Section` chunking (`max=1024`, `top_k=2`, no reranker) + 4-way comparison (`results/structure_aware_rag.json`: **`Triad=0.8028`** new overall leader, **`Groundedness=0.9083`**, **`cross_clause` Cov `0.5208`**, `Cov=0.6333`, `1.71s`, `4.31 MiB`)

## Evaluation Results (`data/eval_questions.json` — 15 Questions)

### Overall Leaderboard

| Pipeline | Version | Context Rel | Groundedness | Answer Rel | Triad Mean | Coverage | Latency | Index Size |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Structure-Aware** (`Article`/`Section`, `k=2`) | `structure_v1` | `0.6556` | **`0.9083`** | `0.8444` | **`0.8028`** | `0.6333` | **`1.71s`** | `4.31 MiB` |
| **Basic RAG** (`top_k=2`) | `basic_v1` | `0.6556` | `0.8622` | **`0.8667`** | `0.7948` | **`0.6583`** | `4.42s` | **`3.20 MiB`** |
| **Auto-Merging + Rerank** (`[2048,512,128]`, `k=12→2`) | `automerging_v1` | `0.6222` | `0.7754` | `0.8444` | `0.7473` | `0.5639` | `14.80s` | `20.36 MiB` |
| **Sentence-Window + Rerank** (`w=3`, `k=6→2`) | `sentence_window_w3` | `0.6111` | `0.7056` | `0.6222` | `0.6463` | `0.5194` | `11.13s` | `57.30 MiB` |

### By Category (4-Way: `basic_v1` vs. `sw_w3` vs. `am_v1` vs. `structure_v1`)

| Category | Count | `b_v1` Tri | `sw_w3` Tri | `am_v1` Tri | `sa_v1` Tri | `b_v1` Cov | `sw_w3` Cov | `am_v1` Cov | `sa_v1` Cov |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `direct_lookup` | 3 | **`0.9444`** | `0.9259` | `0.9213` | `0.9213` | `0.8056` | **`0.8889`** | `0.8056` | **`0.8889`** |
| `exception_carveout` | 4 | `0.8333` | `0.6666` | **`0.9097`** | `0.9028` | **`0.7396`** | `0.5104` | `0.6146` | `0.6458` |
| `temporal_trap` | 4 | **`0.7639`** | `0.5555` | `0.5416` | `0.6528` | **`0.6979`** | `0.3750` | `0.4167` | `0.5417` |
| `cross_clause` | 4 | `0.6750` | `0.5069` | `0.6602` | **`0.7639`** | `0.4271` | `0.3958` | `0.4792` | **`0.5208`** |

## Repository Layout

- `utils.py` — `.env` loading, OpenRouter LLM, local embeddings, corpus loaders, Basic / Sentence-Window / Auto-Merging / Structure-Aware (`Article`/`Section`) index & engine builders
- `eval_utils.py` — TruLens provider, SQLite session, `TruLlama` RAG Triad metrics, `Expected Points Coverage` scorer, and JSON report helpers
- `scripts/fetch_corpus.py` — Reproducible downloader for EU AI Act and NIST AI RMF 1.0 PDFs
- `data/eval_questions.json` — 15 PDF-verified compliance questions with `expected_points` and `source_hint`
- `results/basic_rag_baseline.json` — Saved `basic_v1` scores, retrieved pages, and judge CoT traces
- `results/sentence_window_w3.json` — Saved `sentence_window_w3` scores, retrieved pages, and judge CoT traces
- `results/automerging_rag.json` — Saved `automerging_v1` scores, retrieved page ranges, and judge CoT traces
- `results/structure_aware_rag.json` — Saved `structure_v1` scores, retrieved page ranges, and judge CoT traces
- `NOTES.md` — Concise PR history and conceptual notes
- `archive/blog_v1/` — Original Feb 2024 personal blog prototype

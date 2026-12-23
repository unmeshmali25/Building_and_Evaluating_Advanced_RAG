# Project Notes

Brief log of each PR and key mental-model takeaways. Updated with every PR.

## PR #2 — `chore/archive-blog-v1`
- Archived legacy blog prototype (`basic_rag.py`, `window_sentence_RAG.ipynb`, blog PDF, `sentence_index/`) into `archive/blog_v1/`.
- Expanded `.gitignore` for `.env`, `.venv/`, `data/raw/`, `storage/`, SQLite DBs, and caches.

## PR #3 — `chore/uv-setup`
- Migrated from stale `requirements.txt` to `uv` + Python `3.12` (`pyproject.toml`, `uv.lock`, `.python-version`, `.env.example`).
- Pinned OpenRouter models: `nvidia/nemotron-3-super-120b-a12b` (RAG) and `deepseek/deepseek-v4.1-flash-1214` (judge), plus local `BAAI/bge-small-en-v1.5` embeddings.

## PR #4 — `feat/fetch-compliance-corpus`
- Added `scripts/fetch_corpus.py` (`--force`, `%PDF-` check, atomic write, SHA-256) downloading EU AI Act (`144` pp) and NIST AI RMF 1.0 (`48` pp) into gitignored `data/raw/`.

## PR #5 — `feat/eval-questions`
- Added 15 PDF-verified compliance questions in `data/eval_questions.json`: `direct_lookup` (3), `exception_carveout` (4), `cross_clause` (4), `temporal_trap` (4).
- Reviewed via local UI and approved 15/15.

## PR #6 — `feat/basic-rag`
- Refactored `utils.py` onto LlamaIndex `Settings`, `OpenRouter`, and `HuggingFaceEmbedding` (`load_dotenv(..., override=True)`, zero import-time side effects).
- Added `01_basic_rag.ipynb` sample run (`q02` correct; `q04` missed Art. 6(4)/49(2); `q14` missed Art. 113 on `p.123`).

## PR #7 — `feat/trulens-judge-calibration`
- Added `eval_utils.py` (`LiteLLM` OpenRouter judge + SQLite `TruSession`) and `02a_judge_calibration.ipynb`.
- Sanity-check scores: `1.0` (good) vs `0.0` (bad) on Context Relevance, Groundedness, and Answer Relevance.
- **Mental model:**
  - `02a` is a *sanity check* of TruLens default prompts (`0–3` scale normalized to `0–1`, `temp=0`), not full calibration.
  - Real calibration grades messy borderline outputs against human labels — keep calibration examples separate from the 15-question RAG test set.
  - Key levers: rubric prompts, CoT/thinking, `temp=0`, few-shot examples, narrow scales + atomic claim decomposition, score-last parsing, cross-family judge (avoids self-bias), context grouping/aggregation, and human-agreement / verbosity-bias checks.
  - Golden `expected_points` catch omitted facts; RAG Triad diagnoses *which stage* broke (retrieval vs hallucination vs relevance) and works reference-free.

## PR #8 — `feat/trulens-rag-triad-wiring`
- Extended `eval_utils.py` with `TruLlama` + RAG Triad (`Context Relevance` per-chunk `mean`, `Groundedness` combined chunks, `Answer Relevance`).
- Smoke test `02b_rag_triad_setup.ipynb`: `q02` (`1.0 / 1.0 / 1.0`), `q14` (`0.333 / 0.667 / 1.0`).
- **Mental model:**
  - **Query Engine (Nemotron)** = *student* (searches PDFs, writes the answer).
  - **`TruLlama` + SQLite (`trulens_events` OTEL spans)** = *flight recorder* (logs query, post-rerank chunks, answer, scores, CoT, cost).
  - **Judge (DeepSeek)** = *teacher* (grades `(question, retrieved chunks, answer)` — does **not** answer itself).
  - Captured CoT is **DeepSeek's** reasoning (not Nemotron's). Citations alone miss misreadings or unsupported claims; evidence-first CoT keeps scores honest and makes drops debuggable.

## PR #9 — `feat/basic-rag-baseline-eval`
- Added report helpers (`extract_cot_explanations`, `build_eval_report`, `save_eval_report`) to `eval_utils.py`.
- Executed 15-question Basic RAG baseline (`02c_basic_rag_baseline_eval.ipynb`, saved to `results/basic_rag_baseline.json`):
  - **Overall:** Context Relevance `0.6556`, Groundedness `0.8622`, Answer Relevance `0.8667`, Mean `0.7948`.
  - **By category (mean):** `direct_lookup` `0.9444`, `exception_carveout` `0.8333`, `temporal_trap` `0.7639`, `cross_clause` `0.6750`.
- **Key failure patterns:**
  - `similarity_top_k=2` + flat chunking splits articles (`q08` missed `p.115`, `q09` missed `p.69`, `q12–q14` missed Art. 113 on `p.123`) and pulls only one doc on cross-doc queries (`q11` returned only NIST chunks, `Ans=0.0`).
  - `q15` got `Groundedness=0.0` despite a *correct* answer: retrieval pulled `nist:p1, p3` (missing the "voluntary" statement), proving the Triad catches pretraining-memory guesses.
- **Mental model (System prompt & student CoT):**
  - Low **Context Relevance** → fix **retrieval** (Sentence-Window, Reranking, Auto-Merging); no system prompt can recover unfetched pages (`q08`, `q09`, `q11`, `q12–q14`).
  - High Context Relevance + low **Groundedness / Answer Relevance** → inspect **Nemotron's CoT** + tune the **system prompt** (e.g., `q07`, `q15` using pretraining memory instead of abstaining).
  - **Controlled hill-climbing:** keep the system prompt frozen while comparing Basic → Sentence-Window → Auto-Merging, then test a dedicated single-knob system prompt PR (general rules only, never overfit to the 15 questions).


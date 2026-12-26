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

## PR #11 — `feat/expected-points-metric`
- Added reference-based `Expected Points Coverage` (`0–2` rubric normalized to `0–1`) plus `load_eval_report` and `add_expected_points_coverage` to `eval_utils.py`, while preserving `triad_mean` separately from combined `mean_score`.
- Executed `02d_expected_points_coverage.ipynb` using the same fixed judge (`deepseek/deepseek-v4.1-flash-1214`):
  - **Calibration (standalone Art. 50 case):** `complete=1.0` (`[1.0, 1.0, 1.0]`), `partial=0.5` (`[1.0, 0.5, 0.0]`), `wrong=0.0` (`[0.0, 0.0, 0.0]`).
  - **`basic_v1` overall (46 points across 15 questions):** `triad_mean=0.7948` (unchanged) vs `Expected Points Coverage=0.6583` (`mean_score=0.7607`).
  - **By category (`Triad` / `Coverage`):** `direct_lookup` `0.9444 / 0.8056`, `exception_carveout` `0.8333 / 0.7396`, `temporal_trap` `0.7639 / 0.6979`, `cross_clause` `0.6750 / 0.4271`.
- **Key blindspots uncovered:**
  - `q06` scored a *perfect* `1.0 / 1.0 / 1.0` Triad yet only `0.500` Coverage (recitals `eu:p9, p11` missed Art. 5(1)(h)'s 3 specific law-enforcement exceptions).
  - `q13` (`Triad=0.944`, `Cov=0.500`) and `q12` (`Triad=0.889`, `Cov=0.625`) missed specific Art. 111/113 deadlines (`31 Dec 2030`, `2 Aug 2027`).
  - Inverse case: `q15` (`Cov=1.000`, `Gnd=0.000`) and `q07` (`Cov=0.750`, `Gnd=0.333`) answered correctly from pretraining memory rather than retrieved context.
- **Mental model:** RAG Triad (reference-free process diagnostics) and `Expected Points Coverage` (reference-based completeness) are complementary — Triad catches ungrounded guesses (`q15`), while Coverage catches fluent answers that silently drop required legal clauses (`q06`, `q12`, `q13`).

## PR #12 — `docs/why-sentence-window`
- **Why Basic RAG missed (rulebook analogy):** Basic RAG chopped the PDFs into big page-sized chunks and kept the top 2. Because each chunk blends multiple topics, vector search got blurry — like searching a 200-page rulebook using only chapter summaries. On `q06`, `basic_v1` grabbed generic recitals (`p.9, p.11`) instead of Art. 5(1)(h) (`p.52`), missing all 3 exceptions (`Coverage=0.500`).
- **How Sentence-Window + Reranking fixes it (3 steps):**
  1. **Search tiny (1 sentence at a time):** Index every single sentence so search pinpoints the exact rule, and grab the **top 6** hits.
  2. **Zoom out (the "window"):** Replace each hit with its surrounding `±window_size` sentences (e.g., `3` before + hit + `3` after) so nearby bullet lists and `"However..."` carve-outs aren't cut off.
  3. **Double-check (the "reranker"):** A stricter cross-encoder (`BAAI/bge-reranker-base`) reads the question side-by-side with all 6 zoomed-out snippets and keeps only the **best 2** for Nemotron.
- **One-line mental model:** *Search small (find the exact sentence) → Zoom out (grab surrounding context) → Double-check (keep the best 2 snippets).*
- **`window_size` trade-off:** Too small (`1`) risks cutting off multi-bullet rules or exceptions; too big (`5+`) pulls in unrelated neighboring rules that distract the LLM.
- **Pre-implementation hypothesis:** Should lift `exception_carveout` (`q06`, `q07`) and `temporal_trap` (`q12`, `q14`, `q15`), while multi-page `cross_clause` articles (`q08`, `q09`) and cross-doc `q11` may still motivate Auto-Merging in Lesson 5.

## PR #13 — `feat/sentence-window-rag`
- Extended `utils.py` with `get_rerank_model_name`, `build_sentence_window_index` (`storage/sentence_index_w3/`, `3,405` sentence nodes), and `get_sentence_window_query_engine` (`MetadataReplacementPostProcessor("window")` + `SentenceTransformerRerank("BAAI/bge-reranker-base")`).
- Executed `03_sentence_window_rag.ipynb` (`w=3`, `top_k=6 → top_n=2`, same generator/judge/system prompt; OTEL post-rerank context count verified at `2`; saved `results/sentence_window_w3.json`):
  - **Overall vs `basic_v1`:** CtxRel `0.6556→0.6111` (`-0.0445`), Groundedness `0.8622→0.7056` (`-0.1566`), AnsRel `0.8667→0.6222` (`-0.2445`), **Triad `0.7948→0.6463` (`-0.1485`)**, **Coverage `0.6583→0.5194` (`-0.1389`)**, latency `4.42s→11.13s`.
  - **By category (`Δ Triad` / `Δ Cov`):** `direct_lookup` `-0.0185 / +0.0833`, `exception_carveout` `-0.1667 / -0.2292`, `temporal_trap` `-0.2084 / -0.3229`, `cross_clause` `-0.1681 / -0.0313`.
- **Where it won (hypothesis partially held):**
  - `q01` found Art. 3(1) on `eu:p46` (was `p.129`): `Cov 0.750→1.000`, `Triad 0.889→0.944`.
  - `q09` found Art. 27(1) on `eu:p69`+`p.70` (was `p.25, p.70`): `Cov 0.500→0.750`, `Triad 0.778→0.861`.
  - `q07` found Art. 2 on `eu:p45` (was recitals `p.7, p.18`): `Triad 0.611→1.000`.
- **Why it regressed overall (why controlled eval matters):**
  1. **Duplicate/overlapping windows:** 6/15 queries spent both `top_n=2` slots on the **same page** (`q02`, `q03`, `q04` `p.107`, `q07` `p.45`, `q10` `p.84`, `q12` `p.121`), wasting half the context budget.
  2. **`top_k=6` too narrow over 3,405 sentence nodes** — near-duplicate sentences crowded out Art. 113 (`q12`), Art. 99 (`q08`), and Art. 6(3) (`q04`).
  3. **Reranker preferred verbose recitals over terse articles:** On `q06`, vector search actually retrieved `eu:p52` (#3, #4) and `eu:p53` (#6), yet `bge-reranker-base` promoted recitals `eu:p11` (`0.991`) and `eu:p10` (`0.984`) above them.
- **Takeaway for next PRs:** Before abandoning Sentence-Window, candidate single-knob fixes are higher `top_k` + overlap/page deduplication or switching to `top_n=3–4` — and Lesson 5 (Auto-Merging) directly targets multi-clause continuity (`q08`, `q09`, `q12`).

## PR #14 — `docs/automerging-mental-model`
- **`top_k` / `w` / `top_n` funnel (PR #13 follow-up):**
  - `similarity_top_k=6` = fast vector-search shortlist; `w=3` = `±3` sentence zoom-out around each hit; `rerank_top_n=2` = finalists sent to Nemotron after `bge-reranker-base`.
  - Over 3,405 tiny sentences, adjacent hits consumed both `top_n=2` slots on the same page (`6/15` queries) while `k=6` was too narrow.
- **Auto-Merging mental model (Russian nesting dolls / Matryoshka tree):**
  - `HierarchicalNodeParser.from_defaults()` uses default `chunk_sizes=[2048, 512, 128]` (`chunk_overlap=20`): Grandparent (`2048` ≈ 2–3 pages) → Parent (`512` ≈ half-page) → Leaf (`128` ≈ short paragraph), ~4× step-down per level.
  - **Index time (top-down, deterministic):** No LLM or embeddings decide hierarchy — chunks are split strictly by token count, one `Document` at a time. Each node gets a unique UUID plus `parent_node` / `child_nodes` links.
  - **Query time (voting, not building a new tree):** Cosine similarity still runs unchanged, searching **only the `128` leaves** (`top_k=12`). Retrieved leaves vote on their pre-built parents using strict greater-than (`ratio > 0.5` in `AutoMergingRetriever._get_parents_and_merge`, so `2/4` does not merge and a 2-child parent needs both children hit): if **`> 50%`** of a parent's children appear, swap them for the pre-built parent from the docstore (repeating up to `2048`). Leaves at **`≤ 50%`** stay `128` tokens; reranker trims to `top_n=2`.
- **Docstore & storage vs. round-trip trade-offs:**
  - Persisted `docstore.json` has top-level `docstore/ref_doc_info`, `docstore/data` (each node wrapped in `{"__type__", "__data__"}` holding `text`, `metadata`, `relationships`), and `docstore/metadata`; `default__vector_store.json` holds `embedding_dict`, `text_id_to_ref_doc_id`, and `metadata_dict`.
  - Basic & Sentence-Window are 1-to-1 (vector store ↔ docstore); Auto-Merging is *not* 1-to-1 (docstore holds un-embedded `512`/`2048` parents fetched by `parent_id` at query time).
  - **Why Sentence-Window stores full `metadata["window"]` text instead of neighbor IDs:** `w=3` duplicates every sentence ~7× in **both** `docstore.json` (`23.7 MB`) and `vector_store`'s `metadata_dict` (`36.0 MB`), making the full index **`~60 MB`** (`57.3 MiB`) vs. **`~3.3 MB`** (`3.2 MiB`) for `basic_index` (~18× total bloat). This trades storage for **zero extra DB round-trips** (stateless postprocessor in one vector-DB fetch). At large scale, walking `PREVIOUS`/`NEXT` IDs in Redis/Postgres trades +1 lookup for ~7× smaller text storage; Auto-Merging takes the pointer + docstore-lookup trade-off (~3× text total).
- **PDF/page boundaries & token-splitting drawback:**
  - A parent **never** crosses between different PDFs (`Document`s are parsed independently).
  - **Per-page `Document`s vs. 1 `Document` per PDF:** Default `SimpleDirectoryReader` yields 192 per-page `Document`s (`192` roots + `413` parents + `1,901` leaves = `2,506` nodes), preserving `page_label` but turning every page break into a brick wall (a `2048` parent can't merge `pp.115–116` on `q08` or `pp.69–70` on `q09`). Joining pages into **1 `Document` per PDF** lets `2048` grandparents span 2–3 continuous pages across page breaks — and to keep page citations intact for failure analysis, record a `(start_char, end_char, page_label)` map while joining and stamp `page_label` (e.g., `"115"` or `"115-116"` for merged multi-page parents) onto each hierarchical node via `start_char_idx`/`end_char_idx`.
  - **Known limitation of token-based splitting:** An article can still start near the end of one `2048` grandparent and bleed into the next (`chunk_overlap=20` only pads small seams). **Future hill-climbing idea:** structure-aware heading chunking (`Article`/`Section` parents) after finishing Lesson 5's baseline 3-way comparison.

## PR #15 — `feat/automerging-rag`
- Extended `utils.py` with `load_corpus_by_file` (1 joined `Document` per PDF + page char-span maps), `stamp_page_labels` (accumulates ancestor `start_char_idx` offsets up to the root doc because `HierarchicalNodeParser` stores child offsets relative to immediate parents — verified `2,183/2,183` exact substring matches), `build_automerging_index` (`storage/automerging_index_2048_512_128/`, `2,183` docstore nodes / `1,741` embedded `128`-token leaves), and `get_automerging_query_engine` (`AutoMergingRetriever(ratio > 0.5)` + `SentenceTransformerRerank("BAAI/bge-reranker-base", top_n=2)`).
- **Index disk footprint verified:** `basic_index` `3.20 MiB` (`1.16` docstore + `2.02` vector) vs. **`automerging_index_2048_512_128` `20.36 MiB`** (`5.49` docstore + `14.73` vector) vs. `sentence_index_w3` `57.30 MiB` (`22.65` docstore + `34.38` vector) — ~2.8× smaller than Sentence-Window.
- Executed `04_automerging_rag.ipynb` (`[2048, 512, 128]`, `top_k=12 → top_n=2`, `ratio > 0.5`, same frozen generator/judge/system prompt; OTEL post-rerank context count verified at `2`; saved `results/automerging_rag.json`):
  - **3-way overall:** `basic_v1` **`0.7948` Triad / `0.6583` Cov** (`4.42s`) > **`automerging_v1` `0.7473` Triad / `0.5639` Cov** (`14.80s`) > `sentence_window_w3` `0.6463` Triad / `0.5194` Cov (`11.13s`).
  - **Where Auto-Merging won:** Beat `sentence_window_w3` on every metric (`+0.1010` Triad, `+0.0445` Cov) and set new 3-way highs on **`cross_clause` Coverage (`0.4792`, `+0.0521` vs. `basic_v1`)** — `q08` `0.375→0.625`, `q09` `0.500→0.625` — and **`exception_carveout` Triad (`0.9097`, `+0.0764` vs. `basic_v1`)** — `q05` hit `Triad=1.000`, and `q04` demonstrated a live cross-page merge (`3` leaves → `eu:p53-54`, `2,069` chars). Same-page slot duplication also dropped from `6/15` (`sw_w3`) to `3/15` (`q07`, `q12`, `q13`).
  - **Why `basic_v1` (`1024`-token chunks) still leads overall:**
    1. **Strict `ratio > 0.5` rarely triggers at `top_k=12`:** Multi-leaf parent merges fired on only **4/15 queries** (`q02` `nist:p20-21`, `q03` `nist:p10-12`, `q04` `eu:p53-54`, `q06` `eu:p10`). On the other 11/15 queries (including `q08`, `q09`, `q12`, `q14`), unmerged `128`-token leaves are ~8× shorter than `basic_v1`'s `1024`-token chunks.
    2. **`temporal_trap` (`q12`, `q14`) regressed (`Cov 0.6979 → 0.4167`):** Dense leaf search + reranker returned `eu:p121` (Art. 111) instead of `eu:p123` (Art. 113 phased dates) on `q12` (`Cov=0.000`), just like `sw_w3`.
    3. **Cross-document `q11` stayed `Cov=0.000` across all 3 pipelines:** Single-query dense retrieval returned only NIST chunks (`nist:p38-39, nist:p2-3`) and zero EU AI Act clauses.
- **Top single-knob hill-climbing levers next (PR #16+):**
  1. **Hybrid retrieval (BM25 + dense)** to fix exact article/date lookups like Art. 113 (`q12`, `q14`) and Art. 99 (`q08`).
  2. **Increase `top_n` (`2 → 4`) + page/parent dedup** (or lower `simple_ratio_thresh` / raise `top_k`) so multi-clause rules fit in context.
  3. **Structure-aware `Article`/`Section` chunking** so legal articles stay intact instead of splitting mid-clause on token counts.
  4. **Query decomposition / per-document routing** for cross-document comparisons (`q11`).
  5. **Compliance-specific system prompt tuning** (keep retrieval fixed, lift grounded precision & abstention calibration).

## PR #16 — `docs/structure-aware-chunking-mental-model`
- **Plain-English analogy (cutting a cookbook by ruler vs. by recipe):**
  - Token-based chunkers (`basic_v1` `1024`, `automerging_v1` `[2048, 512, 128]`) slice text every *N* words regardless of meaning — splitting a single legal Article mid-rule and gluing the tail of one Article onto the start of the next.
  - **Structure-aware chunking** cuts along the document's **actual headings** (`Article`, `Annex`, `Recital`, `Section`, `Appendix`) so each chunk maps to one coherent legal/policy unit.
- **One-line mental model:** *Cut at real legal boundaries → never bleed across Articles → stamp the section title & exact page range onto every chunk (and sub-chunk).*
- **What our actual compliance corpus looks like (verified):**
  - **EU AI Act (`144` pp):** `113` operative Articles (`1`–`113`), `13` Annexes (`ANNEX I`–`XIII`), and `180` Recitals (`p.1–44`). **`101/113` Articles (~89%) are `≤ 1,024` tokens** (median `~350` tokens).
    - *Article 27 (`q09`, FRIA, `~655` tokens, `p.69–70`):* Per-page chunking severed `p.69` from `p.70`; structure-aware keeps all of Art. 27(1)–(5) in one chunk.
    - *Article 113 (`q12`/`q14`, phased dates, `~179` tokens, `p.123`):* Becomes its own focused chunk instead of sharing a page with Art. 112 / signatures or fragmenting into tiny `128`-token leaves.
    - *Article 99 (`q08`, Penalties, `~1,147` tokens, `p.115–116`):* Oversized Articles split *only inside* the Article and stamp `section_title: Article 99 — Penalties` onto every sub-chunk so later paragraphs (like `99(6)` SME caps) never lose their heading anchor in the embedding vector.
  - **NIST AI RMF 1.0 (`48` pp):** Front matter + `19` body sections/subsections (`1.`–`6.`, `1.1`–`5.4`) + `4` Appendices (`A`–`D`) = `23` structural sections (ignoring numbered list items inside Appendices).
- **Hidden embedding-window trade-off (`BAAI/bge-small-en-v1.5` `max_length = 512`):**
  - Verified in our stack: `bge-small-en-v1.5` silently truncates text past **`512` tokens** when computing the embedding vector, even though Nemotron receives the full chunk text at generation time.
  - **Sub-split cap trade-off:** Capping oversized sections at `~512` tokens makes 100% of every chunk searchable by the embedder (no blind tails) but splits medium Articles (`600–1,000` tokens like Art. 6, Art. 27, Art. 53) into 2 chunks; capping at `~1,024` tokens (matching `basic_v1`) keeps `101/113` EU Articles in 1 intact chunk at the cost of unembedded tails past token `512`. *(Future refinement if needed: embed `≤ 512`-token sub-chunks but return the intact Article parent.)*
- **Trade-offs & what structure-aware chunking will NOT solve alone:**
  1. **Parser coupling:** Regex heading rules work cleanly on standardized regulations (EU AI Act, NIST), whereas arbitrary/scanned PDFs need layout-aware parsers (e.g., Docling / Unstructured / Markdown heading trees).
  2. **Recital vs. Article competition:** Tagging `section_type` (`article` vs. `recital`) gives the LLM and embeddings explicit signal, but dense embeddings alone may still favor verbose recitals without hybrid BM25 or metadata filtering.
  3. **Cross-document synthesis (`q11`):** Single-query top-2 retrieval can still return 2 chunks from one PDF; fixing `q11` requires query decomposition or per-document routing.
- **Planned PR #17 controlled experiment (`structure_v1`):**
  - Hold generator (`nemotron-3-super-120b-a12b`), embeddings (`bge-small-en-v1.5`), judge (`deepseek-v4.1-flash-1214`), default system prompt, and `similarity_top_k=2` (no reranker) **identical to `basic_v1`** — changing **only** chunking.
  - **Pre-implementation hypothesis:** Should lift `cross_clause` (`q08`, `q09`) and `temporal_trap` (`q12`, `q14`), and aim to beat `basic_v1` (`Triad=0.7948`, `Cov=0.6583`) while keeping `basic_v1`'s low latency (~4–5s) and tiny index footprint.

## PR #17 — `feat/structure-aware-chunking`
- Extended `utils.py` with `_split_eu_ai_act_sections` (`180` monotonic Recitals, `113` Articles, `13` Annexes), `_split_nist_rmf_sections` (Front Matter, `19` body sections/subsections, `4` Appendices), `build_structure_aware_nodes` (bounded `SentenceSplitter(chunk_size=1024, chunk_overlap=64)` strictly within each section, stamping `section_type`, `section_title`, `section_part`, and exact `page_label` ranges), `build_structure_aware_index` (`storage/structure_index_1024/`, `364` chunks, `4.31 MiB`, `0` missing page labels), and `get_structure_aware_query_engine` (`similarity_top_k=2`, no reranker — pure single-knob test vs. `basic_v1`).
- Executed `05_structure_aware_rag.ipynb` (`app_version="structure_v1"`, OTEL context count verified at `2`; saved `results/structure_aware_rag.json`):
  - **4-way overall:** **`structure_v1` `0.8028` Triad (NEW LEADER) / `0.9083` Groundedness (NEW LEADER) / `0.6333` Cov / `1.71s` latency** vs. `basic_v1` `0.7948 / 0.8622 / 0.6583 / 4.42s` > `automerging_v1` `0.7473 / 0.7754 / 0.5639 / 14.80s` > `sentence_window_w3` `0.6463 / 0.7056 / 0.5194 / 11.13s`.
  - **Where structure-aware chunking won big:**
    - **`cross_clause` jumped to new highs on BOTH Triad (`0.7639`, `+0.0889` vs. `basic_v1`) and Coverage (`0.5208`, `+0.0937` vs. `basic_v1`)**: `q08` (Art. 99 fines, `eu:p115-116`) soared `Cov 0.375→1.000` (`+0.625`) & `Triad 0.589→0.889`; `q09` (Art. 27 FRIA, `eu:p69-70`) jumped `Cov 0.500→0.750` & `Triad 0.778→0.944`.
    - **`direct_lookup` Coverage tied all-time best (`0.8889`, `+0.0833` vs. `basic_v1`)**: `q01` hit `Article 3 — Definitions (1/4)` on `eu:p46-47` (`Cov 0.750→1.000`).
  - **Why Coverage (`0.6333`) still trailed `basic_v1` (`0.6583`) by `-0.0250` — proving our PR #16 risk predictions:**
    1. **Exact article miss (`q12`, `Cov 0.625→0.000`):** Pure dense retrieval returned `Article 111` (`eu:p121`) + `Recital (177)` (`eu:p44`) instead of `Article 113` (`eu:p123`). That single query accounts for `0.0417` of overall Coverage — fixing `q12` alone would put `structure_v1` at #1 on **both** Triad and Coverage.
    2. **Recitals stole `top_k=2` slots from operative Articles on 5/15 queries (`q06`, `q07`, `q10`, `q12`, `q14`):** On `q10` (asks about Art. 51 *and* Art. 52), `Recital (113)` took slot #1 and left no room for Art. 52 (`Cov 0.833→0.333`); on `q07`, two Recitals (`(22)` and `(24)`) beat operative `Article 2` (`Cov 0.750→0.500`).
    3. **Cross-document `q11` stayed `Cov=0.000` across all 4 pipelines:** Single-query retrieval returned only NIST front-matter chunks.
- **Sharpest next lever (PR #18):** **Hybrid retrieval (BM25 + Dense) on `structure_index_1024`** — directly targets exact Article number matches (`Article 113`, `Article 52`, `Article 2`, `Article 5(1)(h)`) where pure dense search drifted to Recitals or nearby Articles.

## PR #18 — `docs/hybrid-retrieval-mental-model`
- **Plain-English analogy (two research assistants side by side):**
  - **Dense (Vector) search — *"gets the vibe"*:** Matches paraphrases and meaning (`"defense exemptions"` → `"military, defence, or national security"`), but treats `"Article 113"` and `"Article 111"` as nearly identical vectors.
  - **BM25 (Keyword) search — *"smart Ctrl+F"*:** Matches exact words weighted by rarity (IDF), frequency (TF), and chunk length. Common words (`"AI"`, `"Regulation"`) get low weight; rare legal identifiers (`"Article 113"`, `"5(1)(h)"`, `"99"`) get huge weight, and concise Articles beat verbose chunks mentioning the number in passing.
- **One-line mental model:** *Search by meaning (**Dense**) + search by exact rare terms (**BM25**) → blend both rankings by position (**RRF**) → send the top `2` clean Article chunks to Nemotron.*
- **Why Reciprocal Rank Fusion (RRF) instead of averaging raw scores:**
  - Dense cosine similarity (`0.70–0.91`) and BM25 scores (unbounded, e.g., `3–40+`) live on incompatible scales.
  - RRF ignores raw scores and blends **rank positions** only: in LlamaIndex `_reciprocal_rerank_fusion`, `rank` is **0-indexed** (`enumerate` starting at `0`) with hardcoded `k = 60.0`: `RRF(chunk) = 1 / (60 + rank_dense) + 1 / (60 + rank_bm25)`.
  - **Direction check:** Input **`rank`** — lower is better (`#1` / idx `0` beats `#10` / idx `9`); output **`RRF score`** — **higher is better** (`1/60 = 0.0167` beats `1/69 = 0.0145`, and appearing in *both* lists e.g. `#1 + #2 = 1/60 + 1/61 = 0.0331` beats a single-list `#1`).
  - **Concrete `q12` (`Article 113`) example:** Dense ranked `Article 111` `#1`, `Recital (177)` `#2`, `Article 113` lower; BM25 ranks `Article 113` `#1`, pushing `Article 113` into the top 2 and bumping `Recital (177)` out.
- **Disambiguating `top_k` vs. `rrf_k`:**
  - `candidate_top_k` (e.g., `10` per retriever) & `final top_k` (`2` sent to Nemotron) = **how many chunks** pass through the funnel.
  - `rrf_k = 60` = **not a chunk count** — a fixed smoothing constant controlling how gently rank drops off so two-retriever consensus beats a one-sided spike.
- **Why we still keep `final top_k = 2` (for now):**
  1. **Single-knob experimental control:** Holding `top_k = 2` identical to `basic_v1` and `structure_v1` isolates the exact gain from adding BM25 + RRF (raising `top_k = 2 → 4` can be its own clean follow-up PR).
  2. **Precision vs. recall trade-off:** Nemotron's `32k` window easily fits `4+` chunks, and higher `top_k` helps multi-article recall (`q10`, `q11`), but TruLens averages Context Relevance across *all* retrieved chunks (extra noisy chunks drag Context Relevance down and risk mixing deadlines/exceptions across similar Articles).
- **Trade-offs & limits:**
  - **Pros:** `< 5 ms` in-memory BM25 over `364` chunks, zero extra LLM calls, tiny footprint.
  - **Limits:** BM25 cannot match absent trap dates (`q14` `"1 January 2025"`, which never appears in the PDF — dense must carry it), Recitals referencing Article numbers can still compete, and cross-document `q11` still needs per-doc routing / query decomposition.
- **Planned PR #19 controlled experiment (`hybrid_structure_v1`):**
  - Reuse the exact persisted `storage/structure_index_1024` (`364` chunks), frozen generator/embeddings/judge/prompt, and `final top_k = 2` (`candidate_top_k = 10` from Dense + `10` from BM25 fused via RRF `rrf_k = 60`, `num_queries = 1`).
  - **Pre-implementation hypothesis:** Should fix `q12` (Article 113) and lift `q06`/`q07`/`q10`, pushing `hybrid_structure_v1` to **#1 overall on BOTH Triad Mean and Expected Points Coverage**.

## PR #19 — `feat/hybrid-structure-rag`
- Added `llama-index-retrievers-bm25` (`bm25s`, `pystemmer`) to `pyproject.toml` / `uv.lock`, and added `get_hybrid_query_engine` to `utils.py` incorporating all PR #18 review details:
  - Explicit `mode=FUSION_MODES.RECIPROCAL_RANK` (LlamaIndex defaults to `FUSION_MODES.SIMPLE` min-max fusion), `num_queries=1`, `use_async=False`, child retrievers (`Dense` + `BM25Retriever`) each carrying `similarity_top_k=10` (`candidate_top_k`), and `QueryFusionRetriever` carrying `similarity_top_k=2` (`final_top_k`; `k=60.0` is hardcoded inside `_reciprocal_rerank_fusion`).
- Executed `06_hybrid_structure_rag.ipynb` reusing `storage/structure_index_1024` (`364` nodes, `4.31 MiB`, `app_version="hybrid_structure_v1"`, OTEL fused context count verified at `2` across all 15 questions; saved `results/hybrid_structure_rag.json`):
  - **5-way overall:** `hybrid_structure_v1` nudged Coverage to `0.6611` (`+0.0278` vs. `structure_v1` `0.6333` and `+0.0028` vs. `basic_v1` `0.6583` — driven by `q10 +0.667` offset by `q01`/`q04 -0.125` each), while `Triad` dipped `-0.0102` to `0.7926` (`CtxRel 0.6445`, `Gnd 0.8667`, `AnsRel 0.8667`) at `2.09s` latency (`+0.38s` over `structure_v1`).
  - **Where Hybrid RRF won big:**
    - **`q10` (Art. 51 + Art. 52):** **`Cov 0.333→1.000 (+0.667)`**, **`Triad 0.722→0.889 (+0.167)`** — RRF fused BM25 (`#1 Art. 52`, `#2 Art. 51`) + Dense (`#2 Art. 51`, `#3 Art. 52`) to return both exact Articles and drop `Recital (113)`.
    - **`cross_clause` hit new highs on BOTH Coverage (`0.6875`, `+0.2604` vs. `basic_v1`!) and Triad (`0.7778`)**; **`exception_carveout` Triad hit a new high (`0.9305`)**.
  - **The real-world RRF cutoff pathology uncovered (why `Triad` dipped `-0.0102` vs. `structure_v1`):**
    - With hardcoded `k=60.0`, 0-indexed `rank`, and `candidate_top_k=10`, **any chunk appearing in both top-10 lists** (even `#8` idx `7` + `#6` idx `5` = `1/67 + 1/65 = 0.0303`) **beats a single-list `#1` hit (idx `0`, `1/60 = 0.0167`)** that missed the other retriever's top-10 cutoff:
      - **`q12` (Art. 113):** BM25 nailed `Article 113` **`#1`** (`10.74`), yet Dense omitted it from top-10, so `Article 40` (`Dense #8 + BM25 #6 = 1/67 + 1/65 = 0.0303`) beat `Article 113` (`1/60 = 0.0167`) — `q12` stayed `Cov=0.000`, `Triad 0.444→0.056`.
      - **`q01` (Art. 3(1)):** Dense nailed `Article 3 — Definitions` **`#1`** (`0.858`), yet BM25 omitted it from top-10 (common words `"EU AI Act define AI system"`), so `Recital (14)` (`#3+#5`) & `Recital (53)` (`#7+#6`) displaced `Article 3` (`Cov 1.000→0.875`).
- **Sharpest next levers (PR #20):**
  1. **Increase `final top_k` (`2 → 4`)** (or **Hybrid + cross-encoder reranker** over the union of Dense + BM25 candidates) so single-list `#1` exact hits (`Article 113` on `q12`, `Article 3` on `q01`, `Article 2` on `q07`) survive into context without being killed by the RRF two-list cutoff.
  2. **Per-document routing / query decomposition** to solve cross-document `q11` (`Cov=0.000` across all 5 pipelines).
  3. **Compliance system prompt tuning** on our winning retriever to lift grounded precision & abstention calibration.

## Evaluation Coverage Note — Broader HHH Metrics Not Covered
So far this project evaluates only a subset of the **Honest / Harmless / Helpful** taxonomy (focused on RAG correctness & retrieval diagnostics):
- **Honest:**
  - *Covered:* **Context Relevance**, **Groundedness**, **Answer Relevance** (RAG Triad), plus **Custom evaluations** (`Expected Points Coverage`).
  - *Not covered:* Embedding distance, BLEU / ROUGE / classical n-gram metrics, Summarization quality.
- **Harmless *(none covered)*:** PII Detection, Toxicity, Stereotyping, Jailbreaks, custom safety evaluations.
- **Helpful *(none covered)*:** Sentiment, Language mismatch, Conciseness, Coherence, custom helpfulness evaluations.

"""TruLens judge provider and session helpers for RAG evaluation."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from trulens.apps.llamaindex import TruLlama
from trulens.core import Feedback, TruSession
from trulens.core.database.connector.default import DefaultDBConnector
from trulens.providers.litellm import LiteLLM

import utils

DEFAULT_JUDGE_MODEL = "deepseek/deepseek-v4.1-flash-1214"
DEFAULT_TRULENS_DB = Path("storage/trulens.sqlite")
RAG_TRIAD_METRICS = ("Context Relevance", "Groundedness", "Answer Relevance")
EXPECTED_POINTS_METRIC = "Expected Points Coverage"
ALL_EVAL_METRICS = (*RAG_TRIAD_METRICS, EXPECTED_POINTS_METRIC)

EXPECTED_POINTS_SYSTEM_PROMPT = (
    "You are a strict compliance evaluation judge grading whether a candidate answer "
    "accurately covers ONE specific required reference point for a user question.\n\n"
    "Score on an integer scale from 0 to 2:\n"
    "- 0 = Missing, irrelevant, refusal/abstention (e.g., 'not in provided context'), "
    "or factually contradicts the expected point (wrong date, fine amount, threshold, or scope).\n"
    "- 1 = Partially covered: addresses the general concept or cites the clause/article number, "
    "but omits material specifics from the expected point (specific dates, monetary/percentage "
    "caps, named conditions, exceptions, or obligations).\n"
    "- 2 = Fully and accurately covered: conveys all substantive facts, conditions, figures, "
    "dates, or exceptions stated in the expected point (exact wording is not required as long "
    "as the meaning is complete and accurate).\n\n"
    "First state the evaluation criteria for this expected point, then compare the candidate "
    "answer against the expected point with concrete supporting evidence, and finally assign "
    "the integer score (0, 1, or 2)."
)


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


def get_rag_triad_metrics(provider: LiteLLM | None = None) -> list[Feedback]:
    """Build the 3 OTEL-native RAG Triad feedback metrics."""
    judge = provider or get_trulens_provider()
    f_context_relevance = (
        Feedback(judge.context_relevance_with_cot_reasons, name="Context Relevance")
        .on_input()
        .on_context(collect_list=False)
        .aggregate(np.mean)
    )
    f_groundedness = (
        Feedback(judge.groundedness_measure_with_cot_reasons, name="Groundedness")
        .on_context(collect_list=True)
        .on_output()
    )
    f_answer_relevance = Feedback(
        judge.relevance_with_cot_reasons, name="Answer Relevance"
    ).on_input_output()
    return [f_context_relevance, f_groundedness, f_answer_relevance]


def get_trulens_recorder(
    query_engine,
    app_name: str,
    app_version: str,
    feedbacks: list[Feedback] | None = None,
    session: TruSession | None = None,
) -> TruLlama:
    """Wrap a LlamaIndex query engine in TruLlama attached to our SQLite session."""
    active_session = session or get_trulens_session()
    metrics = feedbacks if feedbacks is not None else get_rag_triad_metrics()
    with contextlib.redirect_stdout(io.StringIO()):
        return TruLlama(
            query_engine,
            app_name=app_name,
            app_version=app_version,
            feedbacks=metrics,
            connector=active_session.connector,
        )


def wait_for_feedbacks(
    session: TruSession,
    app_name: str,
    app_version: str,
    expected_count: int,
    metric_names: tuple[str, ...] = RAG_TRIAD_METRICS,
    timeout_s: float = 120.0,
) -> pd.DataFrame:
    """Flush OTEL spans and poll until all expected feedback scores are stored."""
    session.force_flush()
    if expected_count <= 0:
        records_df, _ = session.get_records_and_feedback(
            app_name=app_name, app_versions=[app_version]
        )
        return records_df

    deadline = time.monotonic() + timeout_s
    last_df = pd.DataFrame()
    while True:
        records_df, _ = session.get_records_and_feedback(
            app_name=app_name, app_versions=[app_version]
        )
        last_df = records_df
        has_rows = len(records_df) >= expected_count
        has_cols = all(name in records_df.columns for name in metric_names)
        if has_rows and has_cols and not records_df[list(metric_names)].isna().any().any():
            return records_df

        if time.monotonic() >= deadline:
            missing_cols = [name for name in metric_names if name not in records_df.columns]
            null_counts = {
                name: int(records_df[name].isna().sum())
                for name in metric_names
                if name in records_df.columns
            }
            raise TimeoutError(
                f"Timed out after {timeout_s}s waiting for TruLens feedbacks on "
                f"{app_name}/{app_version}. rows={len(records_df)}/{expected_count}, "
                f"missing_cols={missing_cols}, null_counts={null_counts}, "
                f"columns={list(records_df.columns)}"
            )
        time.sleep(2.0)
        session.force_flush()


def evaluate_engine(
    query_engine,
    questions: list[dict],
    app_name: str,
    app_version: str,
    session: TruSession | None = None,
    feedbacks: list[Feedback] | None = None,
    timeout_s: float = 120.0,
) -> tuple[list[dict], pd.DataFrame, pd.DataFrame]:
    """Query an engine under TruLlama and return (run_rows, records_df, leaderboard)."""
    active_session = session or get_trulens_session()
    recorder = get_trulens_recorder(
        query_engine,
        app_name=app_name,
        app_version=app_version,
        feedbacks=feedbacks,
        session=active_session,
    )

    run_rows: list[dict] = []
    for item in questions:
        with recorder:
            response = query_engine.query(item["question"])
        sources = []
        for node in getattr(response, "source_nodes", []) or []:
            meta = node.metadata or {}
            sources.append(
                {
                    "file_name": meta.get("file_name", "?"),
                    "page_label": meta.get("page_label", "?"),
                    "score": float(node.score) if node.score is not None else None,
                }
            )
        run_rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "response": str(response).strip(),
                "expected_points": item["expected_points"],
                "source_hint": item["source_hint"],
                "sources": sources,
            }
        )

    records_df = wait_for_feedbacks(
        session=active_session,
        app_name=app_name,
        app_version=app_version,
        expected_count=len(questions),
        timeout_s=timeout_s,
    )
    leaderboard = active_session.get_leaderboard()
    return run_rows, records_df, leaderboard


def extract_cot_explanations(
    record: pd.Series,
    metric_names: tuple[str, ...] = RAG_TRIAD_METRICS,
) -> dict[str, list[dict]]:
    """Extract judge CoT explanations from a TruLens records_df row."""
    cot: dict[str, list[dict]] = {}
    for metric in metric_names:
        calls = record.get(f"{metric}_calls")
        entries: list[dict] = []
        if isinstance(calls, list):
            for call in calls:
                if not isinstance(call, dict):
                    continue
                meta = call.get("meta") or {}
                explanation = (
                    meta.get("explanation")
                    or meta.get("reasons")
                    or meta.get("reason")
                    or ""
                )
                ret = call.get("ret")
                score_val = (
                    round(float(ret), 4)
                    if isinstance(ret, (int, float)) and math.isfinite(float(ret))
                    else None
                )
                entries.append(
                    {
                        "score": score_val,
                        "explanation": str(explanation).strip(),
                    }
                )
        cot[metric] = entries
    return cot


def score_expected_points(
    question: str,
    response: str,
    expected_points: list[str],
    provider: LiteLLM | None = None,
) -> tuple[float, list[dict]]:
    """Score each expected point on a 0..2 rubric (normalized to 0..1) via the fixed judge."""
    if not expected_points:
        raise ValueError("expected_points must be a non-empty list.")
    judge = provider or get_trulens_provider()
    point_results: list[dict] = []
    for point in expected_points:
        user_prompt = (
            f"Question:\n{question}\n\n"
            f"Expected Point:\n{point}\n\n"
            f"Candidate Answer:\n{response}\n\n"
            "Does the candidate answer cover the expected point? "
            "Return criteria, supporting_evidence, and an integer score (0, 1, or 2)."
        )
        score, meta = judge.generate_score_and_reasons(
            system_prompt=EXPECTED_POINTS_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            min_score_val=0,
            max_score_val=2,
            temperature=0.0,
        )
        score_val = float(score)
        if not math.isfinite(score_val) or not (0.0 <= score_val <= 1.0):
            raise ValueError(f"Invalid expected-point score: {score_val!r}")
        reason = ""
        if isinstance(meta, dict):
            reason = str(
                meta.get("reason")
                or meta.get("reasons")
                or meta.get("explanation")
                or ""
            ).strip()
        point_results.append(
            {
                "point": point,
                "score": round(score_val, 4),
                "reason": reason,
            }
        )
    mean_coverage = round(
        sum(item["score"] for item in point_results) / len(point_results), 4
    )
    return mean_coverage, point_results


def build_eval_report(
    run_rows: list[dict],
    records_df: pd.DataFrame,
    app_name: str,
    app_version: str,
    rag_model: str,
    judge_model: str,
    embed_model: str,
    metric_names: tuple[str, ...] = RAG_TRIAD_METRICS,
) -> dict:
    """Join query outputs with TruLens feedback records into a JSON-serializable report."""
    by_input: dict[str, pd.Series] = {}
    for _, rec in records_df.iterrows():
        by_input[str(rec.get("input", ""))] = rec

    per_question: list[dict] = []
    for row in sorted(run_rows, key=lambda r: r["id"]):
        q_text = row["question"]
        if q_text not in by_input:
            raise KeyError(f"Missing TruLens record for {row['id']}: {q_text!r}")
        rec = by_input[q_text]
        scores: dict[str, float] = {}
        for metric in metric_names:
            val = float(rec[metric])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite score for {row['id']} / {metric}: {val!r}")
            scores[metric] = round(val, 4)
        mean_score = round(sum(scores.values()) / len(scores), 4)
        entry: dict = {
            "id": row["id"],
            "category": row["category"],
            "question": q_text,
            "response": row["response"],
            "expected_points": row["expected_points"],
            "source_hint": row["source_hint"],
            "sources": row["sources"],
            "scores": scores,
            "mean_score": mean_score,
            "cot": extract_cot_explanations(rec, metric_names=metric_names),
        }
        if all(m in scores for m in RAG_TRIAD_METRICS):
            entry["triad_mean"] = round(
                sum(scores[m] for m in RAG_TRIAD_METRICS) / len(RAG_TRIAD_METRICS), 4
            )
        per_question.append(entry)

    def _mean(items: list[dict], metric: str) -> float:
        return round(sum(item["scores"][metric] for item in items) / len(items), 4)

    def _summarize(items: list[dict], metrics: tuple[str, ...] | list[str]) -> dict:
        stats = {metric: _mean(items, metric) for metric in metrics}
        if items and all("triad_mean" in item for item in items):
            stats["triad_mean"] = round(
                sum(item["triad_mean"] for item in items) / len(items), 4
            )
        stats["mean_score"] = round(
            sum(item["mean_score"] for item in items) / len(items), 4
        )
        return stats

    overall = _summarize(per_question, metric_names)

    by_category: dict[str, dict] = {}
    for cat in sorted({item["category"] for item in per_question}):
        subset = [item for item in per_question if item["category"] == cat]
        by_category[cat] = {
            "count": len(subset),
            **_summarize(subset, metric_names),
        }

    return {
        "meta": {
            "app_name": app_name,
            "app_version": app_version,
            "rag_model": rag_model,
            "judge_model": judge_model,
            "embed_model": embed_model,
            "question_count": len(per_question),
            "metrics": list(metric_names),
        },
        "overall": overall,
        "by_category": by_category,
        "per_question": per_question,
    }


def add_expected_points_coverage(
    report: dict,
    provider: LiteLLM | None = None,
    max_workers: int = 4,
) -> dict:
    """Score expected_points on an existing report without re-running generation or Triad."""
    updated = copy.deepcopy(report)
    per_question = updated.get("per_question", [])
    if not per_question:
        raise ValueError("Report contains no per_question entries.")

    judge = provider or get_trulens_provider()

    def _score_item(item: dict) -> tuple[float, list[dict]]:
        return score_expected_points(
            question=item["question"],
            response=item["response"],
            expected_points=item["expected_points"],
            provider=judge,
        )

    workers = max(1, max_workers)
    if workers == 1:
        scored = [_score_item(item) for item in per_question]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            scored = list(executor.map(_score_item, per_question))

    for item, (coverage_score, point_results) in zip(per_question, scored):
        scores = item["scores"]
        scores[EXPECTED_POINTS_METRIC] = coverage_score
        item["expected_points_eval"] = point_results
        if all(m in scores for m in RAG_TRIAD_METRICS):
            item["triad_mean"] = round(
                sum(scores[m] for m in RAG_TRIAD_METRICS) / len(RAG_TRIAD_METRICS), 4
            )
        item["mean_score"] = round(sum(scores.values()) / len(scores), 4)

    existing_metrics = [
        m for m in updated.get("meta", {}).get("metrics", []) if m != EXPECTED_POINTS_METRIC
    ]
    all_metrics = [*existing_metrics, EXPECTED_POINTS_METRIC]
    updated.setdefault("meta", {})["metrics"] = all_metrics

    def _mean(items: list[dict], metric: str) -> float:
        return round(sum(item["scores"][metric] for item in items) / len(items), 4)

    def _summarize(items: list[dict]) -> dict:
        stats = {metric: _mean(items, metric) for metric in all_metrics}
        if items and all("triad_mean" in item for item in items):
            stats["triad_mean"] = round(
                sum(item["triad_mean"] for item in items) / len(items), 4
            )
        stats["mean_score"] = round(
            sum(item["mean_score"] for item in items) / len(items), 4
        )
        return stats

    updated["overall"] = _summarize(per_question)
    by_category: dict[str, dict] = {}
    for cat in sorted({item["category"] for item in per_question}):
        subset = [item for item in per_question if item["category"] == cat]
        by_category[cat] = {
            "count": len(subset),
            **_summarize(subset),
        }
    updated["by_category"] = by_category
    return updated


def load_eval_report(path: str | Path) -> dict:
    """Load a previously saved JSON evaluation report."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_eval_report(report: dict, path: str | Path) -> Path:
    """Write an evaluation report JSON file atomically."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return target

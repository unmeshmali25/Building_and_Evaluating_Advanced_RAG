"""TruLens judge provider and session helpers for RAG evaluation."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import time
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
        per_question.append(
            {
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
        )

    def _mean(items: list[dict], metric: str) -> float:
        return round(sum(item["scores"][metric] for item in items) / len(items), 4)

    overall = {metric: _mean(per_question, metric) for metric in metric_names}
    overall["mean_score"] = round(
        sum(item["mean_score"] for item in per_question) / len(per_question), 4
    )

    by_category: dict[str, dict] = {}
    for cat in sorted({item["category"] for item in per_question}):
        subset = [item for item in per_question if item["category"] == cat]
        cat_stats = {
            "count": len(subset),
            **{metric: _mean(subset, metric) for metric in metric_names},
            "mean_score": round(
                sum(item["mean_score"] for item in subset) / len(subset), 4
            ),
        }
        by_category[cat] = cat_stats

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


def save_eval_report(report: dict, path: str | Path) -> Path:
    """Write an evaluation report JSON file atomically."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return target

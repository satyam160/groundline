"""Evaluation runner executing golden sets and persisting side-by-side run diffs."""

import json
import logging
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.config import Settings
from app.core.exceptions import NotFoundError
from app.db.pool import AsyncDictPool, acquire_connection
from app.eval.dataset import load_golden_set
from app.eval.metrics import EvalAggregateMetrics, EvalCaseOutcome, aggregate_metrics, evaluate_case
from app.generation.prompts import get_prompt_template
from app.generation.query_service import QueryService
from app.generation.verifier import VerifiedCitation
from app.retrieval.models import RetrievalConfig, RetrievedChunk

logger = logging.getLogger(__name__)


class EvalRunConfig(BaseModel):
    """Versioned retrieval + prompt configuration recorded on each eval run."""

    top_k: int
    candidate_k: int
    rrf_k: int
    vector_weight: float
    lexical_weight: float
    min_rrf_score: float
    min_vector_similarity: float
    min_lexical_override_score: float
    strict_citations: bool
    prompt_version: str
    model_name: str


class EvalRunSummary(BaseModel):
    """Persisted evaluation run summary metrics."""

    id: int
    run_name: str
    dataset_path: str
    prompt_version: str
    config: dict[str, Any]
    metrics: EvalAggregateMetrics
    created_at: str


class EvalRunDetail(EvalRunSummary):
    """Evaluation run summary together with every individual case outcome."""

    cases: list[EvalCaseOutcome] = Field(default_factory=list)


class EvalCaseDiff(BaseModel):
    """Case-level transition between baseline and candidate evaluation runs."""

    case_id: str
    category: str
    query_text: str
    should_refuse: bool
    baseline_passed: bool | None
    candidate_passed: bool | None
    baseline_status: str | None
    candidate_status: str | None
    baseline_failure: str | None = None
    candidate_failure: str | None = None
    transition: Literal["improved", "regressed", "unchanged_pass", "unchanged_fail", "changed_set"]


class EvalRunComparison(BaseModel):
    """Side-by-side metric deltas and case diffs comparing two evaluation runs."""

    baseline: EvalRunSummary
    candidate: EvalRunSummary
    deltas: dict[str, float]
    case_diffs: list[EvalCaseDiff] = Field(default_factory=list)


class EvalRunner:
    """Executes golden benchmark suites against QueryService and persists results."""

    def __init__(
        self,
        pool: AsyncDictPool,
        query_service: QueryService,
        settings: Settings,
        *,
        workspace_root: Path | None = None,
    ) -> None:
        self._pool = pool
        self._query_service = query_service
        self._settings = settings
        self._workspace_root = (workspace_root or Path.cwd()).resolve()

    async def run_evaluation(
        self,
        *,
        run_name: str,
        dataset_path: str | None = None,
        retrieval_config: RetrievalConfig | None = None,
        prompt_version: str | None = None,
        strict_citations: bool | None = None,
    ) -> EvalRunDetail:
        """Execute all golden cases, compute aggregate metrics, and persist to Postgres."""
        ds_path = dataset_path or self._settings.eval_dataset_path
        p_version = prompt_version or self._settings.prompt_version
        get_prompt_template(p_version)

        strict = self._settings.strict_citations if strict_citations is None else strict_citations
        cfg = retrieval_config or RetrievalConfig(
            top_k=self._settings.top_k,
            candidate_k=self._settings.candidate_k,
            rrf_k=self._settings.rrf_k,
            vector_weight=self._settings.vector_weight,
            lexical_weight=self._settings.lexical_weight,
            min_rrf_score=self._settings.min_rrf_score,
            min_vector_similarity=self._settings.min_vector_similarity,
            min_lexical_override_score=self._settings.min_lexical_override_score,
        )

        cases = load_golden_set(ds_path, workspace_root=self._workspace_root)
        outcomes: list[EvalCaseOutcome] = []
        observed_model: str | None = None

        for case in cases:
            query_result = await self._query_service.execute_query(
                case.query,
                retrieval_config=cfg,
                prompt_version=p_version,
                strict_citations=strict,
                persist_log=False,
            )
            if query_result.model_name:
                observed_model = query_result.model_name
            outcomes.append(evaluate_case(case, query_result))

        metrics = aggregate_metrics(outcomes)
        config_snapshot = {
            **cfg.model_dump(),
            "strict_citations": strict,
            "prompt_version": p_version,
            "model_name": observed_model or self._configured_model_name(),
        }

        summary = await self._persist_eval_run(
            run_name=run_name,
            dataset_path=ds_path,
            prompt_version=p_version,
            config=config_snapshot,
            metrics=metrics,
            outcomes=outcomes,
        )
        logger.info(
            "Evaluation run completed",
            extra={
                "eval_run_id": summary.id,
                "run_name": run_name,
                "hit_at_k": metrics.hit_at_k,
                "mrr": metrics.mrr,
                "refusal_accuracy": metrics.refusal_accuracy,
                "citation_validity": metrics.citation_validity,
            },
        )
        return EvalRunDetail(**summary.model_dump(), cases=outcomes)

    def _configured_model_name(self) -> str:
        if self._settings.llm_provider == "openai_compatible":
            return self._settings.openai_generation_model
        return self._settings.gemini_generation_model

    async def list_runs(self, limit: int = 50) -> list[EvalRunSummary]:
        """Return historical evaluation runs ordered newest first."""
        bounded_limit = max(1, min(limit, 200))
        async with acquire_connection(self._pool) as conn:
            cur = await conn.execute(
                """
                SELECT id, run_name, dataset_path, prompt_version, config,
                       total_cases, answerable_cases, negative_cases,
                       hit_at_k, mrr, refusal_accuracy, citation_validity,
                       overall_pass_rate, p50_latency_ms, p95_latency_ms, created_at
                FROM eval_runs
                ORDER BY created_at DESC, id DESC
                LIMIT %s;
                """,
                (bounded_limit,),
            )
            rows = await cur.fetchall()
        return [self._row_to_summary(row) for row in rows]

    async def get_run_detail(self, run_id: int) -> EvalRunDetail:
        """Fetch an evaluation run summary and all associated case results."""
        async with acquire_connection(self._pool) as conn:
            run_cur = await conn.execute(
                """
                SELECT id, run_name, dataset_path, prompt_version, config,
                       total_cases, answerable_cases, negative_cases,
                       hit_at_k, mrr, refusal_accuracy, citation_validity,
                       overall_pass_rate, p50_latency_ms, p95_latency_ms, created_at
                FROM eval_runs
                WHERE id = %s;
                """,
                (run_id,),
            )
            run_row = await run_cur.fetchone()
            if run_row is None:
                raise NotFoundError(f"Evaluation run {run_id} not found.")

            case_cur = await conn.execute(
                """
                SELECT case_id, category, query_text, should_refuse, expected_sources,
                       actual_status, hit, reciprocal_rank, refusal_correct,
                       citation_valid, passed, answer, failure_reason,
                       max_rrf_score, latency_ms, retrieved_chunks, citations
                FROM eval_case_results
                WHERE eval_run_id = %s
                ORDER BY id ASC;
                """,
                (run_id,),
            )
            case_rows = await case_cur.fetchall()

        summary = self._row_to_summary(run_row)
        cases = [
            EvalCaseOutcome(
                case_id=str(row["case_id"]),
                category=str(row["category"]),
                query_text=str(row["query_text"]),
                should_refuse=bool(row["should_refuse"]),
                expected_sources=list(row["expected_sources"] or []),
                actual_status=row["actual_status"],
                hit=bool(row["hit"]),
                reciprocal_rank=float(row["reciprocal_rank"]),
                refusal_correct=bool(row["refusal_correct"]),
                citation_valid=row["citation_valid"],
                passed=bool(row["passed"]),
                answer=row["answer"],
                failure_reason=row["failure_reason"],
                max_rrf_score=float(row["max_rrf_score"]),
                latency_ms=float(row["latency_ms"]),
                retrieved_chunks=[
                    RetrievedChunk.model_validate(c) for c in (row["retrieved_chunks"] or [])
                ],
                citations=[VerifiedCitation.model_validate(c) for c in (row["citations"] or [])],
            )
            for row in case_rows
        ]
        return EvalRunDetail(**summary.model_dump(), cases=cases)

    async def compare_runs(self, *, baseline_id: int, candidate_id: int) -> EvalRunComparison:
        """Compute side-by-side metric deltas and per-case regressions between two runs."""
        baseline = await self.get_run_detail(baseline_id)
        candidate = await self.get_run_detail(candidate_id)

        bm = baseline.metrics
        cm = candidate.metrics
        deltas = {
            "hit_at_k": round(cm.hit_at_k - bm.hit_at_k, 4),
            "mrr": round(cm.mrr - bm.mrr, 4),
            "refusal_accuracy": round(cm.refusal_accuracy - bm.refusal_accuracy, 4),
            "citation_validity": round(cm.citation_validity - bm.citation_validity, 4),
            "overall_pass_rate": round(cm.overall_pass_rate - bm.overall_pass_rate, 4),
            "p50_latency_ms": round(cm.p50_latency_ms - bm.p50_latency_ms, 2),
            "p95_latency_ms": round(cm.p95_latency_ms - bm.p95_latency_ms, 2),
        }

        base_map = {c.case_id: c for c in baseline.cases}
        cand_map = {c.case_id: c for c in candidate.cases}
        ordered_ids = list(
            dict.fromkeys(
                [*(c.case_id for c in baseline.cases), *(c.case_id for c in candidate.cases)]
            )
        )

        diffs: list[EvalCaseDiff] = []
        for cid in ordered_ids:
            b = base_map.get(cid)
            c = cand_map.get(cid)
            ref = c or b
            assert ref is not None
            if b is None or c is None:
                transition: Literal[
                    "improved", "regressed", "unchanged_pass", "unchanged_fail", "changed_set"
                ] = "changed_set"
            elif not b.passed and c.passed:
                transition = "improved"
            elif b.passed and not c.passed:
                transition = "regressed"
            elif b.passed and c.passed:
                transition = "unchanged_pass"
            else:
                transition = "unchanged_fail"

            diffs.append(
                EvalCaseDiff(
                    case_id=cid,
                    category=ref.category,
                    query_text=ref.query_text,
                    should_refuse=ref.should_refuse,
                    baseline_passed=b.passed if b else None,
                    candidate_passed=c.passed if c else None,
                    baseline_status=b.actual_status if b else None,
                    candidate_status=c.actual_status if c else None,
                    baseline_failure=b.failure_reason if b else None,
                    candidate_failure=c.failure_reason if c else None,
                    transition=transition,
                )
            )

        return EvalRunComparison(
            baseline=EvalRunSummary(**baseline.model_dump(exclude={"cases"})),
            candidate=EvalRunSummary(**candidate.model_dump(exclude={"cases"})),
            deltas=deltas,
            case_diffs=diffs,
        )

    async def _persist_eval_run(
        self,
        *,
        run_name: str,
        dataset_path: str,
        prompt_version: str,
        config: dict[str, Any],
        metrics: EvalAggregateMetrics,
        outcomes: list[EvalCaseOutcome],
    ) -> EvalRunSummary:
        async with acquire_connection(self._pool) as conn, conn.transaction():
            cur = await conn.execute(
                """
                INSERT INTO eval_runs (
                    run_name, dataset_path, prompt_version, config,
                    total_cases, answerable_cases, negative_cases,
                    hit_at_k, mrr, refusal_accuracy, citation_validity,
                    overall_pass_rate, p50_latency_ms, p95_latency_ms
                )
                VALUES (
                    %s, %s, %s, %s::jsonb,
                    %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s, %s
                )
                RETURNING id, created_at;
                """,
                (
                    run_name,
                    dataset_path,
                    prompt_version,
                    json.dumps(config),
                    metrics.total_cases,
                    metrics.answerable_cases,
                    metrics.negative_cases,
                    metrics.hit_at_k,
                    metrics.mrr,
                    metrics.refusal_accuracy,
                    metrics.citation_validity,
                    metrics.overall_pass_rate,
                    metrics.p50_latency_ms,
                    metrics.p95_latency_ms,
                ),
            )
            run_row = await cur.fetchone()
            assert run_row is not None
            run_id = int(run_row["id"])
            created_at = run_row["created_at"].isoformat()

            case_rows = [
                (
                    run_id,
                    o.case_id,
                    o.category,
                    o.query_text,
                    o.should_refuse,
                    json.dumps(o.expected_sources),
                    o.actual_status,
                    o.hit,
                    o.reciprocal_rank,
                    o.refusal_correct,
                    o.citation_valid,
                    o.passed,
                    o.answer,
                    o.failure_reason,
                    o.max_rrf_score,
                    o.latency_ms,
                    json.dumps([c.model_dump() for c in o.retrieved_chunks]),
                    json.dumps([c.model_dump() for c in o.citations]),
                )
                for o in outcomes
            ]
            async with conn.cursor() as batch_cur:
                await batch_cur.executemany(
                    """
                    INSERT INTO eval_case_results (
                        eval_run_id, case_id, category, query_text, should_refuse,
                        expected_sources, actual_status, hit, reciprocal_rank,
                        refusal_correct, citation_valid, passed, answer, failure_reason,
                        max_rrf_score, latency_ms, retrieved_chunks, citations
                    )
                    VALUES (
                        %s, %s, %s, %s, %s,
                        %s::jsonb, %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        %s, %s, %s::jsonb, %s::jsonb
                    );
                    """,
                    case_rows,
                )

        return EvalRunSummary(
            id=run_id,
            run_name=run_name,
            dataset_path=dataset_path,
            prompt_version=prompt_version,
            config=config,
            metrics=metrics,
            created_at=created_at,
        )

    @staticmethod
    def _row_to_summary(row: dict[str, Any]) -> EvalRunSummary:
        return EvalRunSummary(
            id=int(row["id"]),
            run_name=str(row["run_name"]),
            dataset_path=str(row["dataset_path"]),
            prompt_version=str(row["prompt_version"]),
            config=dict(row["config"] or {}),
            metrics=EvalAggregateMetrics(
                total_cases=int(row["total_cases"]),
                answerable_cases=int(row["answerable_cases"]),
                negative_cases=int(row["negative_cases"]),
                hit_at_k=float(row["hit_at_k"]),
                mrr=float(row["mrr"]),
                refusal_accuracy=float(row["refusal_accuracy"]),
                citation_validity=float(row["citation_validity"]),
                overall_pass_rate=float(row["overall_pass_rate"]),
                p50_latency_ms=float(row["p50_latency_ms"]),
                p95_latency_ms=float(row["p95_latency_ms"]),
            ),
            created_at=row["created_at"].isoformat(),
        )

"""CLI evaluation harness for running and comparing Groundline benchmark runs."""

import argparse
import asyncio
import sys
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.pool import create_and_init_pool
from app.eval.runner import EvalRunner
from app.generation.factory import build_embedding_provider, build_generation_provider
from app.generation.query_service import QueryService
from app.ingestion.service import IngestionService, load_directory_documents
from app.retrieval.models import RetrievalConfig
from app.retrieval.service import HybridRetriever


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Groundline golden RAG evaluation against PostgreSQL + pgvector."
    )
    parser.add_argument("--run-name", required=True, help="Label for this evaluation run.")
    parser.add_argument(
        "--dataset",
        default=None,
        help="Path to golden JSONL file (defaults to GROUNDLINE_EVAL_DATASET_PATH).",
    )
    parser.add_argument(
        "--ingest-dir",
        default=None,
        help="Optional directory of docs to ingest idempotently before evaluating.",
    )
    parser.add_argument("--prompt-version", default=None, help="Prompt version (e.g., v1, v2).")
    parser.add_argument("--top-k", type=int, default=None, help="Override retrieval top_k.")
    parser.add_argument(
        "--min-rrf-score",
        type=float,
        default=None,
        help="Override pre-generation min_rrf_score threshold.",
    )
    parser.add_argument(
        "--min-vector-similarity",
        type=float,
        default=None,
        help="Override pre-generation min_vector_similarity threshold.",
    )
    parser.add_argument(
        "--compare-to",
        type=int,
        default=None,
        help="Optional baseline eval_run_id to compute side-by-side deltas.",
    )
    return parser.parse_args()


async def _async_main(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings.log_level)

    pool = await create_and_init_pool(settings)
    try:
        embedder = build_embedding_provider(settings)
        generator = build_generation_provider(settings)
        retriever = HybridRetriever(pool, embedder, settings)
        ingestion_service = IngestionService(pool, embedder, settings)
        query_service = QueryService(pool, retriever, generator, settings)
        runner = EvalRunner(pool, query_service, settings, workspace_root=Path.cwd())

        if args.ingest_dir:
            docs = load_directory_documents(Path(args.ingest_dir), workspace_root=Path.cwd())
            ingest_results = await ingestion_service.ingest_documents(docs)
            print(
                f"Ingestion: total={len(ingest_results)} "
                f"ingested={sum(r.status == 'ingested' for r in ingest_results)} "
                f"updated={sum(r.status == 'updated' for r in ingest_results)} "
                f"skipped={sum(r.status == 'skipped' for r in ingest_results)}"
            )

        cfg = RetrievalConfig(
            top_k=args.top_k if args.top_k is not None else settings.top_k,
            candidate_k=settings.candidate_k,
            rrf_k=settings.rrf_k,
            vector_weight=settings.vector_weight,
            lexical_weight=settings.lexical_weight,
            min_rrf_score=(
                args.min_rrf_score if args.min_rrf_score is not None else settings.min_rrf_score
            ),
            min_vector_similarity=(
                args.min_vector_similarity
                if args.min_vector_similarity is not None
                else settings.min_vector_similarity
            ),
            min_lexical_override_score=settings.min_lexical_override_score,
        )

        detail = await runner.run_evaluation(
            run_name=args.run_name,
            dataset_path=args.dataset,
            retrieval_config=cfg,
            prompt_version=args.prompt_version,
        )
        m = detail.metrics
        print(f"\nEvaluation Run #{detail.id} [{detail.run_name}] ({detail.prompt_version})")
        print("-" * 64)
        print(
            f"Total Cases       : {m.total_cases} "
            f"({m.answerable_cases} answerable, {m.negative_cases} negative)"
        )
        print(f"Hit@{cfg.top_k:<2}            : {m.hit_at_k:.4f}")
        print(f"MRR               : {m.mrr:.4f}")
        print(f"Refusal Accuracy  : {m.refusal_accuracy:.4f}")
        print(f"Citation Validity : {m.citation_validity:.4f}")
        print(f"Overall Pass Rate : {m.overall_pass_rate:.4f}")
        print(f"Latency p50 / p95 : {m.p50_latency_ms:.2f} ms / {m.p95_latency_ms:.2f} ms")

        failed = [c for c in detail.cases if not c.passed]
        if failed:
            print(f"\nFailed Cases ({len(failed)}):")
            for case in failed:
                print(f"  - {case.case_id} [{case.actual_status}]: {case.failure_reason}")

        if args.compare_to is not None:
            comp = await runner.compare_runs(baseline_id=args.compare_to, candidate_id=detail.id)
            print(f"\nDiff vs Run #{args.compare_to} [{comp.baseline.run_name}]:")
            for metric_name, delta in comp.deltas.items():
                sign = "+" if delta >= 0 else ""
                print(f"  {metric_name:<20}: {sign}{delta}")
    finally:
        await pool.close()
    return 0


def main() -> int:
    args = _parse_args()
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    sys.exit(main())

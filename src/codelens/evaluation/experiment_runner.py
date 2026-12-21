"""Run one experiment: build the index described by a config, evaluate retrieval on the fixed
dataset, and record everything needed to reproduce and compare the run.

Only runs on a ``frozen`` dataset are registered (``registry.csv``); runs on a ``draft`` dataset
are written under ``results/draft/`` and never enter the registry.
"""

import csv
import importlib.metadata
import logging
import platform
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, model_validator

from codelens.chunking import (
    ChunkStats,
    EmbeddingText,
    Strategy,
    chunk_files,
    compute_chunk_stats,
    create_chunker,
    embedding_text,
)
from codelens.config import Settings
from codelens.embeddings import (
    CachedEmbedder,
    Embedder,
    EmbeddingCache,
    SentenceTransformerEmbedder,
)
from codelens.evaluation.dataset import DatasetError, load_dataset, resolve_dataset
from codelens.evaluation.retrieval_metrics import (
    Metrics,
    aggregate,
    covered_entities,
    judge,
    score_question,
)
from codelens.indexing import index_chunks
from codelens.ingestion import (
    FilterConfig,
    RepoInfo,
    clone_repository,
    collect_source_files,
)
from codelens.retrieval import RetrievalConfig, build_retriever
from codelens.retrieval.reranker import CrossEncoderReranker, Reranker
from codelens.vectorstore import QdrantStore, collection_name_for

logger = logging.getLogger(__name__)


class ChunkingConfig(BaseModel):
    strategy: Strategy
    max_chars: int
    overlap_chars: int = 0


class ExperimentConfig(BaseModel):
    id: str
    description: str
    hypothesis: str
    dataset: str  # path to the dataset JSON
    repo_url: str
    include_paths: list[str]
    chunking: ChunkingConfig
    retrieval: RetrievalConfig = RetrievalConfig()
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_text: EmbeddingText = "raw"  # what is embedded; stored and cited text stays raw
    ks: list[int] = [1, 3, 5, 10]
    min_overlap_fraction: float = 0.5

    @model_validator(mode="after")
    def _top_k_covers_ks(self) -> "ExperimentConfig":
        if self.retrieval.top_k < max(self.ks):
            raise ValueError("retrieval.top_k must be >= max(ks)")
        return self


class QuestionResult(BaseModel):
    id: str
    category: str
    difficulty: str
    metrics: Metrics
    expected: list[str]  # "file:start-end name"
    retrieved: list[dict[str, Any]]  # rank, location, score, covers (entity names), file_relevant


class ExperimentResult(BaseModel):
    run_id: str
    experiment_id: str
    date: str
    config: ExperimentConfig
    dataset_version: str
    dataset_status: str
    dataset_sha256: str
    repo: str
    repo_commit: str
    chunk_stats: ChunkStats
    index_seconds: float
    latency_ms: dict[str, float]
    stage_latency_ms: dict[
        str, dict[str, float]
    ] = {}  # per pipeline stage (dense, bm25, rerank, ...)
    n_questions: int
    metrics: Metrics
    by_category: dict[str, Metrics]
    questions: list[QuestionResult]
    environment: dict[str, str]
    observations: str = ""  # filled in by hand after reading the results


def _environment() -> dict[str, str]:
    def version(pkg: str) -> str:
        try:
            return importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            return "unknown"

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "sentence-transformers": version("sentence-transformers"),
        "qdrant-client": version("qdrant-client"),
    }


def _latency_summary(seconds: list[float]) -> dict[str, float]:
    ms = np.array(seconds) * 1000
    return {
        "mean": round(float(ms.mean()), 2),
        "p50": round(float(np.percentile(ms, 50)), 2),
        "p95": round(float(np.percentile(ms, 95)), 2),
        "max": round(float(ms.max()), 2),
    }


def run_experiment(
    config: ExperimentConfig,
    settings: Settings,
    results_dir: Path,
    *,
    repo: RepoInfo | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
) -> tuple[ExperimentResult, Path]:
    """Index, evaluate, write the result JSON, and (for frozen datasets) append to the registry.

    ``repo``, ``embedder`` and ``reranker`` can be injected (tests); by default the repo is
    cloned/reused and the configured models are loaded (only those the retrieval pipeline needs).
    """
    dataset, dataset_sha = load_dataset(Path(config.dataset))
    if sorted(config.include_paths) != sorted(dataset.scope):
        raise DatasetError(
            f"Config include_paths {config.include_paths} differ from dataset scope {dataset.scope}"
        )
    repo = repo or clone_repository(config.repo_url, settings.repos_dir)
    if repo.commit != dataset.repo_commit:
        raise DatasetError(
            f"Checkout is at {repo.commit}, but the dataset is verified against "
            f"{dataset.repo_commit}. Refusing to evaluate against different code."
        )
    truth = resolve_dataset(dataset, repo.root)

    files = collect_source_files(
        repo.root,
        FilterConfig(
            include_paths=tuple(config.include_paths),
            max_file_bytes=settings.max_file_bytes,
            max_total_bytes=settings.max_total_bytes,
            max_files=settings.max_files,
        ),
    )
    chunks = chunk_files(
        create_chunker(
            config.chunking.strategy, config.chunking.max_chars, config.chunking.overlap_chars
        ),
        files,
    )
    stats = compute_chunk_stats(chunks, config.chunking.max_chars)
    logger.info("%s: %d files -> %d chunks", config.id, len(files), stats.count)

    spec = config.retrieval
    cache: EmbeddingCache | None = None
    if embedder is None and spec.needs_embedder:
        cache = EmbeddingCache(settings.embedding_cache_path)
        embedder = CachedEmbedder(
            SentenceTransformerEmbedder(
                config.embedding_model,
                batch_size=settings.embedding_batch_size,
                device=settings.embedding_device,
            ),
            cache,
        )
    if spec.rerank and reranker is None:
        reranker = CrossEncoderReranker(spec.rerank.model, device=settings.embedding_device)

    store: QdrantStore | None = None
    index_seconds = 0.0
    try:
        if spec.needs_dense_index:
            if embedder is None:
                raise DatasetError("dense retrieval needs an embedder")
            collection = collection_name_for(repo.name, f"exp-{config.id.lower()}")
            store = QdrantStore.local(settings.qdrant_path, collection)
            index_stats = index_chunks(
                chunks,
                embedder,
                store,
                metadata={
                    "repo": repo.name,
                    "commit": repo.commit,
                    "experiment": config.id,
                    "chunking": config.chunking.model_dump(),
                    "embedding_text": config.embedding_text,
                },
                embed_text=lambda chunk: embedding_text(chunk, config.embedding_text),
            )
            index_seconds = index_stats.seconds
        retriever = build_retriever(
            spec, chunks=chunks, embedder=embedder, store=store, reranker=reranker
        )
        retriever.retrieve("warm-up query", spec.top_k)  # exclude model warm-up cost

        question_results: list[QuestionResult] = []
        latencies: list[float] = []
        stage_samples: dict[str, list[float]] = defaultdict(list)
        for item in truth:
            started = time.perf_counter()
            hits = retriever.retrieve(item.question.question, spec.top_k)
            latencies.append(time.perf_counter() - started)
            for stage, seconds in getattr(retriever, "timings", {}).items():
                stage_samples[stage].append(seconds)

            chunks_ranked = [h.chunk for h in hits]
            judgement = judge(chunks_ranked, item, config.min_overlap_fraction)
            covered_names = [
                [
                    item.entities[i].name
                    for i in covered_entities(c, item, config.min_overlap_fraction)
                ]
                for c in chunks_ranked
            ]
            question_results.append(
                QuestionResult(
                    id=item.question.id,
                    category=item.question.category,
                    difficulty=item.question.difficulty,
                    metrics=score_question(judgement, item, config.ks),
                    expected=[
                        f"{e.file}:{e.start_line}-{e.end_line} {e.name} ({e.role})"
                        for e in item.entities
                    ],
                    retrieved=[
                        {
                            "rank": rank,
                            "location": (
                                f"{h.chunk.file_path}:{h.chunk.start_line}-{h.chunk.end_line}"
                            ),
                            "score": round(h.score, 4),
                            "covers": names,
                            "file_relevant": judgement.file_relevant[rank - 1],
                        }
                        for rank, (h, names) in enumerate(zip(hits, covered_names, strict=True), 1)
                    ],
                )
            )
    finally:
        if store is not None:
            store.close()
        if cache is not None:
            cache.close()

    now = datetime.now(UTC)
    result = ExperimentResult(
        run_id=f"{config.id}-{now:%Y%m%dT%H%M%SZ}",
        experiment_id=config.id,
        date=now.isoformat(timespec="seconds"),
        config=config,
        dataset_version=dataset.dataset_version,
        dataset_status=dataset.status,
        dataset_sha256=dataset_sha,
        repo=repo.name,
        repo_commit=repo.commit or "",
        chunk_stats=stats,
        index_seconds=round(index_seconds, 2),
        latency_ms=_latency_summary(latencies),
        stage_latency_ms={k: _latency_summary(v) for k, v in stage_samples.items()},
        n_questions=len(question_results),
        metrics=aggregate([q.metrics for q in question_results]),
        by_category={
            cat: aggregate([q.metrics for q in question_results if q.category == cat])
            for cat in sorted({q.category for q in question_results})
        },
        questions=question_results,
        environment=_environment(),
    )

    frozen = dataset.status == "frozen"
    out_dir = results_dir if frozen else results_dir / "draft"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result.run_id}.json"
    path.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if frozen:
        append_registry(results_dir.parent / "registry.csv", result, path)
    else:
        logger.warning("Dataset is a draft: result written to %s and NOT registered", path)
    return result, path


# --- registry and comparison ----------------------------------------------------------------


def _chunking_label(config: ExperimentConfig) -> str:
    c = config.chunking
    label = f"{c.strategy}:{c.max_chars}/{c.overlap_chars}"
    return label if config.embedding_text == "raw" else f"{label}+{config.embedding_text}"


def headline_k(ks: list[int]) -> int:
    return 5 if 5 in ks else max(ks)


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def append_registry(registry: Path, result: ExperimentResult, result_file: Path) -> None:
    k = headline_k(result.config.ks)
    row = {
        "run_id": result.run_id,
        "experiment_id": result.experiment_id,
        "date": result.date,
        "dataset_version": result.dataset_version,
        "dataset_sha256": result.dataset_sha256[:12],
        "repo_commit": result.repo_commit[:8],
        "chunking": _chunking_label(result.config),
        "embedding_model": result.config.embedding_model,
        "retrieval": result.config.retrieval.label(),
        "min_overlap_fraction": result.config.min_overlap_fraction,
        "n_questions": result.n_questions,
        "k": k,
        "entity.recall@k": _fmt(result.metrics.get(f"entity.recall@{k}")),
        "entity.precision@k": _fmt(result.metrics.get(f"entity.precision@{k}")),
        "entity.mrr": _fmt(result.metrics.get("entity.mrr")),
        "entity.ndcg@k": _fmt(result.metrics.get(f"entity.ndcg@{k}")),
        "file.recall@k": _fmt(result.metrics.get(f"file.recall@{k}")),
        "latency_p50_ms": result.latency_ms["p50"],
        "result_file": str(result_file),
    }
    registry.parent.mkdir(parents=True, exist_ok=True)
    new_file = not registry.exists()
    with registry.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def render_comparison(results: list[ExperimentResult], k: int) -> str:
    """Markdown tables comparing runs: overall metrics, then entity recall per category."""
    results = sorted(results, key=lambda r: r.date)
    lines = [
        f"| run | chunking | dataset | entity R@{k} | entity P@{k} | entity MRR | entity NDCG@{k} "
        f"| file R@{k} | p50 ms |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        m = r.metrics
        lines.append(
            f"| {r.run_id} | {_chunking_label(r.config).replace(':', ' ')} | {r.dataset_version} "
            f"| {_fmt(m.get(f'entity.recall@{k}'))} | {_fmt(m.get(f'entity.precision@{k}'))} "
            f"| {_fmt(m.get('entity.mrr'))} | {_fmt(m.get(f'entity.ndcg@{k}'))} "
            f"| {_fmt(m.get(f'file.recall@{k}'))} | {r.latency_ms['p50']:.0f} |"
        )
    categories = sorted({cat for r in results for cat in r.by_category})
    lines += [
        "",
        f"Entity recall@{k} by category",
        "",
        "| run | " + " | ".join(categories) + " |",
        "|---|" + "---|" * len(categories),
    ]
    for r in results:
        cells = [_fmt(r.by_category.get(cat, {}).get(f"entity.recall@{k}")) for cat in categories]
        lines.append(f"| {r.run_id} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def load_results(results_dir: Path) -> list[ExperimentResult]:
    return [
        ExperimentResult.model_validate_json(p.read_text(encoding="utf-8"))
        for p in sorted(results_dir.glob("*.json"))
    ]

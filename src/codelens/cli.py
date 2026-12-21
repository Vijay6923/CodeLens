"""Command-line interface: ingest, index, search, ask."""

import argparse
import logging
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from codelens.chunking import Chunker, chunk_files, create_chunker
from codelens.config import Settings, get_settings
from codelens.embeddings import (
    CachedEmbedder,
    EmbeddingCache,
    SentenceTransformerEmbedder,
)
from codelens.evaluation import (
    ExperimentConfig,
    load_dataset,
    load_results,
    render_comparison,
    resolve_dataset,
    run_experiment,
)
from codelens.exceptions import CodeLensError
from codelens.generation import AnswerGenerator, GeminiClient
from codelens.indexing import index_chunks
from codelens.ingestion import (
    FilterConfig,
    RepoInfo,
    SourceFile,
    clone_repository,
    collect_source_files,
    open_local_repository,
)
from codelens.logging_config import configure_logging
from codelens.retrieval import SemanticRetriever
from codelens.vectorstore import QdrantStore, collection_name_for

logger = logging.getLogger(__name__)

STRATEGIES = ("fixed", "file", "ast-function", "ast-class")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="codelens", description="Understand Python codebases.")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_source_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "source", help="GitHub URL (https://github.com/<owner>/<repo>) or local path"
        )
        p.add_argument(
            "--include",
            action="append",
            default=[],
            metavar="DIR",
            help="Only use this repo-relative directory (repeatable). Default: whole repository.",
        )
        p.add_argument("--refresh", action="store_true", help="Re-clone even if already present.")

    ingest = sub.add_parser("ingest", help="Fetch a repository and report files and chunks.")
    add_source_args(ingest)

    index = sub.add_parser("index", help="Fetch, chunk, embed and store a repository.")
    add_source_args(index)
    index.add_argument("--strategy", choices=STRATEGIES, default="fixed")

    search = sub.add_parser("search", help="Semantic search over an indexed repository.")
    search.add_argument("query")
    search.add_argument("--repo", required=True, help="Indexed repo name, e.g. fastapi/fastapi")
    search.add_argument("--strategy", choices=STRATEGIES, default="fixed")
    search.add_argument("-k", "--top-k", type=int, default=5)
    search.add_argument("--file", dest="file_path", help="Only search this repo-relative file.")

    ask = sub.add_parser(
        "ask", help="Answer a question about an indexed repository (calls Gemini)."
    )
    ask.add_argument("question")
    ask.add_argument("--repo", required=True, help="Indexed repo name, e.g. fastapi/fastapi")
    ask.add_argument("--strategy", choices=STRATEGIES, default="fixed")
    ask.add_argument("-k", "--top-k", type=int, help="Chunks to retrieve (default from settings).")

    ev = sub.add_parser("eval", help="Evaluation: validate the dataset, run experiments, compare.")
    ev_sub = ev.add_subparsers(dest="eval_command", required=True)
    validate = ev_sub.add_parser("validate", help="Check the dataset against the repository.")
    validate.add_argument("--dataset", default="datasets/evaluation/questions.json")
    validate.add_argument("--show-entities", action="store_true")
    run = ev_sub.add_parser("run", help="Run one experiment from a config file.")
    run.add_argument("config", help="e.g. experiments/configs/E0.json")
    compare = ev_sub.add_parser("compare", help="Markdown comparison of recorded runs.")
    compare.add_argument("--k", type=int, default=5)
    compare.add_argument("--dir", default="experiments/results")
    return parser


def _load(args: argparse.Namespace, settings: Settings) -> tuple[RepoInfo, list[SourceFile]]:
    if args.source.startswith(("http://", "https://")):
        repo = clone_repository(args.source, settings.repos_dir, refresh=args.refresh)
    else:
        repo = open_local_repository(args.source)
    files = collect_source_files(
        repo.root,
        FilterConfig(
            include_paths=tuple(args.include),
            max_file_bytes=settings.max_file_bytes,
            max_total_bytes=settings.max_total_bytes,
            max_files=settings.max_files,
        ),
    )
    return repo, files


def _make_chunker(strategy: str, settings: Settings) -> Chunker:
    params = _chunker_params(strategy, settings)
    return create_chunker(strategy, params["max_chars"], params.get("overlap_chars", 0))  # type: ignore[arg-type]


def _chunker_params(strategy: str, settings: Settings) -> dict[str, int]:
    if strategy == "file":
        return {"max_chars": settings.file_chunk_max_chars}
    if strategy.startswith("ast-"):
        return {"max_chars": settings.ast_chunk_max_chars}
    return {
        "max_chars": settings.fixed_chunk_max_chars,
        "overlap_chars": settings.fixed_chunk_overlap_chars,
    }


def _cmd_ingest(args: argparse.Namespace) -> int:
    settings = get_settings()
    repo, files = _load(args, settings)
    print(f"repository : {repo.name}")
    print(f"commit     : {repo.commit or 'n/a'}")
    print(f"files      : {len(files)}")
    print(f"characters : {sum(len(f.content) for f in files):,}")
    for strategy in STRATEGIES:
        chunks = chunk_files(_make_chunker(strategy, settings), files)
        print(f"chunks[{strategy}] : {len(chunks)} (truncated: {sum(c.truncated for c in chunks)})")
    return 0


def _cmd_index(args: argparse.Namespace) -> int:
    settings = get_settings()
    repo, files = _load(args, settings)
    chunks = chunk_files(_make_chunker(args.strategy, settings), files)
    print(f"{repo.name}@{(repo.commit or 'n/a')[:8]}: {len(files)} files -> {len(chunks)} chunks")

    base = SentenceTransformerEmbedder(
        settings.embedding_model,
        batch_size=settings.embedding_batch_size,
        device=settings.embedding_device,
    )
    store = QdrantStore.local(settings.qdrant_path, collection_name_for(repo.name, args.strategy))
    try:
        with EmbeddingCache(settings.embedding_cache_path) as cache:
            embedder = CachedEmbedder(base, cache)
            stats = index_chunks(
                chunks,
                embedder,
                store,
                metadata={
                    "repo": repo.name,
                    "commit": repo.commit,
                    "include_paths": list(args.include),
                    "chunk_strategy": args.strategy,
                    "chunker_params": _chunker_params(args.strategy, settings),
                },
            )
            print(f"embedding cache: {embedder.hits} hits, {embedder.misses} misses")
        print(f"indexed {stats.num_chunks} chunks in {stats.seconds:.1f}s -> {store.collection}")
    finally:
        store.close()
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    settings = get_settings()
    store = QdrantStore.local(settings.qdrant_path, collection_name_for(args.repo, args.strategy))
    try:
        embedder = SentenceTransformerEmbedder(
            settings.embedding_model,
            batch_size=settings.embedding_batch_size,
            device=settings.embedding_device,
        )
        filters = {"file_path": args.file_path} if args.file_path else None
        results = SemanticRetriever(embedder, store).retrieve(args.query, args.top_k, filters)
        for rank, hit in enumerate(results, start=1):
            c = hit.chunk
            first_line = next((ln.strip() for ln in c.text.splitlines() if ln.strip()), "")
            print(f"{rank}. {hit.score:.4f}  {c.file_path}:{c.start_line}-{c.end_line}")
            print(f"     {first_line[:100]}")
    finally:
        store.close()
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    settings = get_settings()
    key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None
    llm = GeminiClient(key, settings.llm_model, temperature=settings.llm_temperature)
    store = QdrantStore.local(settings.qdrant_path, collection_name_for(args.repo, args.strategy))
    try:
        embedder = SentenceTransformerEmbedder(
            settings.embedding_model,
            batch_size=settings.embedding_batch_size,
            device=settings.embedding_device,
        )
        generator = AnswerGenerator(
            SemanticRetriever(embedder, store),
            llm,
            top_k=args.top_k or settings.retrieval_top_k,
            token_budget=settings.context_token_budget,
        )
        result = generator.answer(args.question)
    finally:
        store.close()

    print(result.text)
    print("\n" + "-" * 72)
    print(f"retrieved {len(result.hits)} chunks; sent {len(result.context.snippets)} to the LLM")
    for s in result.context.snippets:
        print(f"  [{s.ref}] {s.location}  (score {s.score:.3f})")
    if result.context.duplicates_dropped or result.context.over_budget_dropped:
        print(
            f"  dropped: {result.context.duplicates_dropped} duplicate/contained, "
            f"{result.context.over_budget_dropped} over budget"
        )
    print(
        f"citations: {len(result.citations.valid)} verified against the context, "
        f"{len(result.citations.invalid)} NOT found in the context"
    )
    for citation in result.citations.invalid:
        print(f"  unverified: {citation}")
    if result.llm:
        u = result.llm
        print(
            f"{llm.model}: {u.prompt_tokens} prompt + {u.completion_tokens} output "
            f"+ {u.thinking_tokens} thinking tokens | retrieval {result.retrieval_s:.2f}s, "
            f"LLM {u.latency_s:.1f}s"
        )
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    settings = get_settings()
    if args.eval_command == "compare":
        results = load_results(Path(args.dir))
        print(render_comparison(results, args.k) if results else f"No results in {args.dir}")
        return 0

    if args.eval_command == "run":
        config = ExperimentConfig.model_validate_json(Path(args.config).read_text())
        result, path = run_experiment(config, settings, Path("experiments/results"))
        k = 5 if 5 in config.ks else max(config.ks)
        print(f"{result.run_id}  dataset {result.dataset_version} ({result.dataset_status})")
        print(f"chunks {result.chunk_stats.count}, index {result.index_seconds}s")
        for key in (f"entity.recall@{k}", f"entity.precision@{k}", "entity.mrr",
                    f"entity.ndcg@{k}", f"file.recall@{k}"):  # fmt: skip
            value = result.metrics[key]
            print(f"  {key:<20} {'n/a' if value is None else f'{value:.3f}'}")
        print(f"latency p50 {result.latency_ms['p50']} ms, p95 {result.latency_ms['p95']} ms")
        print(f"written: {path}")
        return 0

    dataset, sha = load_dataset(Path(args.dataset))
    repo = clone_repository(f"https://github.com/{dataset.repo}", settings.repos_dir)
    if repo.commit != dataset.repo_commit:
        print(f"WARNING: checkout is at {repo.commit}, dataset pinned to {dataset.repo_commit}")
    resolved = resolve_dataset(dataset, repo.root)
    print(f"dataset {dataset.dataset_version} ({dataset.status}), sha256 {sha[:12]}")
    print(f"questions: {len(resolved)}")
    print("by category  :", dict(Counter(r.question.category for r in resolved)))
    print("by difficulty:", dict(Counter(r.question.difficulty for r in resolved)))
    print("OK: every expected file and entity exists in the repository")
    if args.show_entities:
        for r in resolved:
            print(f"\n{r.question.id}: {r.question.question}")
            for e in r.entities:
                print(f"    {e.file}:{e.start_line}-{e.end_line}  {e.name} [{e.kind}, {e.role}]")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    configure_logging(get_settings().log_level)
    commands = {
        "ingest": _cmd_ingest,
        "index": _cmd_index,
        "search": _cmd_search,
        "ask": _cmd_ask,
        "eval": _cmd_eval,
    }
    try:
        return commands[args.command](args)
    except CodeLensError as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())

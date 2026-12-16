.PHONY: install test lint format typecheck check ingest-fastapi index-fastapi

install:
	uv sync

test:
	uv run pytest

lint:
	uv run ruff check .

format:
	uv run ruff format .

typecheck:
	uv run mypy

check: lint typecheck test

index-fastapi:
	uv run codelens index https://github.com/fastapi/fastapi --include fastapi --strategy fixed

ingest-fastapi:
	uv run codelens ingest https://github.com/fastapi/fastapi --include fastapi

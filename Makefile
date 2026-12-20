.PHONY: sync sync-cpu lint fmt test check env

# Laptop: CUDA 12.8 wheels. CI: `make sync-cpu`.
sync:
	uv sync --extra dev --extra cu128 --extra eval

sync-cpu:
	uv sync --extra dev --extra cpu

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff format .
	uv run ruff check --fix .

test:
	uv run pytest -q

check: lint test

env:
	uv run python -m cheme_slm.tools.check_env --profile cuda

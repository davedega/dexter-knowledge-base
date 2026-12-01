.PHONY: install test lint run-host

install:
	uv sync --frozen --extra dexter

test:
	uv run --frozen --extra dexter pytest -q

lint:
	uv run --frozen --extra dexter ruff check .
	uv run --frozen --extra dexter ruff format --check .

run-host:
	$(MAKE) -C ../dega-dexter run-knowledge

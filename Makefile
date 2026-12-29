PYTHON ?= python
PYTEST ?= pytest
RUFF ?= ruff
MYPY ?= mypy

.PHONY: help test examples lint format format-check typecheck check-quality check-package check-demo-prices clean

help:
	@echo "agent-trading development targets:"
	@echo "  make test          Run the offline unit & property test suite"
	@echo "  make examples      Run all deterministic offline demos in examples/"
	@echo "  make lint          Run ruff lint checks across rivus/, rivus_sdk/, examples/, tests/, scripts/"
	@echo "  make format        Format examples/, tests/, scoreboard/, and scripts/ with ruff"
	@echo "  make format-check  Check formatting across rivus/, rivus_sdk/, examples/, tests/, scripts/"
	@echo "  make typecheck     Run mypy across rivus/ and rivus_sdk/"
	@echo "  make check-quality Run standalone AST, Markdown, Mermaid, plugin, and skill checks"
	@echo "  make check-package Build sdist/wheel into a temp dir and run twine check --strict"
	@echo "  make check-demo-prices  Compare the prices shipped for rivus-judge demo with Binance.US (network)"
	@echo "  make clean         Remove local build and cache artifacts"

test:
	$(PYTEST)

examples:
	$(PYTHON) examples/01_causal_decision_replay.py
	$(PYTHON) examples/02_formula_engine_parity.py
	$(PYTHON) examples/03_strategy_and_book_plugin.py
	$(PYTHON) examples/04_research_loop.py

lint:
	$(RUFF) check rivus rivus_sdk examples tests scoreboard scripts

format:
	$(RUFF) format examples tests scoreboard scripts

format-check:
	$(RUFF) format --check --line-length 100 rivus rivus_sdk examples tests scoreboard scripts

typecheck:
	$(MYPY) rivus rivus_sdk scoreboard

check-quality:
	$(PYTHON) scripts/check_repo_quality.py

check-package:
	tmpdir=$$(mktemp -d) && trap 'rm -rf "$$tmpdir"' EXIT && $(PYTHON) -m build --outdir "$$tmpdir" && $(PYTHON) -m twine check --strict "$$tmpdir"/*

check-demo-prices:
	$(PYTHON) scripts/check_demo_prices.py

clean:
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache .hypothesis

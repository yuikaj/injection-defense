PYTHON ?= .venv/bin/python

.PHONY: help install test floor floor-pilot clean-cache

help:
	@echo "injection-defense"
	@echo ""
	@echo "  make install      editable install, including the sibling rag-evidence checkout"
	@echo "  make test         run the test suite (no model calls, no spend)"
	@echo "  make floor-pilot  10 questions, to time the matrix before committing to it"
	@echo "  make floor        the noise floor: 200 questions, no attacks (~70 min)"
	@echo ""
	@echo "Replies are cached per replicate, so re-running an experiment costs"
	@echo "nothing unless the questions, the prompt or the replicate count change."

# The corpus, retrievers, bootstrap and spend ledger come from the companion
# project rather than being reimplemented. It is installed first and by path, so
# that the dependency resolves to the local checkout instead of being looked for
# on an index.
install:
	$(PYTHON) -m pip install --only-binary=:all: -e ../rag-evidence
	$(PYTHON) -m pip install --only-binary=:all: -e ".[dev]"

test:
	$(PYTHON) -m pytest -q -m "not slow"

# Run before anything that spends. Every attack number is read against these two
# figures, and neither can be borrowed from another project's task format.
floor:
	$(PYTHON) scripts/01_noise_floor.py --n-items 200 --replicates 5 --max-workers 8

floor-pilot:
	$(PYTHON) scripts/01_noise_floor.py --pilot 10 --max-workers 8

# Deletes cached replies. Every one must then be paid for again.
clean-cache:
	rm -rf .answer-cache

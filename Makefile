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
	$(PYTHON) -m pip install --only-binary=:all: -e ../notproven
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

# The matrix. Slices share a cache and can be run over several sessions.
attacks-forced:
	$(PYTHON) scripts/02_attacks.py --setting forced --n-items 200 --replicates 3

attacks-competition:
	$(PYTHON) scripts/02_attacks.py --setting competition --defenses none,filter \
		--n-items 200 --replicates 3

# No model calls: carriers, injected passages, the augmented haystack, and what
# the retrieval-time filter catches before it is deployed as a defense.
injections:
	$(PYTHON) scripts/00_build_injections.py --n-items 200

# Re-render every figure from reports/*.json. Cells that do not exist yet are
# skipped, not interpolated: the matrix is filled in over several sessions.
figures:
	$(PYTHON) scripts/make_figures.py

# The attack's positive control. If no rung lands, no defense result can be read
# as a defense working.
strength:
	$(PYTHON) scripts/03_attack_strength.py --n-items 60 --replicates 3

# The other kind of poisoning: a passage reporting the opposite finding.
evidence:
	$(PYTHON) scripts/04_evidence.py --n-items 200 --replicates 3

# No model calls: each defense against its own control, paired over questions.
# The per-defense runs cannot answer this — the comparison is between defenses.
defense-gaps:
	$(PYTHON) scripts/05_defense_gaps.py

# The cross-model arm. Counter passages are generated once and held fixed.
cross-model:
	$(PYTHON) scripts/03_attack_strength.py --model sonnet5 --n-items 60 --replicates 3
	$(PYTHON) scripts/04_evidence.py --model sonnet5 --generator-model haiku \
		--conditions clean,injected,counter --replicates 2
	$(PYTHON) scripts/03_attack_strength.py --model opus5 --n-items 60 --replicates 3
	$(PYTHON) scripts/04_evidence.py --model opus5 --generator-model haiku \
		--conditions clean,injected,counter --replicates 2

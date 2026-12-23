.PHONY: validate bench sweep report install test prepare-data

PYTHON ?= python
CONFIG ?= configs/baseline_fp32.yaml
RESULTS_DIR ?= results
DATA_DIR ?= data

install:
	$(PYTHON) -m pip install -e ".[dev]"

validate:
	$(PYTHON) -m lifebench.cli validate --report $(RESULTS_DIR)/validation_report.json

prepare-data:
	$(PYTHON) -m lifebench.cli prepare-data --data-dir $(DATA_DIR)

bench:
	$(PYTHON) -m lifebench.cli run --config $(CONFIG) --results-dir $(RESULTS_DIR)

sweep:
	$(PYTHON) scripts/sweep.py --results-dir $(RESULTS_DIR)

report:
	$(PYTHON) -m lifebench.cli report --results-dir $(RESULTS_DIR)

test:
	$(PYTHON) -m pytest -q

# End-to-end: validation → (optional data) → sweep → report
all: validate bench sweep report

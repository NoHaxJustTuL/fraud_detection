# fraudrt: the reproducible pipeline. `make help` lists the targets; `make all` runs everything after `make env`.
#
# Written for GNU Make 3.81 (the macOS default) and later. Targets run one at a time, in the order given.
# Every command runs the code of THIS tree: PYTHONPATH points at $(CURDIR)/src and the CLI is invoked as
# `$(PYTHON) -m fraudrt.cli`, so a copied tree (`make clean-check`) never uses the editable install of the
# original checkout. FRAUDRT_ROOT pins the project root (configs/, data/, models/, reports/, var/) to this tree.

SHELL := /bin/bash
.DEFAULT_GOAL := help
.NOTPARALLEL:

ENV_NAME ?= fraud
KERNEL_DISPLAY_NAME ?= Python (fraud)
LOCK_FILE ?= conda-osx-arm64.lock

# ---------------------------------------------------------------------------------------------- python
# PYTHON defaults to the `fraud` env's interpreter: the active env if it is `fraud`, else <conda root>/envs/fraud,
# else `conda run -n fraud python`. Override with `make <target> PYTHON=/path/to/python`.
CONDA_ROOTS := $(patsubst %/bin/conda,%,$(CONDA_EXE)) $(_CONDA_ROOT) $(MAMBA_ROOT_PREFIX) \
               $(HOME)/miniforge3 $(HOME)/mambaforge $(HOME)/miniconda3 $(HOME)/anaconda3 \
               /opt/homebrew/Caskroom/miniforge/base /opt/homebrew/Caskroom/mambaforge/base /opt/conda
ifeq ($(CONDA_DEFAULT_ENV),$(ENV_NAME))
  ENV_PYTHON := $(wildcard $(CONDA_PREFIX)/bin/python)
endif
ifeq ($(ENV_PYTHON),)
  ENV_PYTHON := $(firstword $(wildcard $(foreach r,$(CONDA_ROOTS),$(r)/envs/$(ENV_NAME)/bin/python) \
                                       $(HOME)/.conda/envs/$(ENV_NAME)/bin/python))
endif
ifeq ($(ENV_PYTHON),)
  PYTHON ?= conda run --no-capture-output -n $(ENV_NAME) python
else
  PYTHON ?= $(ENV_PYTHON)
endif

# `make env`: mamba if available (faster solves), else conda; the lock file is always written by conda.
CONDA_BIN ?= $(firstword $(shell command -v conda 2>/dev/null) $(CONDA_EXE))
CONDA_SOLVER ?= $(firstword $(shell command -v mamba 2>/dev/null) $(CONDA_BIN))

export PYTHONPATH := $(CURDIR)/src
export FRAUDRT_ROOT := $(CURDIR)
export MPLBACKEND := Agg

FRAUDRT := $(PYTHON) -m fraudrt.cli
PYTEST := $(PYTHON) -m pytest

DATASETS := ulb zenodo_v7
NOTEBOOKS := notebooks/01_data_audit.ipynb \
             notebooks/02_zenodo_modeling.ipynb \
             notebooks/03_ulb_modeling_and_transfer.ipynb \
             notebooks/04_realtime_evaluation.ipynb
NB_TIMEOUT ?= 1800
# Empty = the kernel named in each notebook's metadata ("fraud", registered by `make env`).
NB_KERNEL ?=

# `make serve`
HOST ?= 127.0.0.1
PORT ?= 8000
MODEL ?= zenodo_v7-latest

.PHONY: help python-info env data audit train evaluate transfer ablate record-run report-run serve demo \
        notebooks docs test test-data e2e all clean-check

help:
	@echo "fraudrt make targets (PYTHON=$(PYTHON))"
	@echo
	@echo "  env          create the conda env '$(ENV_NAME)' (environment.yml), pip install -e . --no-deps,"
	@echo "               register the Jupyter kernel '$(KERNEL_DISPLAY_NAME)', refresh $(LOCK_FILE)"
	@echo "  data         fraudrt data download (md5-verified; skips verified files) + prepare + info"
	@echo "  audit        fraudrt audit -> reports/metrics/audit.json, reports/figures/audit_*.png"
	@echo "  train        fraudrt train for $(DATASETS) (repoints models/<ds>-latest)"
	@echo "  evaluate     fraudrt evaluate for $(DATASETS) (scores test once)"
	@echo "  transfer     fraudrt transfer -> reports/metrics/transfer.json"
	@echo "  ablate       fraudrt ablate for $(DATASETS) -> reports/metrics/ablate_<ds>.json"
	@echo "  record-run   record-run (ULB test, max speed, oracle) + report-run --check-offline + --audit-analysis"
	@echo "  report-run   single-request latency vs the logged response_time_ms (reads run_ulb.json)"
	@echo "  notebooks    execute notebooks 01-04 headless, in place"
	@echo "  docs         rewrite the generated results tables in README.md and reports/report_skeleton.md"
	@echo "  test         pytest (no data or network needed)"
	@echo "  test-data    pytest -m data (needs data/processed and trained models)"
	@echo "  e2e          pytest -m e2e (real uvicorn + data)"
	@echo "  serve        fraudrt serve --host $(HOST) --port $(PORT) --model $(MODEL) (Ctrl-C to stop)"
	@echo "  demo         scripted 5-minute demo on a free port with a scratch DB (docs/DEMO.md)"
	@echo "  all          test data audit train evaluate transfer ablate record-run notebooks test-data e2e"
	@echo "  clean-check  copy the non-ignored files to a temp dir, link data/raw, run 'make all' there"
	@echo "  python-info  show the interpreter and the fraudrt code the targets use"

python-info:
	@echo "PYTHON=$(PYTHON)"
	@$(PYTHON) -c "import sys, fraudrt; print(sys.executable); print('fraudrt', fraudrt.__version__, 'from', fraudrt.__file__)"

# ------------------------------------------------------------------------------------------ environment
env:
	@test -n "$(CONDA_SOLVER)" || { echo "error: neither mamba nor conda found on PATH"; exit 1; }
	@if "$(CONDA_SOLVER)" env list | awk '{print $$1}' | grep -qx "$(ENV_NAME)"; then \
	  echo "conda env '$(ENV_NAME)' exists; not recreating it (to start over: $(CONDA_SOLVER) env remove -n $(ENV_NAME))"; \
	else \
	  echo "+ $(CONDA_SOLVER) env create -f environment.yml"; "$(CONDA_SOLVER)" env create -f environment.yml; \
	fi
	"$(CONDA_BIN)" run --no-capture-output -n $(ENV_NAME) python -m pip install -e . --no-deps --no-build-isolation
	"$(CONDA_BIN)" run --no-capture-output -n $(ENV_NAME) python -m ipykernel install --user --name $(ENV_NAME) \
	  --display-name "$(KERNEL_DISPLAY_NAME)"
	"$(CONDA_BIN)" list -n $(ENV_NAME) --explicit --md5 > $(LOCK_FILE).tmp && mv $(LOCK_FILE).tmp $(LOCK_FILE)
	@echo "env ready; $(LOCK_FILE) refreshed ($$(grep -c '^https' $(LOCK_FILE)) packages)"

# ----------------------------------------------------------------------------------------------- data
data:
	$(FRAUDRT) data download
	$(FRAUDRT) data prepare
	$(FRAUDRT) data info

audit:
	$(FRAUDRT) audit

# ------------------------------------------------------------------------------------------- modeling
train:
	@for ds in $(DATASETS); do echo "+ fraudrt train --dataset $$ds"; $(FRAUDRT) train --dataset $$ds || exit 1; done

evaluate:
	@for ds in $(DATASETS); do echo "+ fraudrt evaluate --dataset $$ds"; $(FRAUDRT) evaluate --dataset $$ds || exit 1; done

transfer:
	$(FRAUDRT) transfer

ablate:
	@for ds in $(DATASETS); do echo "+ fraudrt ablate --dataset $$ds"; $(FRAUDRT) ablate --dataset $$ds || exit 1; done

# -------------------------------------------------------------------------------------------- realtime
# record-run writes reports/metrics/run_ulb.json + var/run_ulb.sqlite; report-run --check-offline recomputes every
# logged row offline (max |diff| must be 0); --audit-analysis writes reports/metrics/audit_sampling.json.
record-run:
	$(FRAUDRT) record-run --dataset ulb --split test --speed max --oracle
	$(FRAUDRT) report-run --check-offline
	$(FRAUDRT) report-run --audit-analysis

report-run:
	$(FRAUDRT) report-run

serve:
	$(FRAUDRT) serve --host $(HOST) --port $(PORT) --model $(MODEL)

demo:
	PYTHON="$(PYTHON)" bash scripts/demo.sh

# ------------------------------------------------------------------------------------------ notebooks
# Run after audit, evaluate, transfer, ablate and record-run: the notebooks read reports/metrics/*.json.
notebooks:
	@for nb in $(NOTEBOOKS); do \
	  echo "+ jupyter nbconvert --execute --inplace $$nb"; \
	  $(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace \
	    --ExecutePreprocessor.timeout=$(NB_TIMEOUT) $(if $(NB_KERNEL),--ExecutePreprocessor.kernel_name=$(NB_KERNEL)) \
	    "$$nb" || exit 1; \
	done

# Results tables in README.md / reports/report_skeleton.md, regenerated from reports/metrics/*.json.
docs:
	$(PYTHON) scripts/results_tables.py --write README.md --write reports/report_skeleton.md

# ---------------------------------------------------------------------------------------------- tests
test:
	$(PYTEST)

test-data:
	$(PYTEST) -m data

e2e:
	$(PYTEST) -m e2e

# --------------------------------------------------------------------------------------------- pipeline
# Dependency order: data -> audit -> train -> evaluate -> transfer, ablate (frozen artifacts) -> record-run ->
# notebooks (read the metrics) -> data and e2e tests (read data/processed and models/*-latest).
all: test data audit train evaluate transfer ablate record-run notebooks test-data e2e
	@echo "make all: done"

# Never touches this tree: copies the non-ignored files to a temp dir and runs `make all` there.
clean-check:
	PYTHON="$(PYTHON)" MAKE="$(MAKE)" bash scripts/clean_check.sh

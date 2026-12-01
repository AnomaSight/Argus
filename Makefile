# Uses .venv/bin/python if a local venv exists, otherwise python3 (e.g. on Colab).
# Override with: make install PYTHON=/path/to/python
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
ARGUS := $(PYTHON) -m argus.cli

# Steps run for every dataset in DATASET and every category its config lists, unless
# CATEGORY= names one (e.g. make report DATASET=mvtec_ad CATEGORY=hazelnut).
DATASET ?= mvtec_ad isp_ad
CATEGORY ?=
EXP ?= configs/experiments/memory_sweep.yaml
# The study's banks were all built with greedy on the CPU, and the greedy device changes the
# coreset. Features and scoring use the config's device (auto: CUDA, then MPS, then CPU).
GREEDY_DEVICE ?= cpu

# Shell snippets: directories as the argus CLI resolves them ($ARGUS_*_DIR, else the repo's),
# and a dataset's categories from configs/datasets/<dataset>.yaml.
ART = "$$($(PYTHON) -c 'from argus.utils import config; print(config.artifacts_dir())')"
DATA = "$$($(PYTHON) -c 'from argus.utils import config; print(config.data_dir())')"
CATS = $${CATEGORY:-$$($(PYTHON) -m argus.data.verify --list-categories --dataset $$ds)}
CAT_FLAG = $(if $(CATEGORY),--category $(CATEGORY))
export CATEGORY

STEPS_CORE = splits check-splits features banks scores checks tables review baseline aso-early-stop
STEPS_ALL = $(STEPS_CORE) stress spatial-lift

.PHONY: help venv install test lint format api web demo data-isp data-mvtec data-check splits \
	check-splits features banks scores run checks report tables review baseline aso-early-stop \
	stress spatial-lift figures compare reproduce reproduce-core reproduce-hazelnut

help:
	@echo "Setup"
	@echo "  make venv                 create .venv (local laptops)"
	@echo "  make install              pip install -e '.[api,dev,figures]'"
	@echo "  make test / lint / format pytest / ruff check / ruff format"
	@echo "  make api / web            backend on :8000 / frontend dev server on :5173"
	@echo "  make demo                 both at once, then open http://localhost:5173"
	@echo "Data (manual: MVTec AD needs its licence accepted)"
	@echo "  make data-isp             download ISP-AD (Zenodo, ~426 MB) into data/"
	@echo "  make data-mvtec ARCHIVE=PATH  extract MVTec AD from the downloaded archive"
	@echo "  make data-check           both datasets present and verified, else say what to run"
	@echo "Steps (DATASET='mvtec_ad isp_ad' by default; CATEGORY= for one category)"
	@echo "  make splits / check-splits  write / validate the C1 split manifests"
	@echo "  make features             fill the feature cache (argus run --stages features)"
	@echo "  make banks                the four memory banks, greedy on GREEDY_DEVICE=cpu"
	@echo "  make scores               score every run (argus run --stages scores)"
	@echo "  make run                  features, banks, scores (EXP= for another experiment)"
	@echo "  make checks               check-scores, check-nesting, run-summary, near-duplicates"
	@echo "  make report               argus report per category (all targets, pixel metrics)"
	@echo "  make tables               report, then sweep-summary and deng-report"
	@echo "  make review               review-zone per category, then review-study"
	@echo "  make baseline             A2.7 full-training-set check and baseline-report (MVTec AD)"
	@echo "  make aso-early-stop       A4.3 side study (scripts/aso_early_stop.py)"
	@echo "  make stress               stress-run and stress-report (MVTec AD; hours, ~9.6 GB)"
	@echo "  make spatial-lift         P4.5 paired-minus-crossed heatmap test"
	@echo "  make figures              every write-up figure into docs/figures/"
	@echo "  make compare              regenerated hazelnut tables against docs/results.md"
	@echo "Chains (the data must be in place)"
	@echo "  make reproduce-hazelnut   MVTec AD hazelnut only, then compare (~6 min on a Mac)"
	@echo "  make reproduce-core       every table except stress and spatial lift"
	@echo "  make reproduce            everything"

venv:
	python3 -m venv .venv
	.venv/bin/python -m pip install --upgrade pip

install:
	$(PYTHON) -m pip install -e '.[api,dev,figures]'

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format:
	$(PYTHON) -m ruff check --select I --fix .
	$(PYTHON) -m ruff format .

api:
	$(PYTHON) -m uvicorn app.main:app --app-dir backend --reload --port 8000

# The presentation demo: the API and the web app together. Ctrl-C stops both.
demo:
	@$(MAKE) --no-print-directory -j2 api web

web:
	cd frontend && $(if $(wildcard frontend/node_modules),,npm install && )npm run dev

# --- Data -----------------------------------------------------------------------------------

data-isp:
	PYTHON=$(PYTHON) bash scripts/download_isp_ad.sh

# ARCHIVE: path(s) or URL of mvtec_anomaly_detection.tar.xz or per-category archives.
data-mvtec:
	@if [ -z "$(ARCHIVE)" ]; then \
		echo "usage: make data-mvtec ARCHIVE=~/Downloads/mvtec_anomaly_detection.tar.xz"; \
		echo "       (get it from https://www.mvtec.com/company/research/datasets/mvtec-ad)"; \
		exit 2; \
	fi
	PYTHON=$(PYTHON) bash scripts/download_mvtec_ad.sh $(ARCHIVE)

data-check:
	@for ds in $(DATASET); do \
		$(PYTHON) -m argus.data.verify --dataset $$ds --quiet $(if $(CATEGORY),--category $(CATEGORY)) || { \
			echo "$$ds is missing or incomplete under $(DATA). Get the data first:"; \
			echo "  make data-isp"; \
			echo "  make data-mvtec ARCHIVE=~/Downloads/mvtec_anomaly_detection.tar.xz"; \
			echo "  (MVTec AD: download the archive from"; \
			echo "   https://www.mvtec.com/company/research/datasets/mvtec-ad after accepting its licence)"; \
			exit 1; }; \
	done

# --- The study's steps, in order --------------------------------------------------------------

splits:
	@for ds in $(DATASET); do $(ARGUS) splits --dataset $$ds $(CAT_FLAG) || exit 1; done

check-splits:
	@for ds in $(DATASET); do $(ARGUS) splits --dataset $$ds $(CAT_FLAG) --check || exit 1; done

features:
	@for ds in $(DATASET); do $(ARGUS) run $(EXP) --dataset $$ds $(CAT_FLAG) --stages features || exit 1; done

banks:
	@for ds in $(DATASET); do $(ARGUS) run $(EXP) --dataset $$ds $(CAT_FLAG) --stages banks --device $(GREEDY_DEVICE) || exit 1; done

scores:
	@for ds in $(DATASET); do $(ARGUS) run $(EXP) --dataset $$ds $(CAT_FLAG) --stages scores || exit 1; done

# Three steps, so greedy runs on GREEDY_DEVICE while features and scoring use the config's.
run:
	@for t in features banks scores; do $(MAKE) --no-print-directory $$t || exit 1; done

checks:
	@for ds in $(DATASET); do \
		$(ARGUS) check-scores $(ART)/scores/$$ds/$${CATEGORY:-*}/*/seed* || exit 1; \
		$(ARGUS) check-nesting --dataset $$ds $(CAT_FLAG) --out $(ART)/checks/a33_nesting_$$ds.md || exit 1; \
		$(ARGUS) run-summary --dataset $$ds $(CAT_FLAG) || exit 1; \
		if [ $$ds = isp_ad ]; then $(PYTHON) scripts/check_near_duplicates.py --dataset isp_ad || exit 1; fi; \
	done

report:
	@for ds in $(DATASET); do for c in $(CATS); do \
		$(ARGUS) report --dataset $$ds --category $$c --data-dir $(DATA) || exit 1; \
	done; done

tables: report
	@for ds in $(DATASET); do \
		$(ARGUS) sweep-summary --dataset $$ds || exit 1; \
		if [ $$ds = isp_ad ]; then $(ARGUS) deng-report --dataset isp_ad || exit 1; fi; \
	done

review:
	@for ds in $(DATASET); do \
		for c in $(CATS); do $(ARGUS) review-zone --dataset $$ds --category $$c || exit 1; done; \
		$(ARGUS) review-study --dataset $$ds || exit 1; \
	done

# A2.7, kept apart from the study (rule 6): every train image as support, on the CPU, as in #103.
# Its banks (3.6 GB) can be deleted afterwards; a re-run rebuilds them in about 7 minutes.
baseline:
	@ds=mvtec_ad; cats="$(CATS)"; \
	$(ARGUS) run configs/experiments/baseline.yaml --dataset mvtec_ad --category $$cats --seeds 20260801 --device cpu && \
	$(ARGUS) run configs/experiments/baseline.yaml --dataset mvtec_ad --category $$cats --seeds 20260802 20260803 --settings m10 --device cpu && \
	$(ARGUS) baseline-report --dataset mvtec_ad --category $$cats

# Not idempotent: it re-times greedy live on the CPU and rewrites the curves tables, so a
# dataset whose tables exist is skipped unless FORCE=1.
aso-early-stop:
	@for ds in $(DATASET); do \
		if [ -f $(ART)/results/aso_early_stop/$${ds}_curves.csv ] && [ -z "$(FORCE)" ]; then \
			echo "aso-early-stop $$ds: tables exist, skipped (FORCE=1 re-runs it and re-times the live greedy check)"; \
		else $(PYTHON) scripts/aso_early_stop.py --dataset $$ds || exit 1; fi; \
	done

# MVTec AD only (P3.4, P4.1). Hours, and about 9.6 GB under artifacts/scores_stress/.
stress:
	@ds=mvtec_ad; $(ARGUS) stress-run --dataset mvtec_ad $(CAT_FLAG) && \
	for c in $(CATS); do $(ARGUS) stress-report --dataset mvtec_ad --category $$c || exit 1; done

spatial-lift:
	@for ds in $(DATASET); do for c in $(CATS); do \
		$(ARGUS) spatial-lift --dataset $$ds --category $$c --data-dir $(DATA) || exit 1; \
	done; done

# Every write-up figure from artifacts/results/ into docs/figures/ (P4.2).
figures:
	$(PYTHON) scripts/make_figures.py

# The regenerated hazelnut tables against the ones pasted in docs/results.md (P3.1).
compare:
	@status=0; for t in 0.1:10 0.05:5; do \
		$(PYTHON) scripts/compare_tables.py $(ART)/results/mvtec_ad/hazelnut/memory_sweep_alpha$${t%%:*}.md docs/results.md \
			--after "MVTec AD: memory size against" --ref-heading "hazelnut, target $${t##*:}%" || status=1; \
	done; exit $$status

# --- Chains ---------------------------------------------------------------------------------

reproduce-hazelnut:
	@for t in data-check splits features banks scores report compare; do \
		$(MAKE) --no-print-directory $$t DATASET=mvtec_ad CATEGORY=hazelnut || exit 1; done

reproduce-core: data-check
	@for t in $(STEPS_CORE) figures; do $(MAKE) --no-print-directory $$t || exit 1; done

reproduce: data-check
	@for t in $(STEPS_ALL) figures; do $(MAKE) --no-print-directory $$t || exit 1; done

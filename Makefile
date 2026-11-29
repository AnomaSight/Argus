# Uses .venv/bin/python if a local venv exists, otherwise python3 (e.g. on Colab).
# Override with: make install PYTHON=/path/to/python
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: help venv install test lint format figures api web data-isp data-mvtec splits check-splits features banks run

help:
	@echo "make venv     create .venv (local laptops)"
	@echo "make install  pip install -e '.[api,dev,figures]'"
	@echo "make test     run pytest"
	@echo "make lint     ruff check"
	@echo "make format   ruff format + import sort"
	@echo "make figures  every write-up figure into docs/figures/"
	@echo "make api      backend on :8000 with reload"
	@echo "make web      frontend dev server on :5173"
	@echo "make data-isp                 download ISP-AD (unsupervised split, ~426 MB) into data/"
	@echo "make data-mvtec ARCHIVE=PATH  extract MVTec AD from the downloaded archive(s) or URL"
	@echo "make splits                   write the C1 split manifests (artifacts/splits/)"
	@echo "make check-splits             validate the existing split manifests"
	@echo "make features                 fill the per-image feature cache for both datasets"
	@echo "make banks                    build the four memory banks for every category and seed"
	@echo "make run EXP=... DATASET=...  features -> banks -> scores (CATEGORY=, SEEDS= optional)"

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

# Every write-up figure from artifacts/results/ into docs/figures/ (P4.2).
figures:
	$(PYTHON) scripts/make_figures.py

api:
	$(PYTHON) -m uvicorn app.main:app --app-dir backend --reload --port 8000

web:
	cd frontend && $(if $(wildcard frontend/node_modules),,npm install && )npm run dev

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

# Same as `argus splits ...`; run through $(PYTHON) so it works without activating .venv.
splits:
	$(PYTHON) -m argus.cli splits --dataset mvtec_ad && $(PYTHON) -m argus.cli splits --dataset isp_ad

check-splits:
	$(PYTHON) -m argus.cli splits --dataset mvtec_ad --check && $(PYTHON) -m argus.cli splits --dataset isp_ad --check

features:
	$(PYTHON) -m argus.cli features --dataset mvtec_ad && $(PYTHON) -m argus.cli features --dataset isp_ad

banks:
	$(PYTHON) -m argus.cli banks --dataset mvtec_ad && $(PYTHON) -m argus.cli banks --dataset isp_ad

EXP ?= configs/experiments/memory_sweep.yaml
run:
	@test -n "$(DATASET)" || (echo "usage: make run DATASET=mvtec_ad [EXP=...] [CATEGORY=...] [SEEDS=...]" && exit 2)
	$(PYTHON) -m argus.cli run $(EXP) --dataset $(DATASET) $(if $(CATEGORY),--category $(CATEGORY)) $(if $(SEEDS),--seeds $(SEEDS))

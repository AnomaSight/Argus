# Argus

Argus asks whether shrinking PatchCore's memory bank (100%, 10%, 1% and ASO's automatic size) changes the false-positive rate and recall at a cut-off calibrated on held-out good images, on MVTec AD and the factory dataset ISP-AD. It adds a human review band around the cut-off and stress tests under image drift.

- The report: [`docs/report/README.md`](docs/report/README.md)
- Every table: [`docs/results.md`](docs/results.md)
- The rules, fixed before the results: [`docs/experiment_protocol.md`](docs/experiment_protocol.md)

This README goes from an empty machine to every table and figure.

## Requirements

- Python ≥ 3.10, `make`, and free disk: about 3 GB for the quick check (`reproduce-hazelnut`: 2.1 GB of artifacts plus the data), 26 GB for every table except the stress tests, and 35–40 GB for everything. The 5.26 GB MVTec AD archive comes on top.
- About 1¼ hours for every table except stress on an Apple Silicon Mac (the sum of the measured step times below), and a few hours more for stress.
- A GPU is optional. Features and scoring use CUDA or Apple's MPS when present and the CPU otherwise. The memory banks are always built on the CPU (see "Seeds and determinism").

## Setup

**Laptop:**

```bash
git clone https://github.com/AnomaSight/Argus.git && cd Argus
make venv       # creates .venv
make install    # pip install -e '.[api,dev,figures]'
make test
```

Paths default to `data/` and `artifacts/` in the repo. To put them elsewhere, set `ARGUS_DATA_DIR`, `ARGUS_ARTIFACTS_DIR` and `ARGUS_FEATURES_DIR` in the environment (`.env.example` lists them).

**Colab** (T4 GPU runtime): open `notebooks/colab_setup.ipynb` and run it. It mounts Drive, clones the repo, runs `make install`, puts the data on Colab's local disk (MVTec AD from `MyDrive/argus/uploads/argus_mvtec_ad.tar`, ISP-AD from Zenodo, then cached on Drive) and checks the split manifests. Its section 7 runs `make reproduce-hazelnut`.

On Colab, keep the artifacts and the feature cache on the **local disk**, not on Drive. Everything needs about 35–40 GB, and Drive's free 15 GB does not hold it:

```python
import os
os.environ["ARGUS_ARTIFACTS_DIR"] = "/content/argus_artifacts"
os.environ["ARGUS_FEATURES_DIR"] = "/content/argus_artifacts/features"
```

Colab's preinstalled CUDA torch is kept (only lower bounds are pinned).

## Get the data

The data is a manual step, because MVTec AD's licence has to be accepted by hand.

```bash
make data-isp                                                        # ISP-AD from Zenodo
make data-mvtec ARCHIVE=~/Downloads/mvtec_anomaly_detection.tar.xz   # MVTec AD, after downloading
make data-check                                                      # both present and verified
```

- **ISP-AD:** Zenodo record 14911043, version 1.0, CC BY-NC-SA 4.0. `make data-isp` downloads `unsupervised.zip` (406 MB), checks its MD5, extracts it and verifies the counts: 5 min 34 s, 403 MB.
- **MVTec AD:** download `mvtec_anomaly_detection.tar.xz` (5.26 GB) from [mvtec.com](https://www.mvtec.com/company/research/datasets/mvtec-ad) after accepting its licence (CC BY-NC-SA 4.0). `make data-mvtec` extracts hazelnut and screw and checks their counts: about 36 s, 778 MB.

Every `make reproduce*` target runs `make data-check` first and stops, naming the two commands above, if a dataset is missing or incomplete.

## Reproduce

```bash
make reproduce-hazelnut   # the quick check: MVTec AD hazelnut only, then make compare (~6 min, 2.1 GB)
make reproduce-core       # every table except stress and spatial lift (~1¼ hours)
make reproduce            # everything (a few hours more)
```

Each step is also its own target and can be run alone. A step takes `DATASET=mvtec_ad` or `DATASET=isp_ad` (default both) and `CATEGORY=` for one category. Every step skips work that is already done, so running a chain again costs only the reports: `make reproduce-core` on complete artifacts (without `baseline`) took 293 s on the Mac (`tables` 3.9 min, the run steps 3–4 s each), and every file under `artifacts/results/` came out byte for byte the same. `aso-early-stop` re-times a live greedy run, so it skips a dataset whose tables exist unless `FORCE=1`. `make help` lists the targets, and `make -n reproduce` prints every command without running it.

| Target | What it runs | What it writes | Fills (`docs/results.md`) | Time (Mac) | Disk |
|---|---|---|---|---|---|
| `splits`, `check-splits` | `argus splits`, then `--check` | `artifacts/splits/` (C1 manifests) | protocol, "Split manifests" | seconds | 1 MB |
| `features` | `argus run … --stages features` | the float16 feature cache | — | MVTec AD 52 s, ISP-AD 143 s | 1.6 + 8.9 GB |
| `banks` | `argus run … --stages banks --device cpu` | `artifacts/banks/` (four banks per run) | — | ~24 s per (category, seed); ISP-AD ~85 s | 1.8 + 5.9 GB |
| `scores` | `argus run … --stages scores` | `artifacts/scores/` (C2 run folders) | — | ~66 s per (category, seed); ISP-AD ~195 s for `m100` + ~31 s for the rest | 0.7 + 2.0 GB |
| `checks` | `check-scores`, `check-nesting`, `run-summary`, `check_near_duplicates.py` | `artifacts/checks/` | A3.3 (costs, nesting), A3.4 reading 7 | 17 s | tiny |
| `report` | `argus report` per category (all targets, pixel metrics) | `results/{dataset}/{category}/memory_sweep_*` and the C4 thresholds | P3.1, A3.4 per modality | MVTec AD ~12 s per category; ISP-AD ~53 s per modality | 1 MB |
| `tables` | `report`, then `sweep-summary` and `deng-report` | `results/{dataset}/memory_sweep_{pooled,effects}_*`, `deng_reproduction.*` | A3.2, A3.4 pooled and effects | 3.9 min (with `report`) | tiny |
| `review` | `review-zone` per category, then `review-study` | review bands in each run's `thresholds/`; `results/review_zone/` | A4.2 | 23 s | tiny |
| `baseline` | the A2.7 runs on the full training set, then `baseline-report` | `artifacts/baseline/` | A2.7 (kept apart, rule 6) | ~10 min | 3.7 GB (banks 3.6 GB, deletable) |
| `aso-early-stop` | `scripts/aso_early_stop.py` (skipped if done; `FORCE=1` re-runs) | `results/aso_early_stop/` | A4.3 | 72 s | tiny |
| `stress` | `stress-run`, then `stress-report` per category (MVTec AD) | `artifacts/scores_stress/`, `results/stress/` | P4.1 | a few hours + ~30 min | 9.6 GB |
| `spatial-lift` | `argus spatial-lift` per category | `results/{dataset}/{category}/spatial_lift_*` | P4.5 | minutes | tiny |
| `figures` | `scripts/make_figures.py` | `docs/figures/` | every figure | 4 s | — |

Times were measured on an Apple Silicon Mac (MPS for features and scoring, CPU for greedy), on 2026-12-01 on battery power where the row gives a single number, and otherwise in the study's own runs. A from-scratch `make reproduce-hazelnut` took 325 s in all: features 18.5 s, banks 71 s (about 24 s per seed), scores 198 s (63–69 s per seed), and the report and compare the rest. On Colab, features took about 3.3 min for both datasets on a T4. The peak disk for everything is about 35–40 GB: data 1.6 GB, features 9.7 GB, banks 7.7 GB, scores 2.7 GB, baseline 3.7 GB and stress 9.6 GB.

## Check what you got

```bash
make compare   # the regenerated hazelnut tables against docs/results.md (P3.1)
make checks    # score folders, nesting, run costs, near-duplicates
```

`make compare` runs `scripts/compare_tables.py` on the two hazelnut tables (α = 10% and 5%). For each it prints `identical`, `within tolerance (…)` or `DIFFERENT (…)`. **"The same table" means:**

- **Timing is excluded:** the `ms/image` and `Setup s` columns are measured on your machine and never reproduce.
- **On the same kind of device as the reference** (MPS features, CPU greedy), every other cell is identical. A from-scratch run on the Mac gave `identical` for both tables, and every score file was byte-identical.
- **Across devices** (for example CUDA features on Colab), the features can differ in the last float bits (A1.3 measured about 3e-6 between CUDA and CPU). A cell may then differ only by one image per seed, that is FPR by 1/131 and recall by 1/70 on hazelnut, and image AUROC by at most 0.002. That is `within tolerance`.
- **Anything larger is `DIFFERENT`,** and it is investigated, not accepted.

`compare_tables.py` also compares two per-seed CSVs (`*_seeds.csv`) the same way.

## Where the numbers go

- `docs/results.md` holds every table, pasted verbatim from the files under `artifacts/results/`.
- `docs/report/` holds the report sections (5.1, 5.2). Every number in them is registered in `docs/report/numbers_5.*.csv`, and `python scripts/check_report_numbers.py docs/report/numbers_5.1.csv` checks it against its source file.

## Demo (Docker)

```bash
docker compose up --build   # then open http://localhost:8080
```

Needs only a clone and an `artifacts/` folder holding `banks/`, the clean runs' `scores/**/thresholds/` and `results/` (for example the shared Drive folder); it is mounted read-only. If it lives elsewhere, run with `ARGUS_DEMO_ARTIFACTS=/path/to/artifacts`. A bank is offered only once its run has a threshold for the demo's target (`ARGUS_ALPHA`, default 0.05); `argus report` fits them. `argus review-zone` fits the review band, and the demo then answers `review` (send to a person) for a score inside it (A4.1's `demo_ratio`). The image uses CPU torch; `backend/Dockerfile` says how to build a GPU one.

Images to try: `scripts/demo_images.sh` copies two good parts and one of every defect type per category from the MVTec AD test split into `demo_images/` (kept out of git: MVTec AD is CC BY-NC-SA 4.0). Drag any of them onto the Inspect page.

## Seeds and determinism

- **Seeds:** 20260801, 20260802 and 20260803, Deng's three, on both datasets. Each seed draws its own split.
- **Splits:** `make splits` writes the manifests and `make check-splits` validates them; the notebook also compares each with the SHA-256 recorded in the protocol ("Split manifests"). numpy's `permutation` is not guaranteed across numpy versions, so a different hash means: compare numpy versions first.
- **Greedy on the CPU:** every bank in the study was built with greedy selection on the CPU, and the greedy device changes the coreset, because near-ties resolve differently on another device. So `make banks` passes `--device cpu` (`GREEDY_DEVICE=cpu`) while features and scoring use the fastest device.
- **A float16 feature cache:** each image's features are computed once and stored as float16, so every seed, split and memory setting reads the same features.
- **What reproduces:** on the same kind of device, everything except timing reproduces exactly; across devices, the rule under "Check what you got" applies.
- **Figures** are pixel-identical when regenerated, but their files embed the matplotlib version, so `make figures` with another matplotlib version changes the committed PNG and SVG bytes (and only that).

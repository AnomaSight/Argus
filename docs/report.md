# Argus: report

Sections are split by owner (planning/work_split.md): Arvind writes the method, memory, ISP-AD
and review-zone sections (5.1), Pratyush writes calibration, MVTec AD results, stress tests and
the demo (5.2). Every number comes from `artifacts/results/` (docs/results.md); none is typed by
hand. Sections marked *pending* hold their structure only, until their runs and the A4.1 review
zone rule (#43) are in.

## Calibration: a cut-off with a false-positive promise

**The question.** An anomaly detector gives every image a score. To use it on a production line
it needs a cut-off τ: flag the image as a defect when `score > τ`. AUROC says how well the scores
rank, but not where to put τ, and not how many good parts it will reject. Argus fits τ so that
the share of good parts flagged (the false-positive rate, FPR) is at most a chosen target α, with
a stated confidence, using only images of good parts.

**The rule (contract C4, `src/argus/calibration/tolerance.py`).** Hold out *m* good images that
the memory bank never saw (the `calib` role, C1). Score them, sort the scores, and take the
*k*-th smallest as τ, where *k* is the smallest rank with

  P(Binomial(m, 1 − α) ≤ k − 1) ≥ 1 − δ.

This is Wilks' one-sided distribution-free tolerance limit, the rule Deng et al. use. If new good
images come from the same conditions as the calibration images, then with probability at least
1 − δ the true FPR of `score > τ` is at most α. Nothing is assumed about the score distribution:
the guarantee comes from the ranks alone. δ = 0.05 (95% confidence) everywhere.

**Sample-size planning (`src/argus/calibration/sample_size.py`).** A rank *k* ≤ *m* exists only
when 1 − (1 − α)^m ≥ 1 − δ, so each target needs a minimum number of calibration images:

| Target α | Minimum m | Rank k at m = 100 (MVTec AD) | Rank k at m = 150 (ISP-AD) |
|---|---|---|---|
| 10% | 29 | 96 (confidence 97.6%) | 142 (96.9%) |
| 5% | 59 | 99 (96.3%) | 148 (98.2%) |
| 2% | 149 | not reachable | 150, the largest score (95.2%) |

The study therefore runs 10% and 5% on MVTec AD, whose training sets cannot spare 149 images, and
all three targets on ISP-AD (protocol, "Calibration"). The table also shows the price of the
guarantee: at m = 100 and α = 5%, τ is the second-largest calibration score, so on average the
true FPR lands near 2%, well under the target. The promise is conservative by design, and more
calibration images would buy a τ closer to α.

**How the code keeps the promise honest.**
- τ is fitted on `calib` rows only, one per (dataset, category, setting, seed, target), and saved
  with the run's `config_hash` and the SHA-256 of its scores (C4 threshold file).
- Every evaluation path calls `load_threshold` before it reads an `eval_normal` or `test` row
  (protocol, fair-test rule 2). A missing or stale threshold stops the evaluation, so τ can never
  be fitted after the test scores were seen.
- The decision is strict, `score > τ`, everywhere: metrics, backend, stress tests.
- FPR and recall are reported at that τ with 95% Wilson intervals, so a seed whose measured FPR
  sits above α can be told apart from one that clearly breaks the promise.

## MVTec AD results — *pending*

Built by `argus report --dataset mvtec_ad --category {hazelnut,screw}` (P2.2, #39) from the 24
A3.1 runs: hazelnut and screw × 100% / 10% / 1% / ASO memory × 3 seeds, at α = 10% and 5%.
Per setting: FPR and recall at the calibrated τ (mean, seed min–max, Wilson envelope), image
AUROC, pixel AUROC and PRO, and the costs (bank MB, ms per image). Figure:
`docs/figures/memory_mvtec_ad_{category}_alpha{a}.png` (`make figures`), which puts AUROC next
to FPR and recall so a flat AUROC beside a moving operating point is visible. ASO's chosen sizes
are in `docs/figures/aso_mvtec_ad_{hazelnut,screw}.png`.

Waits for: the A4.1 band rule (#43), then the MVTec AD masks for the pixel metrics.

## Stress tests — *pending*

Question: does a τ calibrated on clean images keep its FPR promise when the imaging conditions
drift? `argus stress-run` (P3.4) perturbs the evaluation images (brightness, contrast, blur,
JPEG; five severities each, `configs/experiments/stress.yaml`) and scores them with each clean
run's own bank; τ is never refitted. `argus stress-report` (P4.1) reports FPR and recall per
severity, the first severity whose mean FPR exceeds α and the first where even the lowest
per-seed Wilson lower bound is above α ("clearly breaks"), and whether smaller banks break
earlier. Figure: `docs/figures/stress_mvtec_ad_{category}_alpha{a}.png`.

Waits for: the MVTec AD images (the stress sweep), then #43.

## The demo

`docker compose up --build` (README, "Demo") serves the system at <http://localhost:8080>; the
frontend calls the backend through `/api` (contract C5).

**Inspect.** Pick a model: dataset, category, memory setting and seed, for example
"MVTec AD · hazelnut · 10% memory · seed 20260801". Only banks with a fitted τ for the demo's
target (`ARGUS_ALPHA`, default 5%) are offered. Drop in an image. An animation shows what the
model does: the image is cropped to the model's 224 × 224 view, cut into patches, each patch is
compared with the memory bank, and the patches come back as a heatmap. The verdict is `good` or
`defect` by the same strict rule as the study.

- **The heatmap** is the model's own patch-distance map (PatchCore: nearest-neighbour distance
  per patch, bilinear upsampling, Gaussian σ = 4), drawn at 3× the model input over the same
  crop of the original image at native resolution, with a fixed colour range per model from its
  calibration scores. A good image therefore looks calm, and defects show as smooth regions, not
  patch blocks. An opacity slider fades it over the image.
- **The threshold slider** moves τ on the page and the verdict follows. The calibrated τ is
  marked, next to the image's own score; the note under the slider says that the FPR promise
  holds only at the calibrated τ. This makes the project's point visible: where τ sits changes
  the answer, and only one position comes with a guarantee.
- The backend loads each bank once, on its first request (about 1.6 s for the first model,
  which also loads the backbone, and under 0.5 s for each one after), and answers later
  requests in 0.1–0.2 s on a laptop.

**Results.** Every table under `artifacts/results/` (memory sweep, stress, spatial lift), sortable,
with seed ranges folded into one cell and FPR cells marked where they exceed the target or
clearly break it.

Screenshots: *pending*, taken on real MVTec AD images once the dataset is on this machine.

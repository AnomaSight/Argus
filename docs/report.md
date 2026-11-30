# Argus: report

Sections are split by owner (planning/work_split.md): Arvind writes the method, memory, ISP-AD
and review-zone sections (5.1), Pratyush writes calibration, MVTec AD results, stress tests and
the demo (5.2). Every number is copied from `artifacts/results/` through docs/results.md and
docs/key_numbers.md, which generate their tables from the result files.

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

## MVTec AD results: memory size at the calibrated operating point

**Setup.** The 24 A3.1 runs: hazelnut and screw × 100% / 10% / 1% / ASO memory × 3 seeds, each
with 100 calibration images, scored at the 10% and 5% targets (`argus report`, P2.2). Evaluation
per seed: hazelnut 131 good and 70 defective images, screw 101 and 119. Full tables:
docs/results.md, "MVTec AD: memory size against the calibrated operating point (P3.1)".

| Object | Memory | Target | Good parts flagged | Defects caught | Image AUROC | Bank | ms / image |
|---|---|---|---|---|---|---|---|
| hazelnut | 100% | 10% | 3.8% | 99.5% | 1.000 | 613 MB | 207 |
| hazelnut | 1% | 10% | 2.8% | 100.0% | 0.999 | 6 MB | 37 |
| hazelnut | 100% | 5% | 0.8% | 97.1% | 1.000 | 613 MB | 207 |
| hazelnut | 1% | 5% | 0.8% | 94.3% | 0.999 | 6 MB | 37 |
| screw | 100% | 10% | 5.0% | 83.8% | 0.967 | 490 MB | 194 |
| screw | 10% | 10% | 4.3% | 74.2% | 0.963 | 49 MB | 51 |
| screw | 1% | 10% | 4.0% | 59.7% | 0.917 | 5 MB | 38 |
| screw | 100% | 5% | 3.0% | 63.9% | 0.967 | 490 MB | 194 |

Mean over 3 seeds; seed ranges, the other settings, pixel AUROC and PRO are in docs/results.md.
Figures: `docs/figures/memory_mvtec_ad_{hazelnut,screw}_alpha{0.1,0.05}.png`.

**Findings.**
1. **The false-positive promise held in all 48 runs** (category × setting × seed × target): no
   seed flagged more good parts than its target, and the measured rate sits about half the
   target or lower, as the conservative rule predicts.
2. **On hazelnut, memory size changes nothing visible**: 1% memory (6 MB) performs like 100%
   (613 MB) and is 5.5× faster.
3. **On screw, AUROC hides what memory costs at the operating point.** From 100% to 10% memory
   image AUROC moves by 0.004, but recall at the 10% target falls by 10 points (83.8% → 74.2%,
   with non-overlapping seed ranges); at 1% memory AUROC falls 0.05 while recall falls 24
   points. A model chosen by AUROC would hide this.
4. **The heatmap points at the defect.** When an image raises an alarm, its hottest spot lies on
   the true defect for 97–100% of hazelnut defects (35% by chance) and 74% of screw defects with
   full memory (4% by chance); permutation p < 0.001 everywhere (spatial lift, P4.5).

**Where it falls short.** Screw recall at the strict 5% target is 63.9% even with full memory,
and varies 45–74% across seeds, because with 100 calibration images τ is the second-largest
calibration score. Thread-side defects are caught in 52% (10% target) and 30% (5% target) of
cases, manipulated fronts in 81% and 50%. Per-type numbers: docs/key_numbers.md.

## Stress tests: does the promise survive drift?

**Setup.** Every evaluation image of every run was perturbed (brightness and contrast ×0.9 to
×0.5, Gaussian blur 0.5–4 px, JPEG quality 90 to 10; five levels each) and scored with the clean
run's bank and τ, never refitted: 480 runs, all passing the C2 checker (`argus stress-run`,
P3.4; `argus stress-report`, P4.1). Full tables: docs/results.md, "Stress tests (P4.1)".
Figures: `docs/figures/stress_mvtec_ad_{hazelnut,screw}_alpha{0.1,0.05}.png`.

**Findings.**
1. **The promise fails as a cliff, not a slope.** JPEG quality 50 keeps FPR at or below 4.6%
   (10% target); quality 30 flags 29–94% of good hazelnuts and 30–44% of good screws; quality 10
   flags every good part. Screw holds at 1 px of blur and breaks at 2 px. The step before each
   break looks healthy, so the measured FPR gives no warning.
2. **Which drift matters depends on the part.** Brightness and contrast down to half never break
   hazelnut and break screw only at the strongest levels; blur breaks screw at 2 px but hazelnut
   only at 4 px.
3. **Smaller banks do not break earlier.** The first-break severity is the same for all memory
   sizes in most cells, and the exceptions go both ways. Memory size costs clean recall, not drift
   robustness.
4. **Rising recall under drift is not good news**: it rises only because everything is flagged.

**Beyond the rig.** The same held-out photos placed on another background (white, wood) are
flagged 100% of the time, as is another object; screw photos mirrored, rotated by 90°, zoomed in
by 25% or given a colour cast are flagged 88–100%. PatchCore learns this rig's images, background
and pose included: it is not a general "is this part broken" model, and a deployment must
recalibrate after any change to the camera, lighting or fixture (`scripts/real_world_check.py`;
docs/key_numbers.md, section 5).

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

**Results.** Every table under `artifacts/results/`, picked by topic (memory sweep, stress tests,
review zone, spatial lift, real-world photos), sortable,
with seed ranges folded into one cell and FPR cells marked where they exceed the target or
clearly break it.

**Screenshots** (real MVTec AD test images, real A3.1 banks):

- `docs/figures/demo_inspect_crack.jpg`: a cracked hazelnut on the 100% bank. Input on the left,
  memory bank in the middle (156,800 stored patches), the particle heatmap on the right: the crack
  lights up, the rest of the nut stays clear.
- `docs/figures/demo_verdict.jpg`: its verdict, Defect, with the score (2.554) against the
  calibrated τ (2.134), the review band, the threshold slider and the heatmap legend.
- `docs/figures/demo_review.jpg`: a screw with a scratched neck after moving τ to 1.635: its score
  (1.643) now falls inside the shifted review band, so the answer is Review, send to a person,
  and the note says the false-positive promise no longer holds away from the calibrated τ.
- `docs/figures/demo_results.jpg`: the Results page, one topic at a time (memory sweep shown),
  each cell the mean over seeds with the seed range and the Wilson interval underneath.

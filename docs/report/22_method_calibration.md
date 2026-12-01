# Calibration: a cut-off with a false-positive promise

**The question.** An anomaly detector gives every image a score. To use it on a production line
it needs a cut-off τ: flag the image as a defect when `score > τ`. AUROC says how well the scores
rank, but not where to put τ, and not how many good parts it will reject. Argus fits τ so that
the share of good parts flagged (the false-positive rate, FPR) is at most a chosen target α, with
a stated confidence, using only images of good parts.

**The rule (contract C4, `src/argus/calibration/tolerance.py`).** Hold out *m* good images that
the memory bank never saw (the `calib` role, C1). Score them, sort the scores, and take the
*k*-th smallest as τ, where *k* is the smallest rank with

  P(Binomial(m, 1 − α) ≤ k − 1) ≥ 1 − δ.

This is Wilks' one-sided distribution-free tolerance limit (Wilks, 1941), the rule Deng (2026, a
preprint) uses. If new good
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

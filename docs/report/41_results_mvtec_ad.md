# MVTec AD results: memory size at the calibrated operating point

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
   seed flagged more good parts than its target, and the measured rate mostly sits well under
   it, as the conservative rule predicts. The closest seeds are on screw: 5.9% at the 10% target,
   and 5 of 101 good screws (4.95%) at the 5% target.
2. **On hazelnut, memory size changes nothing visible**: 1% memory (6 MB) performs like 100%
   (613 MB) and is 5.5× faster.
3. **On screw, AUROC hides what memory costs at the operating point.** From 100% to 10% memory
   image AUROC moves by 0.004, but recall at the 10% target falls by 10 points (83.8% → 74.2%,
   with non-overlapping seed ranges); at 1% memory AUROC falls 0.05 while recall falls 24
   points. A model chosen by AUROC would hide this.
4. **The heatmap points at the defect.** With full memory, 97–100% of hazelnut defects both raise
   an alarm and have their hottest spot on the true defect (35% by chance), and so do 74% of
   screw defects at the 10% target (4% by chance); permutation p < 0.001 everywhere (spatial
   lift, P4.5).

**Where it falls short.** Screw recall at the strict 5% target is 63.9% even with full memory,
and varies 45–74% across seeds, because with 100 calibration images τ is the second-largest
calibration score. With full memory, thread-side defects are caught in 52% (10% target) and 30%
(5% target) of cases, manipulated fronts in 81% and 50%. Per-type numbers: docs/key_numbers.md.

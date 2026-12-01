# Results: a human review band around τ

A single cut-off τ makes a two-way decision: good or defect. Its errors sit close to τ: false alarms are good images that score just above it, and misses are defects that score just below it. This section asks what happens if the images near τ go to a person instead of being decided automatically. How many of the two-way rule's errors does such a **review band** catch, how many images does it send for review, and what error rates remain? Deng (2026) mentions human review but does not study it. The rule and its measures were fixed before any band outcome was computed, and the full tables are in `docs/results.md` (A4.2).

## Why a band

On a real line, a missed defect and a false alarm have different costs, and neither is free. A band lets the line accept clearly good parts and reject clearly bad ones automatically, and spend human attention only where the detector is unsure. The question is whether a band can do that while keeping a guarantee, which only calibration images, all of them good, can give.

## The rule and what it guarantees

For one run, a target α and its cut-off τ (fitted on the calibration scores, `22_method_calibration.md`), a band of width ratio r ≥ 1 has two edges:
- the **lower edge** $\tau_{low}$ is Wilks's threshold at the looser target $r\alpha$, on the same calibration scores and at the same 95% confidence;
- the **upper edge** mirrors it about τ: $\tau_{high} = \tau + (\tau - \tau_{low})$.

An image is `good` if its score is at most $\tau_{low}$, `defect` if it is above $\tau_{high}$, and `review` in between. At r = 1 both edges equal τ, which is the two-way rule.

Under the same assumption as τ itself, that calibration and new good images are independent draws from the same conditions, the band keeps two promises, each with probability at least 95%:
- **G1:** good images sent straight to `defect` are at most α of all good images. The upper edge is at or above τ, so it inherits τ's guarantee.
- **G2:** good images not accepted automatically (sent to `review` or `defect`) are at most $r\alpha$. This bounds the review load that good images create.

There is **no guarantee on defects**, because calibration holds none; how many errors the band catches is what we measure.

**Why the upper edge is mirrored, not ranked.** The lower edge can use Wilks's ranks, because τ sits at rank 96–150 of the calibration scores, so 95–149 scores lie below it. Above τ there are only 0–8 calibration scores. A stricter Wilks target for the upper edge would fall below what 100 or 150 images can support in 6 of the 15 combinations of calibration size, target and r, and at every r for the 2% target; elsewhere it would land within 4 ranks of the largest score. Mirroring keeps a real band above τ, where false alarms sit, without claiming what the data cannot support. Both edges also move with any positive rescaling of the scores, which matters because each memory setting has its own score scale.

The grid is r = 1, 1.5, 2 and 3 at every FPR target. The demo serves r = 2, fixed in advance and not chosen from these results. One combination is degenerate and reported as it is: on ISP-AD at α = 2% and r = 1.5, the lower edge's rank equals τ's (150), so the band is empty.

## How the band is judged

The measures were fixed with the rule (A4.1), and the analysis rules were committed alone before any band outcome on a real evaluation image was computed (commit `73d40a8`, 2026-12-01). By then, FPR and recall at τ were known for every run, so the two-way rule's error counts were known in aggregate; nothing about the band was.
- **Rows:** good images are the FPR images, and defects are the test defects, as in the main results.
- **Misses caught:** the share of the two-way rule's misses that land in the band. **False alarms caught:** the same for false alarms. Each is undefined for a seed with no such error, so it is averaged over the seeds where it is defined.
- **Review load per group:** the share of good images reviewed and the share of defects reviewed. Reported per group, because the evaluation sets are 27–54% defects, far more than a production line, so a pooled share would mislead.
- **What remains:** the remaining FPR (good images above the upper edge, G1's quantity) and the remaining miss rate (defects at or below the lower edge).
- **Pooled rows** add each count over a dataset's categories per seed, as in the ISP-AD results.
- **Memory comparison:** at a fixed r of 1.5 or more, each setting is compared with `m100`, and `aso` with `m1`, by the A3.4 rule: a measure **moves** when the per-seed ranges do not overlap.

## Results

**Both guarantees hold everywhere.** G1 and G2 meet their bound on all 96 MVTec AD rows and all 192 ISP-AD rows (category or pooled, × memory setting × target × r), and neither clearly breaks on any row.

**Misses caught and review load grow together with r.**

| Dataset (pooled, `m100`) | r | Good reviewed | Defects reviewed | Misses caught | False alarms caught | Remaining FPR | Remaining miss rate |
|---|---|---|---|---|---|---|---|
| MVTec AD | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.043 | 0.104 |
| MVTec AD | 1.5 | 0.029 | 0.102 | 0.377 | 0.333 | 0.030 | 0.065 |
| MVTec AD | 2 | 0.078 | 0.182 | 0.640 | 0.417 | 0.026 | 0.035 |
| MVTec AD | 3 | 0.181 | 0.298 | 0.920 | 0.611 | 0.016 | 0.009 |
| ISP-AD | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.059 | 0.343 |
| ISP-AD | 1.5 | 0.072 | 0.197 | 0.308 | 0.463 | 0.032 | 0.240 |
| ISP-AD | 2 | 0.131 | 0.307 | 0.511 | 0.566 | 0.026 | 0.170 |
| ISP-AD | 3 | 0.236 | 0.467 | 0.728 | 0.735 | 0.016 | 0.093 |

α = 10%, full memory, pooled over the categories; mean over 3 seeds. Sources: `artifacts/results/review_zone/{mvtec_ad,isp_ad}/review_zone_alpha0.1.csv`. Seed ranges and Wilson intervals are in the appendix.

Figures: `docs/figures/review_{mvtec_ad,isp_ad}_alpha0.1.png` (and the other targets): misses caught against the share of good images reviewed, for r = 1 → 3, one line per memory setting, per category and pooled. False alarms caught is in the table, not the figure.

- At r = 2 on ISP-AD, the band catches about half of the misses (0.511) while reviewing 0.131 of good images, and the remaining miss rate falls from 0.343 to 0.170.
- On MVTec AD the same band catches more of the misses (0.640 at r = 2) at a lower review load (0.078).
- **Few errors on MVTec AD.** With only 131 or 101 good images per category, some seeds have no error of a kind at τ, so the rate is undefined there. On hazelnut, misses caught is defined on just 1 seed for `m100` and `m10`, on 2 for `aso`, and on none for `m1`, which misses no defect at τ; false alarms caught is defined on 2 seeds for `aso`. On screw every rate is defined on all 3 seeds.

**Smaller banks: on MVTec AD the same band costs more; on ISP-AD it mostly does not.**
- **MVTec AD, pooled, at r = 2:** `m1` and `aso` review more good images than `m100` (by 0.050 and 0.047) and leave more misses (remaining miss rate up by 0.065 and 0.051). All four differences move. Keeping the same miss rate with a smaller bank therefore takes a wider band and more review. `m10` instead catches a larger share of its misses (by 0.303 at r = 1.5 and 0.168 at r = 2, both moves).
- **ISP-AD, pooled:** only `aso` against `m100` moves, and it catches a larger share of the misses (by 0.146 at r = 1.5 and 0.118 at r = 2).

This fits the main results: on ISP-AD, memory size changes little at the operating point, and on MVTec AD's screw a smaller bank costs recall (`41_results_mvtec_ad.md`; full tables in `docs/results.md`, P3.1).

## An operator's view at 1% defects

The rates above do not depend on how common defects are. To show what they mean on a line, we convert them to counts per 1,000 items at a defect share of 1%. This is an illustration, not a separate result.

| r | Sent to review | Defects rescued | False alarms avoided | Defects still auto-accepted |
|---|---|---|---|---|
| 1 | 0.0 | 0.0 | 0.0 | 3.4 |
| 1.5 | 73.5 | 1.0 | 26.9 | 2.4 |
| 2 | 132.3 | 1.7 | 33.0 | 1.7 |
| 3 | 238.4 | 2.5 | 42.9 | 0.9 |

Per 1,000 items at 1% defects; ISP-AD, pooled, `m100`, α = 10%. Source: `artifacts/results/review_zone/isp_ad/review_zone_alpha0.1.csv`.

At r = 2, the band sends 132.3 of every 1,000 items to a person, rescues 1.7 defects that the two-way rule would have accepted, avoids 33.0 false alarms, and still accepts 1.7 defects automatically. At a low defect rate, most reviewed items are good ones.

**No band width is recommended.** Whether r = 2 is worth 132.3 reviews per 1,000 items depends on what a review costs against what a missed defect costs, and on the line's real defect rate. Neither is known here, and choosing a width from these results would break fair-test rule 4. The trade-off is reported for every r instead.

## Limits

- **The guarantees cover good images only.** How many defects the band catches is measured, not promised, and it depends on the data and the memory setting.
- **Few errors behind some rates.** On MVTec AD, misses caught and false alarms caught often rest on a handful of errors per seed, and they are undefined on seeds without errors.
- **The evaluation sets are rich in defects** (27–54%), so the review load is reported per group; the 1% view is an illustration that assumes the measured per-group rates carry over to a line.
- **Three seeds,** so most memory comparisons at a fixed r are not resolved.
- **The upper edge is mirrored, not calibrated.** It inherits τ's guarantee (G1), but nothing more is claimed for it.

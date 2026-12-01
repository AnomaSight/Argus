# Presentation pack: what goes on each slide

The numbers for the final presentation, one slide at a time, each with its source and the figure
to use. Every number is copied from a file that `scripts/check_report_numbers.py` or the review
(#55, #56) traced to `artifacts/results/`. Fuller tables: `docs/key_numbers.md` (MVTec AD,
stress, real-world photos) and `docs/report/` (method, ISP-AD, review band, ASO).

Means are over 3 seeds, with the lowest and highest seed in brackets. "Target" is the
false-positive rate (FPR) we ask for; "τ" is the cut-off score above which an image is flagged.

## 1. Title and the question

**Can a PatchCore detector keep a promised false-alarm rate when its memory bank is 10× or 100×
smaller?** And what does a smaller bank cost in caught defects, which AUROC alone may hide?

## 2. Why it matters

- A factory line cares about two numbers at one cut-off: how many good parts are thrown away
  (FPR) and how many defects slip through (recall). AUROC averages over all cut-offs and can
  hide a change at the one that is used.
- Full-memory PatchCore stores every patch of every good image: 613 MB for 200 hazelnut
  photos, 1.2 GB per ISP-AD modality, about 200–560 ms per image.

## 3. Method in one picture

- **Detector:** PatchCore, WideResNet-50 features, distance to the nearest stored good patch;
  image score = largest patch distance. Heatmap = the patch distances.
- **Four memory sizes from one greedy run:** 100%, 10%, 1%, and ASO's automatic size
  (0.8–1.6% of the bank). The smaller banks are nested prefixes, checked: 0 violations.
- **Cut-off:** Wilks's distribution-free rule on calibration images only (good images, never
  test). Guarantee: with 95% confidence, the true FPR is at most the target.
- Calibration images needed: 29 for a 10% target, 59 for 5%, 149 for 2%. MVTec AD gives 100,
  so it runs 10% and 5%; ISP-AD gives 150, so it also runs 2%.
- **Data:** MVTec AD hazelnut (easy) and screw (hard); ISP-AD (real factory, three imaging
  modalities: LSM-2, LSM-1, ASM). 3 seeds each.
- Figure: `docs/figures/aso_mvtec_ad_screw.png` (how ASO picks its size).

## 4. We reproduce the published baselines first

| Check | Ours | Published | Verdict |
|---|---|---|---|
| MVTec AD hazelnut, image AUROC, 10% coreset | 1.0000 | 1.0000 (official code) | pass |
| MVTec AD screw, image AUROC, 10% coreset | 0.9816 (0.9793–0.9834) | 0.9877 | pass (±1 point band) |
| ISP-AD FPR at 10% target, LSM-2 / LSM-1 / ASM | 7.2% / 5.5% / 5.0% | 6.7% / 6.5% / 6.8% (Deng) | pass |
| ISP-AD image AUROC, LSM-2 / LSM-1 / ASM | 0.986 / 0.850 / 0.930 | 0.893 / 0.752 / 0.860 (Deng) | higher than Deng, cause not testable |

Source: `docs/report/20_method_patchcore.md`, `docs/report/40_results_isp_ad.md`.

## 5. Headline 1: the false-alarm promise holds at every memory size

- **MVTec AD: 48 of 48 runs** at or under target (highest single run: 5.9% at a 10% target;
  4.95%, 5 of 101 good screws, at 5%).
- **ISP-AD: all 36 per-modality rows and 12 pooled rows** meet their target (10%, 5% and 2%).
  One single seed went over (LSM-1, 1% memory, 11.0% at 10%), which the guarantee allows.
- Memory size never moved FPR under the pre-registered rule, on either dataset.
- Figures: `docs/figures/memory_mvtec_ad_pooled_alpha0.1.png`,
  `docs/figures/memory_isp_ad_pooled_alpha0.1.png`.

## 6. Headline 2: the cost of less memory depends on the product

| Object, 10% target | Memory | FPR | Recall | Image AUROC | Bank | ms / image |
|---|---|---|---|---|---|---|
| hazelnut | 100% | 3.8% | 99.5% | 1.000 | 613 MB | 207 |
| hazelnut | 1% | 2.8% | 100.0% | 0.999 | 6.1 MB | 37 |
| screw | 100% | 5.0% | 83.8% | 0.967 | 490 MB | 194 |
| screw | 10% | 4.3% | 74.2% | 0.963 | 49 MB | 51 |
| screw | 1% | 4.0% | 59.7% | 0.917 | 4.9 MB | 38 |
| ISP-AD pooled | 100% | 5.9% | 65.7% | 0.922 | 1,200 MB | 563 |
| ISP-AD pooled | 1% | 6.7% | 74.5% | 0.944 | 12 MB | 48 |

- **Hazelnut:** 1% memory is as good as 100%, 100× smaller and 5.5× faster.
- **Screw, the hidden cost:** 100% → 10% memory moves AUROC by only 0.004 but loses
  **10 points of recall** (83.8% → 74.2%). AUROC would have said "no change".
- **ISP-AD:** no loss is resolved; where the rule flags a change (LSM-1, LSM-2), the smaller
  bank catches *more* defects.
- Sources: `docs/key_numbers.md` §1, `docs/report/40_results_isp_ad.md`.
- Figures: `docs/figures/memory_mvtec_ad_screw_alpha0.1.png`,
  `docs/figures/memory_isp_ad_pooled_alpha0.1.png`.

## 7. Headline 3: a human review band catches the near misses

Images scoring near τ go to a person. Width r = 2 is what the demo uses (fixed in advance).

| Pooled, full memory, 10% target | Good parts reviewed | Misses caught | Remaining miss rate (from) |
|---|---|---|---|
| MVTec AD, r = 2 | 7.8% | 64% | 3.5% (10.4%) |
| ISP-AD, r = 2 | 13.1% | 51% | 17.0% (34.3%) |

- Both guarantees (no more than α of good parts auto-rejected; no more than rα sent anywhere
  but "good") held on all 96 MVTec AD and 192 ISP-AD rows.
- On a line with 1% defects (ISP-AD, r = 2): per 1,000 items, 132 reviewed, 1.7 defects
  rescued, 33 false alarms avoided.
- No width is recommended: that depends on what a review and a miss cost.
- Source: `docs/report/42_results_review_zone.md`. Figure: `docs/figures/review_isp_ad_alpha0.1.png`.

## 8. Does the heatmap point at the real defect?

- Hazelnut: 97–100% of defects raise an alarm with the hottest spot on the defect, against 35%
  by chance placement.
- Screw: 74% against 4% by chance (full memory, 10% target).
- Source: `docs/key_numbers.md` §3.

## 9. Robustness: where it breaks

- **JPEG:** quality 50 is fine; quality 30 flags 29–94% of good hazelnuts.
- **Blur:** screw breaks at 2 px, hazelnut at 4 px.
- **Real-world photos:** a different background or object flags 100% of good parts; a mirrored
  screw 95%; hazelnut in greyscale 94%. It learns one camera rig, not "broken objects".
- Sources: `docs/key_numbers.md` §4–5. Figure: `docs/figures/stress_mvtec_ad_screw_alpha0.1.png`.

## 10. ASO: cheaper inspection, not cheaper setup, and an early stop

- ASO picks 1.2–1.6% of the bank on MVTec AD and 0.8–1.0% on ISP-AD, close to the fixed 1% bank.
- Its real setup cost is the full 10% greedy run (hazelnut 23.1 s, not 3.6 s).
- Our early-stopping rule, with a proof that it never stops before ASO's choice, cuts setup by
  49–70%. Nothing measured moved in any of the 15 runs.
- Source: `docs/report/21_method_memory_aso.md`.

## 11. Live demo (2–3 minutes)

Start it with `make demo` and open <http://localhost:5173>. That runs the API on :8000 and the web app
together, and Ctrl-C stops both. Docker is not installed on the demo laptop, so skip `docker compose`.
Everything works offline: the WideResNet-50 weights are cached and the fonts are bundled.
Photos are in `demo_images/`. The page opens on hazelnut, 100% memory, seed 20260801, which
is the run below (5% target, review band r = 2).

**Before the judges arrive, inspect one photo once.** The first inspection loads the model
(about 1.5 s); after that each photo takes 0.15–0.3 s.

1. **Hazelnut, 100% memory, `hazelnut_crack_000.png`:** **Defect**, score 2.554 against
   τ 2.134. The heatmap lands on the crack.
2. **`hazelnut_good_000.png`:** **Good**, score 1.618.
3. **Screw, 100% memory, `screw_manipulated_front_000.png`:** **Review**. Its score, 1.487, is
   inside the band 1.443–1.490, which is slide 7 live.
4. **`screw_thread_side_000.png`:** **Good**, score 1.328. This is a real miss: thread-side
   defects are the weak spot (slide 12). Say so rather than hide it.
5. **Switch hazelnut to 1% memory:** the bank is 100× smaller and inspection faster. The crack
   is still **Defect** (2.578), while `hazelnut_cut_000.png` moves from Defect to **Review**
   (2.438). Less memory pushes borderline defects toward the band.
6. **Results page:** the tables behind slides 5–7, one topic at a time.

If the live demo fails, use the screenshots in `docs/figures/demo_{inspect_crack,verdict,review,results}.jpg`.

## 12. Limits (say them before the judges do)

1. Only 2 MVTec AD categories and 3 seeds; most memory comparisons are "not resolved".
2. Screw recall is low at strict targets: 63.9% at 5% even with full memory; thread-side
   defects 52% / 30%.
3. Rig-specific: any change in camera, background or lighting needs recalibration.
4. 2% target only on ISP-AD (MVTec AD has 100 calibration images, 149 needed).
5. Our ISP-AD AUROC is 0.07–0.10 above Deng's; the cause could not be tested.
6. The guarantee covers good parts only. Recall is measured, never promised.

## 13. Conclusion

A 100× smaller memory bank keeps the calibrated false-alarm promise on every dataset we tested.
Whether it keeps the defects depends on the product, and AUROC can hide the loss. So check
recall at the cut-off you deploy, not AUROC.

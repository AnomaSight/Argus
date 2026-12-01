# Results: ISP-AD

ISP-AD is where the study's question gets its most precise answer. It has 200 good evaluation images and 150 calibration images per modality, three modalities and three seeds, and Deng (2026) has already published full-memory PatchCore results on it. This section first checks that our full-memory runs reproduce Deng's, then shrinks the memory bank. The full tables are in `docs/results.md` (A3.2, A3.3 and A3.4).

Throughout, **FPR** is the share of good images flagged as defects, **recall** the share of defect images flagged, and **point recall** the recall on ISP-AD's small "point" defects alone, which is what Deng's recall counts. An image is flagged when its score is above the cut-off **τ**, which is fitted on the 150 calibration images only, with Wilks's distribution-free rule (Wilks, 1941; `22_method_calibration.md`). At a target α and confidence 95%, the rule promises that the true FPR is at most α. Each number below is a mean over 3 seeds, with the lowest and highest seed in brackets.

## Reproducing Deng's PatchCore

Our ISP-AD splits copy Deng's design: per modality, 300 support, 150 calibration and 200 evaluation normals, every defect in the test set, WideResNet-50 layers 2 and 3 at 256 × 256 pixels, full memory, and an image score equal to the largest patch distance. At α = 10% and 95% confidence, τ is the 142nd smallest of the 150 calibration scores. These are the study's own `m100` runs, not a separate baseline.

**The pass rule was fixed before any number was seen.** Image AUROC passes when our three-seed mean is within 0.03 of Deng's, and is otherwise marked EXPLAIN. FPR passes when Deng's value lies inside the envelope of our per-seed 95% Wilson intervals and our mean is at most 10%. Point recall is compared descriptively.

| Modality | Image AUROC, ours | Deng | Difference | Verdict | FPR, ours | Deng | Verdict | Point recall, ours (pooled) | Deng |
|---|---|---|---|---|---|---|---|---|---|
| LSM-2 | 0.986 (0.983–0.990) | 0.893 | +0.093 | EXPLAIN | 7.2% (4.0%–9.0%) | 6.7% | PASS | 83.8% (83 of 99) | 26.3% (26 of 99) |
| LSM-1 | 0.850 (0.840–0.865) | 0.752 | +0.098 | EXPLAIN | 5.5% (4.0%–8.0%) | 6.5% | PASS | 36.2% (50 of 138) | 13.0% (18 of 138) |
| ASM | 0.930 (0.910–0.944) | 0.860 | +0.070 | EXPLAIN | 5.0% (4.0%–6.0%) | 6.8% | PASS | 39.8% (49 of 123) | 35.0% (43 of 123) |

Source: `artifacts/results/isp_ad/deng_reproduction.csv`; Deng's values are from Deng (2026), Table 2, PatchCore rows. Point recall is pooled over the three seeds, as Deng reports it.

**FPR reproduces on all three modalities.** Our mean FPR is 5.0–7.2% against Deng's 6.5–6.8%, every Deng value lies inside our interval envelope, and every mean is below the 10% target. The calibrated quantity behaves as in Deng.

**AUROC does not reproduce: ours is higher on every modality,** by 0.070 to 0.098. Point recall is higher too, which fits better separation at the same FPR. We looked for the cause without changing anything on test results (fair-test rule 4).
- **Split draws are not enough on their own.** Our seed ranges are small next to each gap. The gap is largest on LSM-1, the modality whose splits draw least from `test/good`, and smallest on ASM, which draws most, so it does not follow the pooling of train and test goods. Deng's split code is not public, so we cannot compare draws directly.
- **The features are a likely common cause, but cannot be tested here.** Our patches are averaged over a 3 × 3 neighbourhood before pooling, as in official PatchCore. Deng's paper does not say whether its patches are, and unaggregated patches would lower AUROC on every modality in the same direction, which is what we see. This is a hypothesis: we did not change our features to find out.
- **Image loading explains at most part of it.** The LSM images are colour files and ASM is greyscale. If Deng read the LSM images as greyscale, its inputs differ from ours. But ASM is greyscale in both and still shows +0.070.
- **No leakage.** No ISP-AD image is a copy of a support image: no nearest-support pixel distance is 0 in any role, modality or seed. Calibration and evaluation normals are as close to the support set as each other (`artifacts/checks/a34_near_duplicates_isp_ad.md`).

**What this means for the study.** The study's question is relative: does a smaller bank change FPR and recall against the full bank, within one fixed pipeline? A pipeline that separates ISP-AD better than Deng's does not bias that comparison, and FPR, the quantity the calibration controls, matches Deng's. Our absolute AUROC and recall on ISP-AD are our own and are reported as such. Deng is a preprint, not yet peer-reviewed.

## The memory sweep

We built the four memory settings (`m100`, `m10`, `m1` and `aso`; `21_method_memory_aso.md`) for every modality and seed: 36 runs. For each run and each target (α = 10%, 5% and 2%; ISP-AD's 150 calibration images support all three), τ is fitted on that run's calibration scores only, and FPR, recall, point recall and image AUROC are measured on the evaluation normals and the test defects.

**Pooled rows.** We also treat the three modalities as one inspection system. Per seed, the false positives and flagged defects of the three modalities are added up, each modality keeping its own τ, and the rates come from those sums: 600 normals, 265 defects and 120 point defects. AUROC is averaged over the modalities instead, because scores from different banks are on different scales.

**The reading rule was fixed before these results existed.** It was committed alone (commit `0619bdf`, 2026-12-01) before any `m10`, `m1` or `aso` metric on ISP-AD was computed. Each setting is compared with `m100`, and `aso` also with `m1`, by the paired per-seed difference Δ.
- A metric **moves** when the two settings' per-seed ranges do not overlap at all (touching counts as overlap). With three seeds this means all three differences have the same sign.
- Image AUROC is **flat** when the mean Δ is at most 0.01 in size.
- A **hidden cost** is a flat AUROC while FPR, recall or point recall moves: AUROC would miss a change at the operating point.
- Everything else is **not resolved**.

What had been seen before the rule: the `m100` results at α = 10% (the comparison with Deng above). The `m100` tables at 5% and 2% had been computed by the same report run but, as far as is known, not read; the protocol's change log records this.

| Setting | FPR | Recall | Point recall | Image AUROC | Bank (MB) | Time per image (ms) | Setup (s) |
|---|---|---|---|---|---|---|---|
| `m100` | 0.059 (0.057–0.063) | 0.657 (0.604–0.732) | 0.506 (0.450–0.608) | 0.922 (0.913–0.932) | 1,200 | 563.3 | 0.0 |
| `m10` | 0.057 (0.052–0.060) | 0.698 (0.626–0.781) | 0.564 (0.483–0.675) | 0.937 (0.928–0.945) | 120 | 82.7 | 84.4 |
| `m1` | 0.067 (0.047–0.088) | 0.745 (0.634–0.875) | 0.611 (0.458–0.808) | 0.944 (0.938–0.949) | 12.00 | 48.4 | 8.9 |
| `aso` | 0.059 (0.045–0.070) | 0.727 (0.649–0.804) | 0.575 (0.475–0.700) | 0.944 (0.937–0.949) | 11.23 | 48.6 | 8.4 |

Pooled over the three modalities, at α = 10%: mean (min–max) over 3 seeds. Source: `artifacts/results/isp_ad/memory_sweep_pooled_alpha0.1.csv`. Setup is the greedy time to reach the bank's size; for `aso` the real cost is greater (`21_method_memory_aso.md`).

Figures: `docs/figures/memory_isp_ad_pooled_alpha{0.1,0.05,0.02}.png` (pooled) and `docs/figures/memory_isp_ad_{LSM_2,LSM_1,ASM}_alpha{0.1,0.05,0.02}.png` (per modality): FPR, recall, point recall and image AUROC against memory setting, with seed ranges and the target line.

**1. The FPR promise holds everywhere.** All 36 per-modality rows (3 modalities × 4 settings × 3 targets) and all 12 pooled rows meet their target (mean FPR ≤ α), and none clearly breaks it (no row where even the lowest per-seed Wilson lower bound is above α). **No FPR moves** for any setting at any target. Pooled mean FPR stays between 0.057 and 0.067 at α = 10%. Single seeds may sit above α, and one does: LSM-1 `m1` reaches 0.110 on one seed at α = 10%. That is allowed, because the guarantee is over repeated calibration draws, and each seed's FPR is itself an estimate on 200 images.

**2. A smaller bank never loses recall in a way the rule resolves.** Every row that moves is listed below, at every target; each one is a gain for the smaller bank.

| Modality | Comparison | Target | Δ recall | Δ point recall | Δ image AUROC | Reading |
|---|---|---|---|---|---|---|
| LSM-2 | `m10` vs `m100` | 10% | +0.021 | +0.061 | +0.001 | recall and point recall move; AUROC flat: hidden cost |
| LSM-2 | `m1` vs `m100` | 5% | +0.038 | +0.111 | +0.003 | recall and point recall move; AUROC flat: hidden cost |
| LSM-2 | `aso` vs `m100` | 5% | +0.038 | +0.111 | +0.001 | recall and point recall move; AUROC flat: hidden cost |
| LSM-1 | `m1` vs `m100` | 10% | +0.137 | +0.138 | +0.047 | recall moves; AUROC not flat |
| LSM-1 | `aso` vs `m100` | 10% | +0.151 | +0.138 | +0.051 | recall moves; AUROC not flat |

Mean paired Δ over 3 seeds (setting − reference). Sources: `artifacts/results/isp_ad/memory_sweep_effects_alpha{0.1,0.05}.csv`. Nothing moves at α = 2%.

- **The three hidden-cost rows are all gains, and all LSM-2.** The pre-registered flag does not look at direction, so they are marked as written: AUROC hides a change at the operating point, but the change is that the smaller bank catches more defects. A likely reason, offered as a hypothesis: LSM-2 is saturated in AUROC (`m100` reaches 0.986), so the operating point is the only place where a difference can still show.
- **On LSM-1, `m1` and `aso` catch more defects,** and AUROC rises with them, so these are not hidden.
- **Everything else is not resolved.** On ASM, recall spreads widely over seeds (`m100` at α = 10%: 0.203–0.689), so even a mean gap like 0.590 for `m1` against 0.459 for `m100` is not resolved. Pooled, nothing moves at any target.

**3. `aso` and `m1` are indistinguishable.** No metric moves on any `aso` against `m1` row, and AUROC is flat on all of them (the largest mean difference is 0.004). This was expected: on ISP-AD the two banks are near-duplicates (`21_method_memory_aso.md`).

**4. The cost side.** Pooled, `m10` cuts the bank from 1,200 to 120 MB and the time per image from 563.3 to 82.7 ms; `m1` and `aso` keep 12.00 and 11.23 MB at 48.4 and 48.6 ms. Against that, no loss of FPR, recall or point recall is resolved at any target, and pooled image AUROC is higher for every smaller bank (by 0.015 to 0.022, which is not flat). One metric does fall as memory shrinks: pixel AUROC on ASM, from 0.710 for `m100` to 0.677–0.679 for `m1` and `aso`. It lies outside the reading rule, which covers image-level metrics only.

## What it means for the study question

Deng ran ISP-AD with full memory only. On the same data and splits, a memory bank 100 times smaller keeps the calibrated FPR promise at every target, and no loss of recall is resolved under a rule written before the results. Where the rule does flag a change, the smaller bank catches more defects, not fewer. On ISP-AD, then, the guarantee does not depend on keeping every patch, and ASO's automatic size behaves like the fixed 1% bank. MVTec AD's screw category tells a different story at the operating point (`41_results_mvtec_ad.md`; full tables in `docs/results.md`, P3.1), so this is a finding about this data, not a general law.

## Limits

- **Three seeds.** "Not resolved" is the honest reading of most rows: with three seeds, the per-seed ranges overlap easily, and a real difference of a few points would go unflagged.
- **Absolute numbers are ours, not Deng's.** Our AUROC is 0.070–0.098 above Deng's for a reason we could not test, so our absolute recall should not be compared directly with Deng's.
- **Image-level reading rule.** Pixel AUROC and PRO are reported in the appendix tables but are not judged by the rule; pixel AUROC on ASM falls with memory.
- **One backbone, one scoring rule.** WideResNet-50, k = 1, no reweighting. Other choices may react to memory differently.
- **The gains are unexplained.** Why smaller banks catch more defects on LSM-1 and LSM-2 is not tested here; the saturation reading for LSM-2 is a hypothesis.

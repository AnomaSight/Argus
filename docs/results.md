# Results

Numbers in this file come only from `artifacts/results/`, written by `argus report` (P2.2) and `argus stress-report` (P4.1). The one exception is the baseline check below, which comes from `artifacts/baseline/results/` (`argus baseline-report`, A2.7) and is not part of the study. The rules behind them are in `docs/experiment_protocol.md`. Sections without real runs yet hold the method and the table layout only.

## Baseline check (A2.7) — not part of the study (protocol rule 6)

**Question.** Does our PatchCore reproduce the published WRN-50 numbers? If it does not, every later result is suspect. This is the implementation's sanity check, run once, and kept apart from the study: its runs live under `artifacts/baseline/` (`report` only reads `artifacts/scores/`), and none of its numbers enter the study's tables.

**How it is run.** `argus run configs/experiments/baseline.yaml --dataset mvtec_ad` with split `full_train`: every `train/good` image is support (hazelnut 391 images, N = 306,544 patches; screw 320, N = 250,880) and the original MVTec AD test set is scored (hazelnut 110 images, 70 defects; screw 160, 119 defects). Preset `patchcore` (224 px), WRN-50 layers 2+3, k = 1, Euclidean distance, σ = 4. `m10` (the check, 10% greedy coreset) on seeds 20260801–03, since the greedy start depends on the seed; `m100` (no coreset) on one seed. Then `argus baseline-report --dataset mvtec_ad --category hazelnut screw`.

### mvtec_ad / hazelnut

110 test images (70 defects), every `train/good` image as support.

| Source | Image AUROC | Δ image vs official | Pixel AUROC, all test images | PRO, all test images | Pixel AUROC, defect images | PRO, defect images |
|---|---|---|---|---|---|---|
| **Ours m10** (3 seeds, coreset 30,654) | 1.0000 (1.0000–1.0000) | +0.0000 | 0.9868 (0.9867–0.9868) | 0.9439 (0.9435–0.9444) | 0.9798 (0.9797–0.9798) | 0.9221 (0.9216–0.9226) |
| **Ours m100** (1 seed, coreset 306,544) | 1.0000 | +0.0000 | 0.9867 | 0.9415 | 0.9798 | 0.9199 |
| Official PatchCore WR50, 10% | 1.0000 | – | 0.9868 | 0.5911 | 0.9791 | 0.9289 |
| ASO paper, 10% baseline, WRN-101 | 1.0000 | – | 0.9880 | – | – | 0.9810 |
| PatchCore paper, PatchCore-10%, mean of 15 classes | 0.9900 | – | 0.9810 | – | – | 0.9350 |

**PASS**: ours m10 seed mean − official image AUROC = +0.0000 (+0.00 points; the pass band is ±1 point).

### mvtec_ad / screw

160 test images (119 defects), every `train/good` image as support.

| Source | Image AUROC | Δ image vs official | Pixel AUROC, all test images | PRO, all test images | Pixel AUROC, defect images | PRO, defect images |
|---|---|---|---|---|---|---|
| **Ours m10** (3 seeds, coreset 25,088) | 0.9816 (0.9793–0.9834) | -0.0061 | 0.9933 (0.9930–0.9936) | 0.9635 (0.9621–0.9652) | 0.9916 (0.9913–0.9919) | 0.9556 (0.9547–0.9572) |
| **Ours m100** (1 seed, coreset 250,880) | 0.9861 | -0.0016 | 0.9932 | 0.9596 | 0.9914 | 0.9514 |
| Official PatchCore WR50, 10% | 0.9877 | – | 0.9952 | 0.7326 | 0.9938 | 0.9850 |
| ASO paper, 10% baseline, WRN-101 | 0.9870 | – | 0.9940 | – | – | 0.9920 |
| PatchCore paper, PatchCore-10%, mean of 15 classes | 0.9900 | – | 0.9810 | – | – | 0.9350 |

**PASS**: ours m10 seed mean − official image AUROC = -0.0061 (-0.61 points; the pass band is ±1 point).

Ours: mean over seeds, (min–max) when there is more than one. Pixel metrics use the float16 heatmaps the C2 folders store; PRO is integrated to FPR 0.3 (MVTec reference).

Sources:
- Official PatchCore WR50, 10%: amazon-science/patchcore-inspection @ fcaa92f124fb1ad74a7acf56726decd4b27cbcad, models/IM224_WR50_L2-3_P01_D1024-1024_PS-3_AN-1/results.csv (WRN-50, 224 px, 10% coreset, k = 1).
- PatchCore paper, PatchCore-10%, mean of 15 classes: Roth et al., Towards Total Recall in Industrial Anomaly Detection, CVPR 2022, Table 5 (image AUROC, pixel AUROC, PRO); per-class numbers are in the supplement.
- ASO paper, 10% baseline, WRN-101: Kamiya, Yamashita and Hotta, ASO PatchCore, VISAPP 2026, Table 1 (10%-sampling PatchCore baseline, WideResNet-101, mean of 10 trials).

PRO is indicative only. The code at this commit computes no PRO, so the CSV's PRO columns come from an evaluation we cannot see. The papers report one PRO without saying which images it covers. The official README's mean PRO (94.4) is the CSV's `anomaly_pro` mean, so a published PRO is shown in the defect-images column.

**Readings.**
1. **Hazelnut matches exactly.** Image AUROC is 1.0000 on every seed, like the official model, and pixel AUROC over all test images is 0.9868, the official `full_pixel_auroc` (0.98677) to four decimals.
2. **Screw is 0.61 points below the official image AUROC** (seed mean 0.9816 against 0.9877), inside the 1-point band. What the numbers support:
   - the seed spread is 0.41 points (0.9793–0.9834), and the official value is a single greedy run (seed 0), and our single seeds land 0.43 to 0.84 points below it;
   - the coreset costs screw 0.27–0.68 points against our own `m100` (0.9861, 0.16 points below the official 10% value), consistent with the ASO paper, where screw has the largest image-AUROC drop (0.7 points) when ASO shrinks the 10% bank (Section 4.2, Tables 1 and 2: 98.7 → 98.0).

   A remaining possible cause, which cannot be checked without running the official code: our greedy sampler differs from the official one (A2.1, D2 and D3: one seeded start against the mean over 10 starts, a Gaussian projection against `nn.Linear`). Screw's pixel AUROC is 0.19 points below the official value (0.9933 against 0.9952).
3. **Squared against Euclidean distances does not matter.** The official code scores with faiss, which returns squared L2 distances; we use Euclidean (A2.4, D1). Image AUROC is identical, since squaring keeps the ranking. Pixel AUROC moves by at most 1.2e-4 (m10, seed 20260801: hazelnut 0.98682 → 0.98670, screw 0.99361 → 0.99363), far below screw's gap.

**PRO is indicative only.** Ours over all test images (0.94 and 0.96) is far from the official `full_pro` (0.59 and 0.73), and our defect-only PRO is 0.7 points (hazelnut) and 2.9 points (screw) below `anomaly_pro`. The official code at `fcaa92f` computes no PRO, so we cannot see how those columns were made. Ours follows the MVTec reference (P2.1).

## MVTec AD: memory size against the calibrated operating point (P3.1)

**Question.** Does shrinking PatchCore's memory bank change what happens at a calibrated cut-off, and does AUROC show it?

**How it is run.** The 24 A3.1 runs: hazelnut and screw × 100% / 10% / 1% / ASO memory × seeds 20260801–03, 100 calibration images each (C1 split). τ is fitted on the calibration scores only (Wilks, δ = 0.05) before any evaluation row is read; FPR is measured on the `label = 0` rows of `eval_normal` + `test` (hazelnut 131, screw 101), recall on the test defects (hazelnut 70, screw 119). `argus report --dataset mvtec_ad --category <c> --data-dir data`. The 2% target needs 149 calibration images and is not run on MVTec AD. Figures: `docs/figures/memory_mvtec_ad_{hazelnut,screw}_alpha{0.1,0.05}.png` (`make figures`).

### hazelnut, target 10%

| Setting | FPR | Recall | Image AUROC | Pixel AUROC | PRO | Bank MB | ms/image | Setup s |
|---|---|---|---|---|---|---|---|---|
| m100 | 0.038 (0.008–0.053)<br>CI 0.001–0.106 | 0.995 (0.986–1.000)<br>CI 0.923–1.000 | 1.000 (0.999–1.000) | 0.986 (0.986–0.986) | 0.941 (0.940–0.941) | 612.50 | 206.6 | 0.0 |
| m10 | 0.028 (0.008–0.046)<br>CI 0.001–0.096 | 0.990 (0.971–1.000)<br>CI 0.902–1.000 | 0.999 (0.999–1.000) | 0.986 (0.986–0.986) | 0.944 (0.943–0.944) | 61.25 | 52.6 | 23.1 |
| m1 | 0.028 (0.015–0.038)<br>CI 0.004–0.086 | 1.000 (1.000–1.000)<br>CI 0.948–1.000 | 0.999 (0.999–0.999) | 0.985 (0.985–0.986) | 0.945 (0.944–0.948) | 6.12 | 37.4 | 2.5 |
| aso | 0.025 (0.000–0.053)<br>CI 0.000–0.106 | 0.990 (0.986–1.000)<br>CI 0.923–1.000 | 0.999 (0.999–1.000) | 0.986 (0.986–0.986) | 0.946 (0.944–0.948) | 9.23 | 38.3 | 3.6 |

### hazelnut, target 5%

| Setting | FPR | Recall | Image AUROC | Pixel AUROC | PRO | Bank MB | ms/image | Setup s |
|---|---|---|---|---|---|---|---|---|
| m100 | 0.008 (0.000–0.015)<br>CI 0.000–0.054 | 0.971 (0.957–0.986)<br>CI 0.881–0.997 | 1.000 (0.999–1.000) | 0.986 (0.986–0.986) | 0.941 (0.940–0.941) | 612.50 | 206.6 | 0.0 |
| m10 | 0.010 (0.000–0.023)<br>CI 0.000–0.065 | 0.981 (0.971–1.000)<br>CI 0.902–1.000 | 0.999 (0.999–1.000) | 0.986 (0.986–0.986) | 0.944 (0.943–0.944) | 61.25 | 52.6 | 23.1 |
| m1 | 0.008 (0.000–0.015)<br>CI 0.000–0.054 | 0.943 (0.900–0.986)<br>CI 0.808–0.997 | 0.999 (0.999–0.999) | 0.985 (0.985–0.986) | 0.945 (0.944–0.948) | 6.12 | 37.4 | 2.5 |
| aso | 0.005 (0.000–0.015)<br>CI 0.000–0.054 | 0.976 (0.943–1.000)<br>CI 0.862–1.000 | 0.999 (0.999–1.000) | 0.986 (0.986–0.986) | 0.946 (0.944–0.948) | 9.23 | 38.3 | 3.6 |

### screw, target 10%

| Setting | FPR | Recall | Image AUROC | Pixel AUROC | PRO | Bank MB | ms/image | Setup s |
|---|---|---|---|---|---|---|---|---|
| m100 | 0.050 (0.050–0.050)<br>CI 0.021–0.111 | 0.838 (0.765–0.891)<br>CI 0.681–0.935 | 0.967 (0.960–0.975) | 0.992 (0.992–0.993) | 0.960 (0.952–0.968) | 490.00 | 194.4 | 0.0 |
| m10 | 0.043 (0.030–0.059)<br>CI 0.010–0.124 | 0.742 (0.731–0.748)<br>CI 0.645–0.817 | 0.963 (0.958–0.969) | 0.992 (0.991–0.992) | 0.960 (0.957–0.966) | 49.00 | 50.5 | 15.2 |
| m1 | 0.040 (0.030–0.050)<br>CI 0.010–0.111 | 0.597 (0.504–0.689)<br>CI 0.416–0.765 | 0.917 (0.908–0.925) | 0.980 (0.977–0.982) | 0.915 (0.904–0.923) | 4.90 | 37.8 | 1.7 |
| aso | 0.046 (0.020–0.059)<br>CI 0.005–0.124 | 0.700 (0.655–0.756)<br>CI 0.566–0.825 | 0.931 (0.925–0.935) | 0.984 (0.983–0.985) | 0.931 (0.924–0.939) | 6.23 | 37.7 | 2.1 |

### screw, target 5%

| Setting | FPR | Recall | Image AUROC | Pixel AUROC | PRO | Bank MB | ms/image | Setup s |
|---|---|---|---|---|---|---|---|---|
| m100 | 0.030 (0.000–0.050)<br>CI 0.000–0.111 | 0.639 (0.454–0.739)<br>CI 0.367–0.810 | 0.967 (0.960–0.975) | 0.992 (0.992–0.993) | 0.960 (0.952–0.968) | 490.00 | 194.4 | 0.0 |
| m10 | 0.036 (0.020–0.050)<br>CI 0.005–0.111 | 0.611 (0.471–0.681)<br>CI 0.383–0.758 | 0.963 (0.958–0.969) | 0.992 (0.991–0.992) | 0.960 (0.957–0.966) | 49.00 | 50.5 | 15.2 |
| m1 | 0.023 (0.010–0.040)<br>CI 0.002–0.097 | 0.501 (0.395–0.639)<br>CI 0.312–0.719 | 0.917 (0.908–0.925) | 0.980 (0.977–0.982) | 0.915 (0.904–0.923) | 4.90 | 37.8 | 1.7 |
| aso | 0.020 (0.000–0.030)<br>CI 0.000–0.084 | 0.538 (0.479–0.655)<br>CI 0.391–0.735 | 0.931 (0.925–0.935) | 0.984 (0.983–0.985) | 0.931 (0.924–0.939) | 6.23 | 37.7 | 2.1 |

Mean over 3 seeds, (min–max); CI is the 95% Wilson interval envelope across seeds. Flagged means score > τ.

**Readings.**
1. **The FPR promise holds in every cell.** No seed's measured FPR is above its target in any of the 48 (category, setting, seed, target) runs: the highest is 0.059 at 10% (screw) and 0.050 at 5% (screw m100). Every per-seed Wilson lower bound is below the target, so nothing even suggests a breach. The measured FPRs mostly sit well under α (hazelnut at 5%: 0.5–1.0%), as the Wilks rule's conservatism predicts (docs/report/22_method_calibration.md).
2. **Hazelnut: memory size changes nothing visible.** Image AUROC is 0.999–1.000, pixel AUROC 0.985–0.986 and PRO 0.94–0.95 at every size, down to the 1% bank (6 MB against 613 MB, 5.5× faster per image). Recall at the cut-off is 0.94–1.00 everywhere, with seed ranges that overlap. A null result, reported as protocol rule 5 asks.
3. **Screw: AUROC hides what memory costs at the operating point.** From 100% to 10% memory, image AUROC moves by 0.004 (0.967 → 0.963) and pixel AUROC not at all, but recall at the 10% target drops by 0.10 (0.838 → 0.742), with non-overlapping seed ranges (0.765–0.891 against 0.731–0.748). At 1% memory, AUROC falls by 0.05 (to 0.917) while recall falls by 0.24 (to 0.597). The same ordering holds at the 5% target (0.639 → 0.611 → 0.501), with wider seed ranges.
4. **ASO lands between 10% and 1% on screw.** It keeps 1.2–1.3% of the full bank and gets recall 0.700 at the 10% target and 0.538 at 5% (AUROC 0.931). On hazelnut every size is already at the ceiling, so ASO's choice (1.5%) costs nothing there. ASO's automatic size is cheap (6 MB, 2 s of search), but on screw it gives up recall that the 10% bank keeps.
5. **Screw's recall is seed-sensitive.** At the 5% target, m100's recall ranges 0.454–0.739 across seeds, against an image AUROC range of 0.960–0.975. With m = 100, τ is the second-largest calibration score, so one calibration image moves the cut-off, and on screw, where defects and goods overlap, that moves recall. More calibration images would tighten this.

## ISP-AD reproduction of Deng's PatchCore (A3.2)

**Question.** ISP-AD copies Deng's design exactly (protocol, "Datasets"): per modality 300 support, 150 calibration and 200 evaluation normals, every defect in `test`, WRN-50 layers 2+3 at 256 × 256 (`deng` preset), full memory, image score = largest k = 1 patch distance, τ by Wilks at α = 10%, δ = 5% (rank 142 of 150). Do our `m100` runs reproduce Deng's PatchCore row? These are the **study's own `m100` runs** on the C1 splits, not a separate baseline; A3.3 adds 10%, 1% and ASO beside them.

**How it is run.** `argus run configs/experiments/memory_sweep.yaml --dataset isp_ad --settings m100` (features and scores on MPS, greedy for the banks on CPU), then `argus report --dataset isp_ad --category <modality>` for LSM_2, LSM_1 and ASM, then `argus deng-report --dataset isp_ad`. Seeds 20260801–03, as Deng's.

**The pass rule, fixed before any number was seen (A3.2, D4).** AUROC PASS when |our three-seed mean − Deng| ≤ 0.03, otherwise EXPLAIN; the Hanley–McNeil SE at our mean AUROC and counts is shown beside each Δ. FPR PASS when Deng's FPR lies inside our envelope of per-seed Wilson intervals and our mean FPR is ≤ 10%. Point recall is descriptive only.

| Modality | Image AUROC (min–max) | Deng | Δ (HM SE) | AUROC | FPR (min–max) | Wilson envelope | Deng | FPR | Recall, all defects | Point recall (pooled) | Deng points |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LSM_2 | 0.986 (0.983–0.990) | 0.893 | +0.093 (0.008) | EXPLAIN | 7.2% (4.0%–9.0%) | 2.0–13.8% | 6.7% | PASS | 94.4% (93.8%–94.8%) | 83.8% (83/99) | 26.3% (26/99) |
| LSM_1 | 0.850 (0.840–0.865) | 0.752 | +0.098 (0.026) | EXPLAIN | 5.5% (4.0%–8.0%) | 2.0–12.6% | 6.5% | PASS | 51.9% (44.2%–56.8%) | 36.2% (50/138) | 13.0% (18/138) |
| ASM | 0.930 (0.910–0.944) | 0.860 | +0.070 (0.021) | EXPLAIN | 5.0% (4.0%–6.0%) | 2.0–10.2% | 6.8% | PASS | 45.9% (20.3%–68.9%) | 39.8% (49/123) | 35.0% (43/123) |

Source: Deng, arXiv:2608.15090, Table 2, PatchCore rows (three seeds; alarm recall is point defects pooled over seeds). Ours: `artifacts/results/isp_ad/deng_reproduction.{csv,md}`, from the α = 0.1 `_seeds.csv` tables.

- **AUROC rows:** every `eval_normal` row (the 200 normals) and every `test` defect, points and area, as Deng ("AUROC includes all native anomaly types", §3.2).
- **Recall:** ours over all defects is the study's recall; point recall counts the point defects alone (33, 46 and 41 per seed, so 99, 138 and 123 pooled, Deng's denominators) for the comparison with Deng.

**Readings.**
1. **FPR reproduces on all three modalities.** Our mean FPR is 5.0–7.2% against Deng's 6.5–6.8%, every Deng value is inside our Wilson envelope, and every mean is below the 10% target. Calibration behaves as in Deng.
2. **AUROC does not reproduce: ours is higher on every modality,** by 0.093 (LSM-2), 0.098 (LSM-1) and 0.070 (ASM), that is 11, 3.7 and 3.3 Hanley–McNeil SEs. Point recall is higher too (83.8% against 26.3% on LSM-2, 36.2% against 13.0% on LSM-1, 39.8% against 35.0% on ASM), consistent with better separation at the same FPR. The candidates, checked without tuning anything on test results (rule 4):
   - **Split draws: not enough on their own.** Our seed spread in AUROC is 0.007, 0.025 and 0.035, a fraction of each gap; Deng reports AUROC varying by about 0.006 across seeds for DINOv2 on LSM-2 (§4.1). Our splits pool `train/good` and `test/good` (C1) and every role gets the same mix: about 50% of each role comes from `test/good` on LSM-2, 27% on LSM-1 and 80% on ASM. The gap does not grow with that share (it is largest on LSM-1, the least pooled, and smallest on ASM, the most pooled). Deng also needs 650 normals where `train/good` has 401 (LSM-2) and 500 (ASM), but Deng's split code is not public, so whether Deng's roles mix the two sources the same way is unknown; roles drawn from different sources would make the evaluation normals less like the support set and lower AUROC.
   - **Features: a likely common cause, not testable here.** Ours follow official PatchCore (A1.3): each layer-2 and layer-3 patch is averaged over its 3 × 3 neighbourhood, layer 3 is upsampled to layer 2's grid, and the concatenation is pooled to 1,024 dimensions. Deng §3.3 says only that exact-memory PatchCore "retains all Wide-ResNet-50 layer-2/layer-3 support patches at 256 × 256 input". If Deng's patches are not locally aggregated, every modality would be affected in the same direction, which is what we see. Our features are not changed to find out (rule 4).
   - **Loading: documented, explains at most part of LSM.** Each file is opened with PIL and converted to RGB, resized to 256 × 256 (bilinear, antialiased) and normalised with ImageNet mean and std. Every ISP-AD image is already 256 × 256, so the resize is a no-op and interpolation cannot matter. The LSM files are colour (R, G and B differ in every one of 40 images checked per modality); the ASM files are 8-bit greyscale, copied to three channels. Deng mentions "the native 8-bit grayscale image" (§3.6, for a contrast covariate); if Deng's detector also read the LSM images as greyscale, its LSM inputs differ from ours. ASM is greyscale in both and still shows +0.070, so this cannot be the whole gap.
   - **Seed spread:** see split draws; it is small next to the gaps and does not change any verdict.

   **What this means for the study.** The study's question is relative: does shrinking memory change FPR and recall against `m100` under one fixed pipeline (A3.3)? A pipeline that separates ISP-AD better than Deng's does not bias that comparison, and FPR, the calibrated quantity, matches Deng. Our absolute AUROC and recall on ISP-AD are not Deng's, and are reported as ours.

## ISP-AD memory sweep runs (A3.3) — costs and structure only

**What exists.** All 36 ISP-AD score folders: LSM_2, LSM_1 and ASM × `m100`, `m10`, `m1`, `aso` × seeds 20260801–03, on the C1 splits of A3.2. The `m100` folders are A3.2's (commit `3de4297`), unchanged; the other 27 were scored by `argus run configs/experiments/memory_sweep.yaml --dataset isp_ad --stages scores` on MPS from `main` `e6eef84`, from banks built in A3.2 (greedy on CPU). Every folder passes `argus check-scores`, and the detector equals the file on all 150 calib rows of every (modality, seed). **No FPR, recall or AUROC is reported here; those come in A3.4.**

**Costs** (`argus run-summary --dataset isp_ad`, from `run.json` only):

| Category | Setting | Seeds | Coreset size per seed | Mean size | Fraction mean (min–max) | Bank MB | ms/image mean (min–max) | Setup s | Rows | Device | Commit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ASM | m100 | 3 | 307,200 / 307,200 / 307,200 | 307,200 | 1.0000 | 1,200.00 | 607.2 (603.5–613.6) | 0.00 | 424 | mps | 3de4297 |
| ASM | m10 | 3 | 30,720 / 30,720 / 30,720 | 30,720 | 0.1000 | 120.00 | 88.1 (87.0–89.2) | 83.52 | 424 | mps | e6eef84 |
| ASM | m1 | 3 | 3,072 / 3,072 / 3,072 | 3,072 | 0.0100 | 12.00 | 49.3 (49.2–49.4) | 8.75 | 424 | mps | e6eef84 |
| ASM | aso | 3 | 2,823 / 2,443 / 2,476 | 2,581 | 0.0084 (0.0080–0.0092) | 10.08 | 49.5 (49.2–49.8) | 7.42 | 424 | mps | e6eef84 |
| LSM_1 | m100 | 3 | 307,200 / 307,200 / 307,200 | 307,200 | 1.0000 | 1,200.00 | 576.5 (553.8–595.4) | 0.00 | 445 | mps | 3de4297 |
| LSM_1 | m10 | 3 | 30,720 / 30,720 / 30,720 | 30,720 | 0.1000 | 120.00 | 82.6 (80.3–86.6) | 84.26 | 445 | mps | e6eef84 |
| LSM_1 | m1 | 3 | 3,072 / 3,072 / 3,072 | 3,072 | 0.0100 | 12.00 | 48.9 (47.5–49.6) | 8.97 | 445 | mps | e6eef84 |
| LSM_1 | aso | 3 | 3,206 / 3,012 / 3,203 | 3,140 | 0.0102 (0.0098–0.0104) | 12.27 | 49.2 (48.2–51.1) | 9.16 | 445 | mps | e6eef84 |
| LSM_2 | m100 | 3 | 307,200 / 307,200 / 307,200 | 307,200 | 1.0000 | 1,200.00 | 506.1 (450.2–547.5) | 0.00 | 446 | mps | 3de4297 |
| LSM_2 | m10 | 3 | 30,720 / 30,720 / 30,720 | 30,720 | 0.1000 | 120.00 | 77.3 (75.0–78.5) | 85.35 | 446 | mps | e6eef84 |
| LSM_2 | m1 | 3 | 3,072 / 3,072 / 3,072 | 3,072 | 0.0100 | 12.00 | 47.0 (46.7–47.3) | 8.94 | 446 | mps | e6eef84 |
| LSM_2 | aso | 3 | 2,646 / 3,118 / 2,949 | 2,904 | 0.0095 (0.0086–0.0101) | 11.35 | 47.2 (46.1–48.0) | 8.48 | 446 | mps | e6eef84 |

Bank MB is float32 as held for search (half that on disk, float16). `Setup s` is greedy selection time to reach the bank's size, on CPU; 0 for `m100`. `ms/image` is MPS, batch size 1. The `m100` timings come from one sitting with the Mac awake on mains power (A3.2) and rise through it (450 → 614 ms), so read them as about ±15%.

**ASO's size** (k*, from the banks; N = 307,200 patches per bank, m1 = 3,072):

| Modality | Seed 01 | Seed 02 | Seed 03 | k*/N |
|---|---|---|---|---|
| LSM_2 | 2,646 | 3,118 | 2,949 | 0.86–1.01% |
| LSM_1 | 3,206 | 3,012 | 3,203 | 0.98–1.04% |
| ASM | 2,823 | 2,443 | 2,476 | 0.80–0.92% |

**Nesting** (`argus check-nesting`, both datasets). `m10`, `m1` and `aso` are prefixes of one greedy order and `m100` holds every patch, so with exact search a smaller bank can never give a lower score. Per image the chain `m100 ≤ m10 ≤ big ≤ small` (big and small are m1 and aso by size) is checked with exact comparisons; only `image_id` and `score` are read.

| Category | Seed | Images | m100 / m10 / m1 / aso | Order | Violations | Identical scores per pair |
|---|---|---|---|---|---|---|
| ASM | 20260801 | 424 | 307,200 / 30,720 / 3,072 / 2,823 | m100 ≤ m10 ≤ m1 ≤ aso | 0 / 0 / 0 | 19.6% / 1.9% / 65.8% |
| ASM | 20260802 | 424 | 307,200 / 30,720 / 3,072 / 2,443 | m100 ≤ m10 ≤ m1 ≤ aso | 0 / 0 / 0 | 22.2% / 1.9% / 38.2% |
| ASM | 20260803 | 424 | 307,200 / 30,720 / 3,072 / 2,476 | m100 ≤ m10 ≤ m1 ≤ aso | 0 / 0 / 0 | 17.9% / 2.6% / 40.3% |
| LSM_1 | 20260801 | 445 | 307,200 / 30,720 / 3,072 / 3,206 | m100 ≤ m10 ≤ aso ≤ m1 | 0 / 0 / 0 | 15.3% / 0.9% / 80.7% |
| LSM_1 | 20260802 | 445 | 307,200 / 30,720 / 3,072 / 3,012 | m100 ≤ m10 ≤ m1 ≤ aso | 0 / 0 / 0 | 20.0% / 0.7% / 87.4% |
| LSM_1 | 20260803 | 445 | 307,200 / 30,720 / 3,072 / 3,203 | m100 ≤ m10 ≤ aso ≤ m1 | 0 / 0 / 0 | 12.6% / 1.1% / 79.6% |
| LSM_2 | 20260801 | 446 | 307,200 / 30,720 / 3,072 / 2,646 | m100 ≤ m10 ≤ m1 ≤ aso | 0 / 0 / 0 | 24.9% / 1.1% / 57.6% |
| LSM_2 | 20260802 | 446 | 307,200 / 30,720 / 3,072 / 3,118 | m100 ≤ m10 ≤ aso ≤ m1 | 0 / 0 / 0 | 24.7% / 1.8% / 92.8% |
| LSM_2 | 20260803 | 446 | 307,200 / 30,720 / 3,072 / 2,949 | m100 ≤ m10 ≤ m1 ≤ aso | 0 / 0 / 0 | 20.0% / 1.6% / 81.8% |
| hazelnut | 20260801 | 301 | 156,800 / 15,680 / 1,568 / 2,501 | m100 ≤ m10 ≤ aso ≤ m1 | 0 / 0 / 0 | 10.3% / 3.0% / 19.6% |
| hazelnut | 20260802 | 301 | 156,800 / 15,680 / 1,568 / 2,267 | m100 ≤ m10 ≤ aso ≤ m1 | 0 / 0 / 0 | 7.0% / 2.7% / 24.9% |
| hazelnut | 20260803 | 301 | 156,800 / 15,680 / 1,568 / 2,319 | m100 ≤ m10 ≤ aso ≤ m1 | 0 / 0 / 0 | 5.0% / 4.0% / 28.9% |
| screw | 20260801 | 320 | 125,440 / 12,544 / 1,254 / 1,632 | m100 ≤ m10 ≤ aso ≤ m1 | 0 / 0 / 0 | 13.1% / 2.2% / 37.8% |
| screw | 20260802 | 320 | 125,440 / 12,544 / 1,254 / 1,547 | m100 ≤ m10 ≤ aso ≤ m1 | 0 / 0 / 0 | 16.9% / 1.6% / 40.3% |
| screw | 20260803 | 320 | 125,440 / 12,544 / 1,254 / 1,608 | m100 ≤ m10 ≤ aso ≤ m1 | 0 / 0 / 0 | 15.0% / 0.6% / 32.2% |

**0 violations on all 15 chains.**

**Reading for A3.4: on ISP-AD, `aso` and `m1` are near-duplicates.** ASO lands at 0.80–1.04% of the bank, within −20% to +4% of m1's 3,072 patches, so the two banks share most of their patches and give identical scores for 38–93% of images (MVTec AD: 20–40%, where ASO picked 1.2–1.6%). Differences between `aso` and `m1` on ISP-AD will therefore be small by construction. That is a finding about ASO's sizing on this data, not a bug.

## ISP-AD: memory size against the calibrated operating point (A3.4)

**Question.** Does shrinking PatchCore's memory bank (100%, 10%, 1%, ASO) change FPR and recall at a τ calibrated on 150 held-out good images, on real factory data? This is the experiment Deng did not run. ISP-AD supports all three targets (α = 10%, 5%, 2%; m = 150 ≥ 149).

**How it is run.**
- `argus report --dataset isp_ad --category <modality> --data-dir data` for LSM_2, LSM_1 and ASM (all three targets, pixel metrics on), on the 36 A3.3 runs; then `argus sweep-summary --dataset isp_ad`.
- **Pooled** rows (protocol, "Pooled over ISP-AD modalities (A3.4)"): per seed, FPR, recall and point recall from counts summed over the three modalities (600 normals, 265 defects, 120 point defects), each modality with its own τ; AUROC, pixel AUROC and PRO as the mean of the modalities; then mean (min–max) over seeds.
- **Reading rule** (protocol, "Reading a memory effect (A3.4)"), committed before any of these numbers existed (commit `0619bdf`, 2026-12-01 01:17 IST): a metric **moves** when a setting's per-seed range and the reference's do not overlap; image AUROC is **flat** when |mean Δ| ≤ 0.01; **hidden cost** = flat AUROC while FPR, recall or point recall moves. Everything else is not resolved.

### Per modality

#### isp_ad / LSM_2, FPR target 0.1 (delta 0.05)

| Setting | FPR | Recall | Point recall | Image AUROC | Pixel AUROC | PRO | Bank MB | ms/image | Setup s |
|---|---|---|---|---|---|---|---|---|---|
| m100 | 0.072 (0.040–0.090)<br>CI 0.020–0.138 | 0.944 (0.938–0.948)<br>CI 0.870–0.978 | 0.838 (0.818–0.848)<br>CI 0.656–0.933 | 0.986 (0.983–0.990) | 0.989 (0.989–0.989) | 0.856 (0.855–0.856) | 1200.00 | 506.1 | 0.0 |
| m10 | 0.058 (0.030–0.095)<br>CI 0.014–0.144 | 0.965 (0.958–0.969)<br>CI 0.898–0.989 | 0.899 (0.879–0.909)<br>CI 0.727–0.969 | 0.987 (0.984–0.991) | 0.989 (0.989–0.989) | 0.857 (0.857–0.858) | 120.00 | 77.3 | 85.4 |
| m1 | 0.055 (0.025–0.075)<br>CI 0.011–0.120 | 0.951 (0.938–0.969)<br>CI 0.870–0.989 | 0.859 (0.818–0.909)<br>CI 0.656–0.969 | 0.989 (0.983–0.993) | 0.989 (0.989–0.989) | 0.857 (0.856–0.859) | 12.00 | 47.0 | 8.9 |
| aso | 0.048 (0.020–0.075)<br>CI 0.008–0.120 | 0.948 (0.938–0.969)<br>CI 0.870–0.989 | 0.848 (0.818–0.909)<br>CI 0.656–0.969 | 0.988 (0.979–0.994) | 0.989 (0.988–0.989) | 0.856 (0.855–0.859) | 11.35 | 47.2 | 8.5 |

Mean over seeds, (min–max) when there is more than one; CI is the 95% Wilson
interval envelope across seeds. Flagged means score > tau.

#### isp_ad / LSM_2, FPR target 0.05 (delta 0.05)

| Setting | FPR | Recall | Point recall | Image AUROC | Pixel AUROC | PRO | Bank MB | ms/image | Setup s |
|---|---|---|---|---|---|---|---|---|---|
| m100 | 0.020 (0.010–0.035)<br>CI 0.003–0.070 | 0.875 (0.875–0.875)<br>CI 0.794–0.927 | 0.636 (0.636–0.636)<br>CI 0.466–0.778 | 0.986 (0.983–0.990) | 0.989 (0.989–0.989) | 0.856 (0.855–0.856) | 1200.00 | 506.1 | 0.0 |
| m10 | 0.032 (0.010–0.065)<br>CI 0.003–0.108 | 0.896 (0.875–0.906)<br>CI 0.794–0.950 | 0.697 (0.636–0.727)<br>CI 0.466–0.849 | 0.987 (0.984–0.991) | 0.989 (0.989–0.989) | 0.857 (0.857–0.858) | 120.00 | 77.3 | 85.4 |
| m1 | 0.022 (0.010–0.040)<br>CI 0.003–0.077 | 0.913 (0.885–0.948)<br>CI 0.806–0.978 | 0.747 (0.667–0.848)<br>CI 0.496–0.933 | 0.989 (0.983–0.993) | 0.989 (0.989–0.989) | 0.857 (0.856–0.859) | 12.00 | 47.0 | 8.9 |
| aso | 0.022 (0.010–0.040)<br>CI 0.003–0.077 | 0.913 (0.885–0.948)<br>CI 0.806–0.978 | 0.747 (0.667–0.848)<br>CI 0.496–0.933 | 0.988 (0.979–0.994) | 0.989 (0.988–0.989) | 0.856 (0.855–0.859) | 11.35 | 47.2 | 8.5 |

Mean over seeds, (min–max) when there is more than one; CI is the 95% Wilson
interval envelope across seeds. Flagged means score > tau.

#### isp_ad / LSM_2, FPR target 0.02 (delta 0.05)

| Setting | FPR | Recall | Point recall | Image AUROC | Pixel AUROC | PRO | Bank MB | ms/image | Setup s |
|---|---|---|---|---|---|---|---|---|---|
| m100 | 0.012 (0.005–0.015)<br>CI 0.001–0.043 | 0.854 (0.844–0.865)<br>CI 0.758–0.919 | 0.576 (0.545–0.606)<br>CI 0.380–0.753 | 0.986 (0.983–0.990) | 0.989 (0.989–0.989) | 0.856 (0.855–0.856) | 1200.00 | 506.1 | 0.0 |
| m10 | 0.010 (0.005–0.020)<br>CI 0.001–0.050 | 0.865 (0.854–0.875)<br>CI 0.770–0.927 | 0.606 (0.576–0.636)<br>CI 0.408–0.778 | 0.987 (0.984–0.991) | 0.989 (0.989–0.989) | 0.857 (0.857–0.858) | 120.00 | 77.3 | 85.4 |
| m1 | 0.012 (0.000–0.035)<br>CI 0.000–0.070 | 0.865 (0.802–0.948)<br>CI 0.711–0.978 | 0.606 (0.424–0.848)<br>CI 0.272–0.933 | 0.989 (0.983–0.993) | 0.989 (0.989–0.989) | 0.857 (0.856–0.859) | 12.00 | 47.0 | 8.9 |
| aso | 0.012 (0.000–0.035)<br>CI 0.000–0.070 | 0.865 (0.802–0.948)<br>CI 0.711–0.978 | 0.606 (0.424–0.848)<br>CI 0.272–0.933 | 0.988 (0.979–0.994) | 0.989 (0.988–0.989) | 0.856 (0.855–0.859) | 11.35 | 47.2 | 8.5 |

Mean over seeds, (min–max) when there is more than one; CI is the 95% Wilson
interval envelope across seeds. Flagged means score > tau.

#### isp_ad / LSM_1, FPR target 0.1 (delta 0.05)

| Setting | FPR | Recall | Point recall | Image AUROC | Pixel AUROC | PRO | Bank MB | ms/image | Setup s |
|---|---|---|---|---|---|---|---|---|---|
| m100 | 0.055 (0.040–0.080)<br>CI 0.020–0.126 | 0.519 (0.442–0.568)<br>CI 0.346–0.663 | 0.362 (0.261–0.435)<br>CI 0.156–0.578 | 0.850 (0.840–0.865) | 0.843 (0.837–0.847) | 0.400 (0.386–0.409) | 1200.00 | 576.5 | 0.0 |
| m10 | 0.063 (0.040–0.080)<br>CI 0.020–0.126 | 0.614 (0.568–0.663)<br>CI 0.468–0.750 | 0.464 (0.391–0.543)<br>CI 0.264–0.678 | 0.889 (0.876–0.899) | 0.856 (0.852–0.859) | 0.428 (0.418–0.433) | 120.00 | 82.6 | 84.3 |
| m1 | 0.083 (0.065–0.110)<br>CI 0.038–0.161 | 0.656 (0.611–0.726)<br>CI 0.510–0.806 | 0.500 (0.435–0.609)<br>CI 0.302–0.736 | 0.898 (0.884–0.910) | 0.845 (0.834–0.851) | 0.425 (0.409–0.444) | 12.00 | 48.9 | 9.0 |
| aso | 0.077 (0.060–0.105)<br>CI 0.035–0.155 | 0.670 (0.621–0.737)<br>CI 0.521–0.815 | 0.500 (0.413–0.609)<br>CI 0.283–0.736 | 0.902 (0.886–0.915) | 0.847 (0.835–0.858) | 0.428 (0.411–0.453) | 12.27 | 49.2 | 9.2 |

Mean over seeds, (min–max) when there is more than one; CI is the 95% Wilson
interval envelope across seeds. Flagged means score > tau.

#### isp_ad / LSM_1, FPR target 0.05 (delta 0.05)

| Setting | FPR | Recall | Point recall | Image AUROC | Pixel AUROC | PRO | Bank MB | ms/image | Setup s |
|---|---|---|---|---|---|---|---|---|---|
| m100 | 0.020 (0.005–0.050)<br>CI 0.001–0.090 | 0.354 (0.242–0.432)<br>CI 0.167–0.532 | 0.225 (0.196–0.283)<br>CI 0.107–0.425 | 0.850 (0.840–0.865) | 0.843 (0.837–0.847) | 0.400 (0.386–0.409) | 1200.00 | 576.5 | 0.0 |
| m10 | 0.015 (0.005–0.025)<br>CI 0.001–0.057 | 0.375 (0.305–0.432)<br>CI 0.222–0.532 | 0.225 (0.196–0.239)<br>CI 0.107–0.379 | 0.889 (0.876–0.899) | 0.856 (0.852–0.859) | 0.428 (0.418–0.433) | 120.00 | 82.6 | 84.3 |
| m1 | 0.015 (0.010–0.020)<br>CI 0.003–0.050 | 0.488 (0.379–0.579)<br>CI 0.288–0.673 | 0.275 (0.152–0.370)<br>CI 0.076–0.514 | 0.898 (0.884–0.910) | 0.845 (0.834–0.851) | 0.425 (0.409–0.444) | 12.00 | 48.9 | 9.0 |
| aso | 0.015 (0.010–0.020)<br>CI 0.003–0.050 | 0.488 (0.379–0.579)<br>CI 0.288–0.673 | 0.275 (0.152–0.370)<br>CI 0.076–0.514 | 0.902 (0.886–0.915) | 0.847 (0.835–0.858) | 0.428 (0.411–0.453) | 12.27 | 49.2 | 9.2 |

Mean over seeds, (min–max) when there is more than one; CI is the 95% Wilson
interval envelope across seeds. Flagged means score > tau.

#### isp_ad / LSM_1, FPR target 0.02 (delta 0.05)

| Setting | FPR | Recall | Point recall | Image AUROC | Pixel AUROC | PRO | Bank MB | ms/image | Setup s |
|---|---|---|---|---|---|---|---|---|---|
| m100 | 0.005 (0.005–0.005)<br>CI 0.001–0.028 | 0.098 (0.000–0.158)<br>CI 0.000–0.244 | 0.065 (0.000–0.109)<br>CI 0.000–0.230 | 0.850 (0.840–0.865) | 0.843 (0.837–0.847) | 0.400 (0.386–0.409) | 1200.00 | 576.5 | 0.0 |
| m10 | 0.005 (0.005–0.005)<br>CI 0.001–0.028 | 0.158 (0.000–0.242)<br>CI 0.000–0.337 | 0.087 (0.000–0.152)<br>CI 0.000–0.282 | 0.889 (0.876–0.899) | 0.856 (0.852–0.859) | 0.428 (0.418–0.433) | 120.00 | 82.6 | 84.3 |
| m1 | 0.005 (0.005–0.005)<br>CI 0.001–0.028 | 0.193 (0.000–0.337)<br>CI 0.000–0.437 | 0.080 (0.000–0.130)<br>CI 0.000–0.257 | 0.898 (0.884–0.910) | 0.845 (0.834–0.851) | 0.425 (0.409–0.444) | 12.00 | 48.9 | 9.0 |
| aso | 0.005 (0.005–0.005)<br>CI 0.001–0.028 | 0.189 (0.000–0.326)<br>CI 0.000–0.426 | 0.080 (0.000–0.130)<br>CI 0.000–0.257 | 0.902 (0.886–0.915) | 0.847 (0.835–0.858) | 0.428 (0.411–0.453) | 12.27 | 49.2 | 9.2 |

Mean over seeds, (min–max) when there is more than one; CI is the 95% Wilson
interval envelope across seeds. Flagged means score > tau.

#### isp_ad / ASM, FPR target 0.1 (delta 0.05)

| Setting | FPR | Recall | Point recall | Image AUROC | Pixel AUROC | PRO | Bank MB | ms/image | Setup s |
|---|---|---|---|---|---|---|---|---|---|
| m100 | 0.050 (0.040–0.060)<br>CI 0.020–0.102 | 0.459 (0.203–0.689)<br>CI 0.127–0.783 | 0.398 (0.171–0.659)<br>CI 0.085–0.784 | 0.930 (0.910–0.944) | 0.710 (0.707–0.715) | 0.274 (0.271–0.279) | 1200.00 | 607.2 | 0.0 |
| m10 | 0.048 (0.045–0.055)<br>CI 0.024–0.096 | 0.459 (0.216–0.689)<br>CI 0.138–0.783 | 0.407 (0.195–0.634)<br>CI 0.102–0.764 | 0.935 (0.917–0.949) | 0.701 (0.693–0.714) | 0.284 (0.281–0.286) | 120.00 | 88.1 | 83.5 |
| m1 | 0.063 (0.050–0.090)<br>CI 0.027–0.138 | 0.590 (0.243–0.946)<br>CI 0.160–0.979 | 0.537 (0.171–0.951)<br>CI 0.085–0.987 | 0.945 (0.930–0.956) | 0.679 (0.674–0.682) | 0.307 (0.294–0.328) | 12.00 | 49.3 | 8.7 |
| aso | 0.052 (0.050–0.055)<br>CI 0.027–0.096 | 0.514 (0.270–0.676)<br>CI 0.182–0.771 | 0.439 (0.195–0.634)<br>CI 0.102–0.764 | 0.943 (0.929–0.952) | 0.677 (0.670–0.685) | 0.299 (0.288–0.314) | 10.08 | 49.5 | 7.4 |

Mean over seeds, (min–max) when there is more than one; CI is the 95% Wilson
interval envelope across seeds. Flagged means score > tau.

#### isp_ad / ASM, FPR target 0.05 (delta 0.05)

| Setting | FPR | Recall | Point recall | Image AUROC | Pixel AUROC | PRO | Bank MB | ms/image | Setup s |
|---|---|---|---|---|---|---|---|---|---|
| m100 | 0.020 (0.010–0.025)<br>CI 0.003–0.057 | 0.126 (0.081–0.149)<br>CI 0.038–0.247 | 0.106 (0.073–0.146)<br>CI 0.025–0.284 | 0.930 (0.910–0.944) | 0.710 (0.707–0.715) | 0.274 (0.271–0.279) | 1200.00 | 607.2 | 0.0 |
| m10 | 0.020 (0.005–0.030)<br>CI 0.001–0.064 | 0.108 (0.041–0.162)<br>CI 0.014–0.262 | 0.098 (0.049–0.171)<br>CI 0.013–0.313 | 0.935 (0.917–0.949) | 0.701 (0.693–0.714) | 0.284 (0.281–0.286) | 120.00 | 88.1 | 83.5 |
| m1 | 0.020 (0.005–0.035)<br>CI 0.001–0.070 | 0.131 (0.041–0.216)<br>CI 0.014–0.323 | 0.122 (0.049–0.220)<br>CI 0.013–0.367 | 0.945 (0.930–0.956) | 0.679 (0.674–0.682) | 0.307 (0.294–0.328) | 12.00 | 49.3 | 8.7 |
| aso | 0.020 (0.005–0.035)<br>CI 0.001–0.070 | 0.149 (0.041–0.243)<br>CI 0.014–0.352 | 0.146 (0.049–0.244)<br>CI 0.013–0.393 | 0.943 (0.929–0.952) | 0.677 (0.670–0.685) | 0.299 (0.288–0.314) | 10.08 | 49.5 | 7.4 |

Mean over seeds, (min–max) when there is more than one; CI is the 95% Wilson
interval envelope across seeds. Flagged means score > tau.

#### isp_ad / ASM, FPR target 0.02 (delta 0.05)

| Setting | FPR | Recall | Point recall | Image AUROC | Pixel AUROC | PRO | Bank MB | ms/image | Setup s |
|---|---|---|---|---|---|---|---|---|---|
| m100 | 0.012 (0.005–0.015)<br>CI 0.001–0.043 | 0.045 (0.000–0.081)<br>CI 0.000–0.166 | 0.033 (0.000–0.049)<br>CI 0.000–0.161 | 0.930 (0.910–0.944) | 0.710 (0.707–0.715) | 0.274 (0.271–0.279) | 1200.00 | 607.2 | 0.0 |
| m10 | 0.012 (0.005–0.015)<br>CI 0.001–0.043 | 0.059 (0.014–0.095)<br>CI 0.002–0.183 | 0.041 (0.024–0.049)<br>CI 0.004–0.161 | 0.935 (0.917–0.949) | 0.701 (0.693–0.714) | 0.284 (0.281–0.286) | 120.00 | 88.1 | 83.5 |
| m1 | 0.010 (0.005–0.015)<br>CI 0.001–0.043 | 0.068 (0.014–0.108)<br>CI 0.002–0.199 | 0.049 (0.024–0.073)<br>CI 0.004–0.194 | 0.945 (0.930–0.956) | 0.679 (0.674–0.682) | 0.307 (0.294–0.328) | 12.00 | 49.3 | 8.7 |
| aso | 0.012 (0.005–0.015)<br>CI 0.001–0.043 | 0.068 (0.014–0.122)<br>CI 0.002–0.215 | 0.057 (0.024–0.073)<br>CI 0.004–0.194 | 0.943 (0.929–0.952) | 0.677 (0.670–0.685) | 0.299 (0.288–0.314) | 10.08 | 49.5 | 7.4 |

Mean over seeds, (min–max) when there is more than one; CI is the 95% Wilson
interval envelope across seeds. Flagged means score > tau.

### Pooled over the three modalities

#### isp_ad / pooled over LSM_2, LSM_1, ASM, FPR target 0.1

| Setting | FPR | Recall | Point recall | Image AUROC | Pixel AUROC | PRO | Bank MB | ms/image | Setup s |
|---|---|---|---|---|---|---|---|---|---|
| m100 | 0.059 (0.057–0.063)<br>CI 0.041–0.086 | 0.657 (0.604–0.732)<br>CI 0.544–0.782 | 0.506 (0.450–0.608)<br>CI 0.364–0.691 | 0.922 (0.913–0.932) | 0.847 (0.844–0.850) | 0.510 (0.507–0.512) | 1200.00 | 563.3 | 0.0 |
| m10 | 0.057 (0.052–0.060)<br>CI 0.037–0.082 | 0.698 (0.626–0.781)<br>CI 0.567–0.827 | 0.564 (0.483–0.675)<br>CI 0.396–0.752 | 0.937 (0.928–0.945) | 0.849 (0.844–0.854) | 0.523 (0.520–0.525) | 120.00 | 82.7 | 84.4 |
| m1 | 0.067 (0.047–0.088)<br>CI 0.032–0.114 | 0.745 (0.634–0.875)<br>CI 0.574–0.910 | 0.611 (0.458–0.808)<br>CI 0.372–0.869 | 0.944 (0.938–0.949) | 0.838 (0.832–0.840) | 0.529 (0.524–0.532) | 12.00 | 48.4 | 8.9 |
| aso | 0.059 (0.045–0.070)<br>CI 0.031–0.093 | 0.727 (0.649–0.804)<br>CI 0.590–0.847 | 0.575 (0.475–0.700)<br>CI 0.388–0.775 | 0.944 (0.937–0.949) | 0.838 (0.833–0.844) | 0.528 (0.521–0.535) | 11.23 | 48.6 | 8.4 |

Mean over seeds, (min–max) when there is more than one; CI is the 95% Wilson
interval envelope across seeds. Flagged means score > tau.

#### isp_ad / pooled over LSM_2, LSM_1, ASM, FPR target 0.05

| Setting | FPR | Recall | Point recall | Image AUROC | Pixel AUROC | PRO | Bank MB | ms/image | Setup s |
|---|---|---|---|---|---|---|---|---|---|
| m100 | 0.020 (0.013–0.030)<br>CI 0.007–0.047 | 0.479 (0.445–0.513)<br>CI 0.387–0.573 | 0.297 (0.275–0.317)<br>CI 0.203–0.404 | 0.922 (0.913–0.932) | 0.847 (0.844–0.850) | 0.510 (0.507–0.512) | 1200.00 | 563.3 | 0.0 |
| m10 | 0.022 (0.013–0.028)<br>CI 0.007–0.045 | 0.489 (0.472–0.502)<br>CI 0.412–0.562 | 0.311 (0.308–0.317)<br>CI 0.233–0.404 | 0.937 (0.928–0.945) | 0.849 (0.844–0.854) | 0.523 (0.520–0.525) | 120.00 | 82.7 | 84.4 |
| m1 | 0.019 (0.013–0.025)<br>CI 0.007–0.041 | 0.542 (0.502–0.611)<br>CI 0.442–0.668 | 0.353 (0.292–0.450)<br>CI 0.218–0.539 | 0.944 (0.938–0.949) | 0.838 (0.832–0.840) | 0.529 (0.524–0.532) | 12.00 | 48.4 | 8.9 |
| aso | 0.019 (0.013–0.025)<br>CI 0.007–0.041 | 0.547 (0.509–0.619)<br>CI 0.450–0.675 | 0.361 (0.308–0.458)<br>CI 0.233–0.547 | 0.944 (0.937–0.949) | 0.838 (0.833–0.844) | 0.528 (0.521–0.535) | 11.23 | 48.6 | 8.4 |

Mean over seeds, (min–max) when there is more than one; CI is the 95% Wilson
interval envelope across seeds. Flagged means score > tau.

#### isp_ad / pooled over LSM_2, LSM_1, ASM, FPR target 0.02

| Setting | FPR | Recall | Point recall | Image AUROC | Pixel AUROC | PRO | Bank MB | ms/image | Setup s |
|---|---|---|---|---|---|---|---|---|---|
| m100 | 0.009 (0.008–0.012)<br>CI 0.004–0.024 | 0.357 (0.332–0.377)<br>CI 0.278–0.437 | 0.194 (0.175–0.208)<br>CI 0.117–0.289 | 0.922 (0.913–0.932) | 0.847 (0.844–0.850) | 0.510 (0.507–0.512) | 1200.00 | 563.3 | 0.0 |
| m10 | 0.009 (0.008–0.010)<br>CI 0.004–0.022 | 0.386 (0.336–0.419)<br>CI 0.282–0.479 | 0.214 (0.175–0.250)<br>CI 0.117–0.334 | 0.937 (0.928–0.945) | 0.849 (0.844–0.854) | 0.523 (0.520–0.525) | 120.00 | 82.7 | 84.4 |
| m1 | 0.009 (0.003–0.017)<br>CI 0.001–0.030 | 0.401 (0.336–0.453)<br>CI 0.282–0.513 | 0.214 (0.175–0.292)<br>CI 0.117–0.378 | 0.944 (0.938–0.949) | 0.838 (0.832–0.840) | 0.529 (0.524–0.532) | 12.00 | 48.4 | 8.9 |
| aso | 0.009 (0.003–0.018)<br>CI 0.001–0.033 | 0.400 (0.340–0.449)<br>CI 0.285–0.509 | 0.217 (0.175–0.300)<br>CI 0.117–0.387 | 0.944 (0.937–0.949) | 0.838 (0.833–0.844) | 0.528 (0.521–0.535) | 11.23 | 48.6 | 8.4 |

Mean over seeds, (min–max) when there is more than one; CI is the 95% Wilson
interval envelope across seeds. Flagged means score > tau.

### Memory effects

#### isp_ad: memory effects, FPR target 0.1

| Row | Comparison | Δ FPR | Δ Recall | Δ Point recall | Δ Image AUROC | AUROC flat | Moves | Hidden cost | FPR (meets / clearly breaks) |
|---|---|---|---|---|---|---|---|---|---|
| LSM_2 | m10 vs m100 | -0.013 (-0.035 to +0.005) | +0.021 (+0.010 to +0.031) | +0.061 (+0.030 to +0.091) | +0.001 (+0.001 to +0.001) | yes | recall ↑, point recall ↑ | **yes** | 0.058, meets |
| LSM_2 | m1 vs m100 | -0.017 (-0.020 to -0.015) | +0.007 (-0.010 to +0.021) | +0.020 (-0.030 to +0.061) | +0.003 (+0.000 to +0.006) | yes | — | no | 0.055, meets |
| LSM_2 | aso vs m100 | -0.023 (-0.035 to -0.015) | +0.003 (-0.010 to +0.021) | +0.010 (-0.030 to +0.061) | +0.001 (-0.004 to +0.004) | yes | — | no | 0.048, meets |
| LSM_2 | aso vs m1 | -0.007 (-0.015 to +0.000) | -0.003 (-0.010 to +0.000) | -0.010 (-0.030 to +0.000) | -0.002 (-0.004 to +0.000) | yes | — | no | 0.048, meets |
| LSM_1 | m10 vs m100 | +0.008 (+0.000 to +0.025) | +0.095 (+0.042 to +0.126) | +0.101 (+0.022 to +0.152) | +0.039 (+0.034 to +0.048) | no | — | no | 0.063, meets |
| LSM_1 | m1 vs m100 | +0.028 (-0.015 to +0.065) | +0.137 (+0.063 to +0.179) | +0.138 (+0.022 to +0.217) | +0.047 (+0.034 to +0.070) | no | recall ↑ | no | 0.083, meets |
| LSM_1 | aso vs m100 | +0.022 (-0.015 to +0.060) | +0.151 (+0.084 to +0.189) | +0.138 (+0.043 to +0.217) | +0.051 (+0.039 to +0.075) | no | recall ↑ | no | 0.077, meets |
| LSM_1 | aso vs m1 | -0.007 (-0.015 to +0.000) | +0.014 (+0.011 to +0.021) | +0.000 (-0.022 to +0.022) | +0.004 (+0.002 to +0.005) | yes | — | no | 0.077, meets |
| ASM | m10 vs m100 | -0.002 (-0.005 to +0.005) | -0.000 (-0.014 to +0.014) | +0.008 (-0.024 to +0.024) | +0.006 (+0.004 to +0.007) | yes | — | no | 0.048, meets |
| ASM | m1 vs m100 | +0.013 (+0.000 to +0.030) | +0.131 (+0.041 to +0.257) | +0.138 (+0.000 to +0.293) | +0.015 (+0.012 to +0.020) | no | — | no | 0.063, meets |
| ASM | aso vs m100 | +0.002 (-0.005 to +0.010) | +0.054 (-0.014 to +0.108) | +0.041 (-0.024 to +0.122) | +0.013 (+0.008 to +0.019) | no | — | no | 0.052, meets |
| ASM | aso vs m1 | -0.012 (-0.035 to +0.000) | -0.077 (-0.270 to +0.027) | -0.098 (-0.317 to +0.024) | -0.002 (-0.004 to -0.000) | yes | — | no | 0.052, meets |
| pooled | m10 vs m100 | -0.002 (-0.005 to +0.003) | +0.042 (+0.023 to +0.053) | +0.058 (+0.025 to +0.083) | +0.015 (+0.014 to +0.018) | no | — | no | 0.057, meets |
| pooled | m1 vs m100 | +0.008 (-0.010 to +0.025) | +0.088 (+0.030 to +0.143) | +0.106 (+0.000 to +0.200) | +0.022 (+0.017 to +0.031) | no | — | no | 0.067, meets |
| pooled | aso vs m100 | +0.000 (-0.012 to +0.007) | +0.070 (+0.045 to +0.094) | +0.069 (+0.017 to +0.100) | +0.022 (+0.016 to +0.033) | no | — | no | 0.059, meets |
| pooled | aso vs m1 | -0.008 (-0.018 to -0.002) | -0.018 (-0.072 to +0.015) | -0.036 (-0.108 to +0.017) | +0.000 (-0.001 to +0.002) | yes | — | no | 0.059, meets |

Δ = setting − reference per seed (paired), mean (min to max). A metric moves when the
two settings' per-seed ranges do not overlap; touching ranges overlap. AUROC is flat
when |mean Δ| ≤ 0.01. Hidden cost = flat AUROC while FPR, recall or point recall
moves. Anything not marked as moving is not resolved. FPR column: the setting's mean
FPR and whether it meets the target or clearly breaks it (protocol, A3.4).

#### isp_ad: memory effects, FPR target 0.05

| Row | Comparison | Δ FPR | Δ Recall | Δ Point recall | Δ Image AUROC | AUROC flat | Moves | Hidden cost | FPR (meets / clearly breaks) |
|---|---|---|---|---|---|---|---|---|---|
| LSM_2 | m10 vs m100 | +0.012 (+0.000 to +0.030) | +0.021 (+0.000 to +0.031) | +0.061 (+0.000 to +0.091) | +0.001 (+0.001 to +0.001) | yes | — | no | 0.032, meets |
| LSM_2 | m1 vs m100 | +0.002 (-0.020 to +0.030) | +0.038 (+0.010 to +0.073) | +0.111 (+0.030 to +0.212) | +0.003 (+0.000 to +0.006) | yes | recall ↑, point recall ↑ | **yes** | 0.022, meets |
| LSM_2 | aso vs m100 | +0.002 (-0.020 to +0.030) | +0.038 (+0.010 to +0.073) | +0.111 (+0.030 to +0.212) | +0.001 (-0.004 to +0.004) | yes | recall ↑, point recall ↑ | **yes** | 0.022, meets |
| LSM_2 | aso vs m1 | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | -0.002 (-0.004 to +0.000) | yes | — | no | 0.022, meets |
| LSM_1 | m10 vs m100 | -0.005 (-0.025 to +0.010) | +0.021 (-0.042 to +0.063) | +0.000 (-0.043 to +0.043) | +0.039 (+0.034 to +0.048) | no | — | no | 0.015, meets |
| LSM_1 | m1 vs m100 | -0.005 (-0.040 to +0.015) | +0.133 (-0.053 to +0.337) | +0.051 (-0.130 to +0.174) | +0.047 (+0.034 to +0.070) | no | — | no | 0.015, meets |
| LSM_1 | aso vs m100 | -0.005 (-0.040 to +0.015) | +0.133 (-0.053 to +0.337) | +0.051 (-0.130 to +0.174) | +0.051 (+0.039 to +0.075) | no | — | no | 0.015, meets |
| LSM_1 | aso vs m1 | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.004 (+0.002 to +0.005) | yes | — | no | 0.015, meets |
| ASM | m10 vs m100 | -0.000 (-0.005 to +0.005) | -0.018 (-0.041 to +0.014) | -0.008 (-0.024 to +0.024) | +0.006 (+0.004 to +0.007) | yes | — | no | 0.020, meets |
| ASM | m1 vs m100 | +0.000 (-0.005 to +0.010) | +0.005 (-0.041 to +0.068) | +0.016 (-0.024 to +0.073) | +0.015 (+0.012 to +0.020) | no | — | no | 0.020, meets |
| ASM | aso vs m100 | +0.000 (-0.005 to +0.010) | +0.023 (-0.041 to +0.095) | +0.041 (-0.024 to +0.098) | +0.013 (+0.008 to +0.019) | no | — | no | 0.020, meets |
| ASM | aso vs m1 | +0.000 (+0.000 to +0.000) | +0.018 (+0.000 to +0.027) | +0.024 (+0.000 to +0.049) | -0.002 (-0.004 to -0.000) | yes | — | no | 0.020, meets |
| pooled | m10 vs m100 | +0.002 (-0.005 to +0.012) | +0.010 (-0.011 to +0.026) | +0.014 (+0.000 to +0.033) | +0.015 (+0.014 to +0.018) | no | — | no | 0.022, meets |
| pooled | m1 vs m100 | -0.001 (-0.012 to +0.012) | +0.063 (-0.011 to +0.166) | +0.056 (-0.025 to +0.150) | +0.022 (+0.017 to +0.031) | no | — | no | 0.019, meets |
| pooled | aso vs m100 | -0.001 (-0.012 to +0.012) | +0.068 (-0.004 to +0.174) | +0.064 (-0.008 to +0.158) | +0.022 (+0.016 to +0.033) | no | — | no | 0.019, meets |
| pooled | aso vs m1 | +0.000 (+0.000 to +0.000) | +0.005 (+0.000 to +0.008) | +0.008 (+0.000 to +0.017) | +0.000 (-0.001 to +0.002) | yes | — | no | 0.019, meets |

Δ = setting − reference per seed (paired), mean (min to max). A metric moves when the
two settings' per-seed ranges do not overlap; touching ranges overlap. AUROC is flat
when |mean Δ| ≤ 0.01. Hidden cost = flat AUROC while FPR, recall or point recall
moves. Anything not marked as moving is not resolved. FPR column: the setting's mean
FPR and whether it meets the target or clearly breaks it (protocol, A3.4).

#### isp_ad: memory effects, FPR target 0.02

| Row | Comparison | Δ FPR | Δ Recall | Δ Point recall | Δ Image AUROC | AUROC flat | Moves | Hidden cost | FPR (meets / clearly breaks) |
|---|---|---|---|---|---|---|---|---|---|
| LSM_2 | m10 vs m100 | -0.002 (-0.010 to +0.005) | +0.010 (+0.000 to +0.031) | +0.030 (+0.000 to +0.091) | +0.001 (+0.001 to +0.001) | yes | — | no | 0.010, meets |
| LSM_2 | m1 vs m100 | +0.000 (-0.015 to +0.030) | +0.010 (-0.062 to +0.104) | +0.030 (-0.182 to +0.303) | +0.003 (+0.000 to +0.006) | yes | — | no | 0.012, meets |
| LSM_2 | aso vs m100 | +0.000 (-0.015 to +0.030) | +0.010 (-0.062 to +0.104) | +0.030 (-0.182 to +0.303) | +0.001 (-0.004 to +0.004) | yes | — | no | 0.012, meets |
| LSM_2 | aso vs m1 | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | -0.002 (-0.004 to +0.000) | yes | — | no | 0.012, meets |
| LSM_1 | m10 vs m100 | +0.000 (+0.000 to +0.000) | +0.060 (+0.000 to +0.105) | +0.022 (+0.000 to +0.043) | +0.039 (+0.034 to +0.048) | no | — | no | 0.005, meets |
| LSM_1 | m1 vs m100 | +0.000 (+0.000 to +0.000) | +0.095 (+0.000 to +0.200) | +0.014 (+0.000 to +0.043) | +0.047 (+0.034 to +0.070) | no | — | no | 0.005, meets |
| LSM_1 | aso vs m100 | +0.000 (+0.000 to +0.000) | +0.091 (+0.000 to +0.189) | +0.014 (+0.000 to +0.043) | +0.051 (+0.039 to +0.075) | no | — | no | 0.005, meets |
| LSM_1 | aso vs m1 | +0.000 (+0.000 to +0.000) | -0.004 (-0.011 to +0.000) | +0.000 (+0.000 to +0.000) | +0.004 (+0.002 to +0.005) | yes | — | no | 0.005, meets |
| ASM | m10 vs m100 | +0.000 (+0.000 to +0.000) | +0.014 (+0.014 to +0.014) | +0.008 (+0.000 to +0.024) | +0.006 (+0.004 to +0.007) | yes | — | no | 0.012, meets |
| ASM | m1 vs m100 | -0.002 (-0.005 to +0.000) | +0.023 (+0.014 to +0.027) | +0.016 (+0.000 to +0.024) | +0.015 (+0.012 to +0.020) | no | — | no | 0.010, meets |
| ASM | aso vs m100 | +0.000 (+0.000 to +0.000) | +0.023 (+0.014 to +0.041) | +0.024 (+0.024 to +0.024) | +0.013 (+0.008 to +0.019) | no | — | no | 0.012, meets |
| ASM | aso vs m1 | +0.002 (+0.000 to +0.005) | +0.000 (-0.014 to +0.014) | +0.008 (+0.000 to +0.024) | -0.002 (-0.004 to -0.000) | yes | — | no | 0.012, meets |
| pooled | m10 vs m100 | -0.001 (-0.003 to +0.002) | +0.029 (+0.004 to +0.042) | +0.019 (+0.000 to +0.042) | +0.015 (+0.014 to +0.018) | no | — | no | 0.009, meets |
| pooled | m1 vs m100 | -0.001 (-0.005 to +0.008) | +0.044 (+0.004 to +0.075) | +0.019 (-0.025 to +0.083) | +0.022 (+0.017 to +0.031) | no | — | no | 0.009, meets |
| pooled | aso vs m100 | +0.000 (-0.005 to +0.010) | +0.043 (+0.008 to +0.072) | +0.022 (-0.025 to +0.092) | +0.022 (+0.016 to +0.033) | no | — | no | 0.009, meets |
| pooled | aso vs m1 | +0.001 (+0.000 to +0.002) | -0.001 (-0.004 to +0.004) | +0.003 (+0.000 to +0.008) | +0.000 (-0.001 to +0.002) | yes | — | no | 0.009, meets |

Δ = setting − reference per seed (paired), mean (min to max). A metric moves when the
two settings' per-seed ranges do not overlap; touching ranges overlap. AUROC is flat
when |mean Δ| ≤ 0.01. Hidden cost = flat AUROC while FPR, recall or point recall
moves. Anything not marked as moving is not resolved. FPR column: the setting's mean
FPR and whether it meets the target or clearly breaks it (protocol, A3.4).

### Readings

1. **The FPR promise holds everywhere.** Every one of the 36 per-modality rows and 12 pooled rows meets its target (mean FPR ≤ α), and none clearly breaks it. The highest per-seed FPR is 0.110 at α = 0.10 (LSM_1 m1, range 0.065–0.110), 0.065 at α = 0.05 (LSM_2 m10, 0.010–0.065) and 0.035 at α = 0.02 (LSM_2 m1 and aso, 0.000–0.035). Single seeds above α are allowed: the guarantee is over repeated calibration draws, and each per-seed FPR is an estimate on 200 normals. **No FPR moves** under the reading rule for any setting at any target; pooled mean FPR stays within 0.057–0.067 at α = 0.10, 0.019–0.022 at 0.05 and 0.009 at 0.02.
2. **Hidden-cost rows: three, and all three are gains.** AUROC is flat while recall and point recall move in LSM_2 m10 vs m100 at α = 0.10 (Δ recall +0.021, Δ point recall +0.061, Δ AUROC +0.001), and in LSM_2 m1 vs m100 and aso vs m100 at α = 0.05 (Δ recall +0.038, Δ point recall +0.111, Δ AUROC +0.003 and +0.001). In every one the smaller bank catches **more** defects at the same FPR target. The pre-registered flag does not look at direction, so these rows are marked as written; they show AUROC hiding a change at the operating point, but the change is not a cost. None at α = 0.02.
3. **Recall against memory: never a resolved loss.**
   - **LSM_2:** m100 recall is 0.944 / 0.875 / 0.854 at the three targets; the moves are the gains in reading 2; the other rows are not resolved.
   - **LSM_1:** at α = 0.10, recall rises from 0.519 (m100) to 0.614 (m10), 0.656 (m1) and 0.670 (aso); the reading rule flags m1 (+0.137) and aso (+0.151) as moves, with AUROC rising too (+0.047 and +0.051, not flat). m10 is not resolved (its range touches m100's at 0.568). At α = 0.05 and 0.02 nothing is resolved.
   - **ASM:** nothing moves at any target. Recall spreads widely over seeds (m100 at α = 0.10: 0.203–0.689; m1: 0.243–0.946), so even the m1 mean of 0.590 against 0.459 is not resolved.
   - **Pooled:** nothing moves. Mean recall at α = 0.10 is 0.657 (m100), 0.698 (m10), 0.745 (m1), 0.727 (aso), with overlapping ranges.
   - **Point recall** moves only in the LSM_2 hidden-cost rows (gains).
4. **ASO against m1: indistinguishable, as A3.3's nesting predicted.** No metric moves and AUROC is flat on every aso vs m1 row (|mean Δ| ≤ 0.004). At α = 0.05 and 0.02 the two give the same FPR on every seed in LSM_2 and LSM_1 (Δ +0.000 to +0.000), and at α = 0.05 the same recall too.
5. **Costs: a 100-fold smaller bank at no resolved loss.** Pooled, m10 cuts the bank from 1,200 to 120 MB and the time per image from 563.3 to 82.7 ms (84.4 s of greedy setup); m1 and aso are 12.00 and 11.23 MB at 48.4 and 48.6 ms (8.9 and 8.4 s of setup). Against that, no FPR, recall or point recall loss is resolved at any target, and pooled image AUROC is higher for every smaller bank (Δ +0.015 to +0.022, not flat; per modality it is flat on LSM_2 and for ASM m10, and rises on LSM_1 (+0.039 to +0.051) and for ASM m1 and aso (+0.015, +0.013)). Pixel AUROC on ASM is the one metric that falls as memory shrinks (0.710 for m100, 0.677–0.679 for m1 and aso; outside the reading rule, which covers image-level metrics).
6. **LSM_2 is saturated in AUROC.** m100 image AUROC is 0.986 (0.983–0.990) and every setting stays within 0.986–0.989, so AUROC is flat on every LSM_2 row. That is exactly why all three hidden-cost rows are LSM_2: with no room left in AUROC, the operating point is the only place a memory effect can show, and it does show there (point recall, still at 0.838 for m100 at α = 0.10, has room).
7. **Near-duplicate check: no sign of leakage.** No ISP-AD image is a byte or pixel copy of a support image (no nearest-support distance of 0), and calibration and evaluation normals are as close to support as each other in every modality and seed, so evaluation normals are not special near-copies. LSM_1 images are close to each other in every role, defects included, so pixel distance cannot explain A3.2's AUROC gap (`artifacts/checks/a34_near_duplicates_isp_ad.md`).

Figures are P4.2's (Pratyush), drawn from the saved tables under `artifacts/results/isp_ad/`.

## Review zone: errors caught against items reviewed (A4.2)

**Question.** A band around τ sends borderline images to a person: `good` at or below `tau_low`, `defect` above `tau_high`, `review` in between. How many of the two-way rule's errors does it catch, against how many items it sends for review, and what FPR and miss rate remain? Deng mentions human review but does not study it.

**How it is run.**
- `argus review-zone --dataset <d> --category <c>` for all five categories writes 624 band files from `calib` rows only (MVTec AD: 24 runs × α {0.1, 0.05} × r {1, 1.5, 2, 3}; ISP-AD: 36 runs × α {0.1, 0.05, 0.02} × 4); then `argus review-study --dataset mvtec_ad` and `--dataset isp_ad`.
- **The rule** (protocol, "Review zone (A4.1)"): `tau_low` = the Wilks threshold at r·α, `tau_high = 2τ − tau_low`; r = 1 is the two-way rule.
- **Aggregation** (protocol, "A4.2's analysis", committed before any band outcome existed: `73d40a8`, 2026-12-01 02:02 IST): every run's band file is loaded before its evaluation rows are read; rates are the mean (min–max) over seeds with the Wilson envelope; misses and false alarms caught are over the seeds that had such an error; pooled rows sum counts over categories per seed; G1 compares remaining FPR with α, G2 the normals not auto-accepted with r·α.

### Tables (α = 0.1 and 0.05)

ISP-AD's per-modality tables, α = 0.02, and every per-seed row are in `artifacts/results/review_zone/{mvtec_ad,isp_ad}/review_zone_alpha*.{md,csv}`; the full effects tables are in `review_zone_effects_alpha*.{md,csv}`.

#### mvtec_ad / hazelnut, FPR target 0.1

| Setting | r | Normals reviewed | Defects reviewed | Misses caught (seeds) | False alarms caught (seeds) | Remaining FPR | Remaining miss rate | G1 | G2 |
|---|---|---|---|---|---|---|---|---|---|
| m100 | 1 | 0.000<br>CI 0.000–0.028 | 0.000<br>CI 0.000–0.052 | 0.000, 1 seed | 0.000, 3 seeds | 0.038 (0.008–0.053)<br>CI 0.001–0.106 | 0.005 (0.000–0.014)<br>CI 0.000–0.077 | meets | meets |
| m100 | 1.5 | 0.036 (0.031–0.038)<br>CI 0.012–0.086 | 0.010 (0.000–0.029)<br>CI 0.000–0.098 | 1.000, 1 seed | 0.571 (0.286–1.000), 3 seeds | 0.023 (0.000–0.038)<br>CI 0.000–0.086 | 0.000<br>CI 0.000–0.052 | meets | meets |
| m100 | 2 | 0.094 (0.069–0.137)<br>CI 0.037–0.207 | 0.033 (0.000–0.086)<br>CI 0.000–0.175 | 1.000, 1 seed | 0.714 (0.571–1.000), 3 seeds | 0.015 (0.000–0.023)<br>CI 0.000–0.065 | 0.000<br>CI 0.000–0.052 | meets | meets |
| m100 | 3 | 0.165 (0.122–0.237)<br>CI 0.077–0.316 | 0.081 (0.014–0.200)<br>CI 0.003–0.308 | 1.000, 1 seed | 0.857 (0.571–1.000), 3 seeds | 0.008 (0.000–0.023)<br>CI 0.000–0.065 | 0.000<br>CI 0.000–0.052 | meets | meets |
| m10 | 1 | 0.000<br>CI 0.000–0.028 | 0.000<br>CI 0.000–0.052 | 0.000, 1 seed | 0.000, 3 seeds | 0.028 (0.008–0.046)<br>CI 0.001–0.096 | 0.010 (0.000–0.029)<br>CI 0.000–0.098 | meets | meets |
| m10 | 1.5 | 0.051 (0.038–0.061)<br>CI 0.016–0.116 | 0.029 (0.000–0.057)<br>CI 0.000–0.138 | 1.000, 1 seed | 0.611 (0.333–1.000), 3 seeds | 0.015 (0.000–0.031)<br>CI 0.000–0.076 | 0.000<br>CI 0.000–0.052 | meets | meets |
| m10 | 2 | 0.089 (0.084–0.092)<br>CI 0.048–0.153 | 0.048 (0.014–0.100)<br>CI 0.003–0.192 | 1.000, 1 seed | 0.750 (0.500–1.000), 3 seeds | 0.010 (0.000–0.023)<br>CI 0.000–0.065 | 0.000<br>CI 0.000–0.052 | meets | meets |
| m10 | 3 | 0.186 (0.145–0.237)<br>CI 0.095–0.316 | 0.105 (0.043–0.214)<br>CI 0.015–0.324 | 1.000, 1 seed | 0.944 (0.833–1.000), 3 seeds | 0.003 (0.000–0.008)<br>CI 0.000–0.042 | 0.000<br>CI 0.000–0.052 | meets | meets |
| m1 | 1 | 0.000<br>CI 0.000–0.028 | 0.000<br>CI 0.000–0.052 | n/a (0 seeds) | 0.000, 3 seeds | 0.028 (0.015–0.038)<br>CI 0.004–0.086 | 0.000<br>CI 0.000–0.052 | meets | meets |
| m1 | 1.5 | 0.056 (0.046–0.061)<br>CI 0.021–0.116 | 0.014<br>CI 0.003–0.077 | n/a (0 seeds) | 0.467 (0.400–0.500), 3 seeds | 0.015 (0.008–0.023)<br>CI 0.001–0.065 | 0.000<br>CI 0.000–0.052 | meets | meets |
| m1 | 2 | 0.115 (0.092–0.130)<br>CI 0.053–0.198 | 0.043 (0.029–0.071)<br>CI 0.008–0.157 | n/a (0 seeds) | 0.783 (0.600–1.000), 3 seeds | 0.008 (0.000–0.015)<br>CI 0.000–0.054 | 0.000<br>CI 0.000–0.052 | meets | meets |
| m1 | 3 | 0.183 (0.145–0.237)<br>CI 0.095–0.316 | 0.071 (0.029–0.100)<br>CI 0.008–0.192 | n/a (0 seeds) | 0.933 (0.800–1.000), 3 seeds | 0.003 (0.000–0.008)<br>CI 0.000–0.042 | 0.000<br>CI 0.000–0.052 | meets | meets |
| aso | 1 | 0.000<br>CI 0.000–0.028 | 0.000<br>CI 0.000–0.052 | 0.000, 2 seeds | 0.000, 2 seeds | 0.025 (0.000–0.053)<br>CI 0.000–0.106 | 0.010 (0.000–0.014)<br>CI 0.000–0.077 | meets | meets |
| aso | 1.5 | 0.094 (0.084–0.099)<br>CI 0.048–0.162 | 0.029 (0.014–0.057)<br>CI 0.003–0.138 | 1.000, 2 seeds | 0.667 (0.333–1.000), 2 seeds | 0.005 (0.000–0.015)<br>CI 0.000–0.054 | 0.000<br>CI 0.000–0.052 | meets | meets |
| aso | 2 | 0.122 (0.107–0.130)<br>CI 0.065–0.198 | 0.062 (0.014–0.100)<br>CI 0.003–0.192 | 1.000, 2 seeds | 0.833 (0.667–1.000), 2 seeds | 0.003 (0.000–0.008)<br>CI 0.000–0.042 | 0.000<br>CI 0.000–0.052 | meets | meets |
| aso | 3 | 0.183 (0.160–0.198)<br>CI 0.107–0.275 | 0.081 (0.043–0.100)<br>CI 0.015–0.192 | 1.000, 2 seeds | 1.000, 2 seeds | 0.000<br>CI 0.000–0.028 | 0.000<br>CI 0.000–0.052 | meets | meets |

Defect share of the evaluation rows: 0.348. Mean over seeds, (min–max); CI is the
95% Wilson envelope. Error rates (misses and false alarms caught) are over the seeds that
had such an error at τ. G1: remaining FPR against α; G2: normals not auto-accepted
against r·α. r = 1 is the two-way rule; r = 2 is the demo's band (`demo_ratio`, fixed in
A4.1, not chosen from these results).

#### mvtec_ad / screw, FPR target 0.1

| Setting | r | Normals reviewed | Defects reviewed | Misses caught (seeds) | False alarms caught (seeds) | Remaining FPR | Remaining miss rate | G1 | G2 |
|---|---|---|---|---|---|---|---|---|---|
| m100 | 1 | 0.000<br>CI 0.000–0.037 | 0.000<br>CI 0.000–0.031 | 0.000, 3 seeds | 0.000, 3 seeds | 0.050<br>CI 0.021–0.111 | 0.162 (0.109–0.235)<br>CI 0.065–0.319 | meets | meets |
| m100 | 1.5 | 0.020 (0.010–0.030)<br>CI 0.002–0.084 | 0.157 (0.109–0.202)<br>CI 0.065–0.283 | 0.365 (0.353–0.385), 3 seeds | 0.200 (0.000–0.400), 3 seeds | 0.040 (0.030–0.050)<br>CI 0.010–0.111 | 0.104 (0.067–0.151)<br>CI 0.034–0.226 | meets | meets |
| m100 | 2 | 0.056 (0.040–0.069)<br>CI 0.016–0.136 | 0.269 (0.210–0.387)<br>CI 0.147–0.476 | 0.632 (0.529–0.750), 3 seeds | 0.200 (0.000–0.400), 3 seeds | 0.040 (0.030–0.050)<br>CI 0.010–0.111 | 0.056 (0.042–0.067)<br>CI 0.018–0.127 | meets | meets |
| m100 | 3 | 0.201 (0.158–0.267)<br>CI 0.100–0.361 | 0.426 (0.370–0.487)<br>CI 0.288–0.576 | 0.919 (0.893–0.941), 3 seeds | 0.467 (0.200–0.800), 3 seeds | 0.026 (0.010–0.040)<br>CI 0.002–0.097 | 0.014 (0.008–0.025)<br>CI 0.001–0.072 | meets | meets |
| m10 | 1 | 0.000<br>CI 0.000–0.037 | 0.000<br>CI 0.000–0.031 | 0.000, 3 seeds | 0.000, 3 seeds | 0.043 (0.030–0.059)<br>CI 0.010–0.124 | 0.258 (0.252–0.269)<br>CI 0.183–0.355 | meets | meets |
| m10 | 1.5 | 0.063 (0.059–0.069)<br>CI 0.028–0.136 | 0.319 (0.294–0.353)<br>CI 0.220–0.442 | 0.673 (0.633–0.719), 3 seeds | 0.222 (0.000–0.333), 3 seeds | 0.033 (0.020–0.040)<br>CI 0.005–0.097 | 0.084 (0.076–0.092)<br>CI 0.040–0.158 | meets | meets |
| m10 | 2 | 0.096 (0.079–0.119)<br>CI 0.041–0.196 | 0.415 (0.395–0.437)<br>CI 0.312–0.527 | 0.803 (0.767–0.844), 3 seeds | 0.278 (0.000–0.500), 3 seeds | 0.030 (0.020–0.040)<br>CI 0.005–0.097 | 0.050 (0.042–0.059)<br>CI 0.018–0.116 | meets | meets |
| m10 | 3 | 0.208 (0.198–0.228)<br>CI 0.132–0.319 | 0.535 (0.496–0.571)<br>CI 0.408–0.657 | 0.913 (0.900–0.933), 3 seeds | 0.472 (0.250–0.667), 3 seeds | 0.023 (0.010–0.030)<br>CI 0.002–0.084 | 0.022 (0.017–0.025)<br>CI 0.005–0.072 | meets | meets |
| m1 | 1 | 0.000<br>CI 0.000–0.037 | 0.000<br>CI 0.000–0.031 | 0.000, 3 seeds | 0.000, 3 seeds | 0.040 (0.030–0.050)<br>CI 0.010–0.111 | 0.403 (0.311–0.496)<br>CI 0.235–0.584 | meets | meets |
| m1 | 1.5 | 0.056 (0.050–0.069)<br>CI 0.021–0.136 | 0.221 (0.109–0.303)<br>CI 0.065–0.390 | 0.293 (0.189–0.356), 3 seeds | 0.456 (0.200–0.667), 3 seeds | 0.023 (0.010–0.040)<br>CI 0.002–0.097 | 0.280 (0.252–0.319)<br>CI 0.183–0.408 | meets | meets |
| m1 | 2 | 0.145 (0.129–0.158)<br>CI 0.077–0.242 | 0.459 (0.361–0.546)<br>CI 0.281–0.633 | 0.610 (0.542–0.667), 3 seeds | 0.633 (0.400–1.000), 3 seeds | 0.017 (0.000–0.030)<br>CI 0.000–0.084 | 0.160 (0.118–0.227)<br>CI 0.071–0.310 | meets | meets |
| m1 | 3 | 0.244 (0.208–0.297)<br>CI 0.140–0.392 | 0.527 (0.412–0.588)<br>CI 0.327–0.673 | 0.719 (0.678–0.750), 3 seeds | 0.717 (0.400–1.000), 3 seeds | 0.013 (0.000–0.030)<br>CI 0.000–0.084 | 0.115 (0.084–0.160)<br>CI 0.046–0.236 | meets | meets |
| aso | 1 | 0.000<br>CI 0.000–0.037 | 0.000<br>CI 0.000–0.031 | 0.000, 3 seeds | 0.000, 3 seeds | 0.046 (0.020–0.059)<br>CI 0.005–0.124 | 0.300 (0.244–0.345)<br>CI 0.175–0.434 | meets | meets |
| aso | 1.5 | 0.096 (0.069–0.149)<br>CI 0.034–0.231 | 0.216 (0.202–0.227)<br>CI 0.139–0.310 | 0.304 (0.244–0.345), 3 seeds | 0.500, 3 seeds | 0.023 (0.010–0.030)<br>CI 0.002–0.084 | 0.210 (0.160–0.261)<br>CI 0.105–0.346 | meets | meets |
| aso | 2 | 0.129 (0.089–0.198)<br>CI 0.048–0.286 | 0.347 (0.328–0.361)<br>CI 0.250–0.451 | 0.553 (0.432–0.690), 3 seeds | 0.667 (0.500–1.000), 3 seeds | 0.020 (0.000–0.030)<br>CI 0.000–0.084 | 0.137 (0.076–0.176)<br>CI 0.040–0.255 | meets | meets |
| aso | 3 | 0.238 (0.168–0.317)<br>CI 0.108–0.413 | 0.465 (0.429–0.487)<br>CI 0.343–0.576 | 0.760 (0.676–0.897), 3 seeds | 0.722 (0.500–1.000), 3 seeds | 0.017 (0.000–0.030)<br>CI 0.000–0.084 | 0.076 (0.025–0.101)<br>CI 0.009–0.168 | meets | meets |

Defect share of the evaluation rows: 0.541. Mean over seeds, (min–max); CI is the
95% Wilson envelope. Error rates (misses and false alarms caught) are over the seeds that
had such an error at τ. G1: remaining FPR against α; G2: normals not auto-accepted
against r·α. r = 1 is the two-way rule; r = 2 is the demo's band (`demo_ratio`, fixed in
A4.1, not chosen from these results).

#### isp_ad / pooled, FPR target 0.1

| Setting | r | Normals reviewed | Defects reviewed | Misses caught (seeds) | False alarms caught (seeds) | Point misses caught (seeds) | Remaining FPR | Remaining miss rate | G1 | G2 |
|---|---|---|---|---|---|---|---|---|---|---|
| m100 | 1 | 0.000<br>CI 0.000–0.006 | 0.000<br>CI 0.000–0.014 | 0.000, 3 seeds | 0.000, 3 seeds | 0.000, 3 seeds | 0.059 (0.057–0.063)<br>CI 0.041–0.086 | 0.343 (0.268–0.396)<br>CI 0.218–0.456 | meets | meets |
| m100 | 1.5 | 0.072 (0.063–0.077)<br>CI 0.046–0.101 | 0.197 (0.155–0.234)<br>CI 0.116–0.289 | 0.308 (0.238–0.366), 3 seeds | 0.463 (0.412–0.529), 3 seeds | 0.305 (0.200–0.383), 3 seeds | 0.032 (0.027–0.035)<br>CI 0.016–0.053 | 0.240 (0.170–0.302)<br>CI 0.129–0.360 | meets | meets |
| m100 | 2 | 0.131 (0.103–0.150)<br>CI 0.081–0.181 | 0.307 (0.294–0.321)<br>CI 0.243–0.379 | 0.511 (0.474–0.563), 3 seeds | 0.566 (0.500–0.618), 3 seeds | 0.497 (0.455–0.574), 3 seeds | 0.026 (0.022–0.028)<br>CI 0.013–0.045 | 0.170 (0.117–0.200)<br>CI 0.084–0.252 | meets | meets |
| m100 | 3 | 0.236 (0.198–0.265)<br>CI 0.168–0.302 | 0.467 (0.445–0.487)<br>CI 0.387–0.547 | 0.728 (0.718–0.733), 3 seeds | 0.735 (0.676–0.765), 3 seeds | 0.721 (0.692–0.745), 3 seeds | 0.016 (0.013–0.018)<br>CI 0.007–0.033 | 0.093 (0.075–0.106)<br>CI 0.049–0.148 | meets | meets |
| m10 | 1 | 0.000<br>CI 0.000–0.006 | 0.000<br>CI 0.000–0.014 | 0.000, 3 seeds | 0.000, 3 seeds | 0.000, 3 seeds | 0.057 (0.052–0.060)<br>CI 0.037–0.082 | 0.302 (0.219–0.374)<br>CI 0.173–0.433 | meets | meets |
| m10 | 1.5 | 0.061 (0.047–0.070)<br>CI 0.032–0.093 | 0.209 (0.136–0.298)<br>CI 0.100–0.356 | 0.384 (0.273–0.518), 3 seeds | 0.377 (0.258–0.457), 3 seeds | 0.364 (0.242–0.464), 3 seeds | 0.035 (0.032–0.038)<br>CI 0.020–0.057 | 0.187 (0.140–0.272)<br>CI 0.103–0.328 | meets | meets |
| m10 | 2 | 0.122 (0.115–0.127)<br>CI 0.092–0.156 | 0.333 (0.302–0.374)<br>CI 0.250–0.433 | 0.587 (0.552–0.606), 3 seeds | 0.546 (0.484–0.600), 3 seeds | 0.586 (0.571–0.597), 3 seeds | 0.026 (0.023–0.027)<br>CI 0.014–0.043 | 0.123 (0.098–0.147)<br>CI 0.068–0.195 | meets | meets |
| m10 | 3 | 0.232 (0.210–0.245)<br>CI 0.179–0.281 | 0.443 (0.411–0.464)<br>CI 0.354–0.524 | 0.756 (0.690–0.818), 3 seeds | 0.734 (0.710–0.750), 3 seeds | 0.741 (0.714–0.790), 3 seeds | 0.015<br>CI 0.008–0.028 | 0.070 (0.068–0.075)<br>CI 0.043–0.114 | meets | meets |
| m1 | 1 | 0.000<br>CI 0.000–0.006 | 0.000<br>CI 0.000–0.014 | 0.000, 3 seeds | 0.000, 3 seeds | 0.000, 3 seeds | 0.067 (0.047–0.088)<br>CI 0.032–0.114 | 0.255 (0.125–0.366)<br>CI 0.090–0.426 | meets | meets |
| m1 | 1.5 | 0.064 (0.060–0.067)<br>CI 0.044–0.090 | 0.185 (0.079–0.287)<br>CI 0.052–0.344 | 0.389 (0.273–0.526), 3 seeds | 0.481 (0.340–0.679), 3 seeds | 0.303 (0.174–0.446), 3 seeds | 0.037 (0.015–0.058)<br>CI 0.008–0.080 | 0.146 (0.091–0.174)<br>CI 0.062–0.224 | meets | meets |
| m1 | 2 | 0.121 (0.107–0.142)<br>CI 0.084–0.172 | 0.279 (0.166–0.389)<br>CI 0.126–0.449 | 0.534 (0.364–0.732), 3 seeds | 0.663 (0.600–0.786), 3 seeds | 0.452 (0.261–0.692), 3 seeds | 0.024 (0.010–0.035)<br>CI 0.005–0.053 | 0.104 (0.079–0.136)<br>CI 0.052–0.182 | meets | meets |
| m1 | 3 | 0.219 (0.203–0.243)<br>CI 0.173–0.279 | 0.372 (0.257–0.472)<br>CI 0.208–0.532 | 0.692 (0.545–0.845), 3 seeds | 0.802 (0.774–0.857), 3 seeds | 0.617 (0.435–0.800), 3 seeds | 0.014 (0.007–0.020)<br>CI 0.003–0.035 | 0.067 (0.057–0.087)<br>CI 0.035–0.127 | meets | meets |
| aso | 1 | 0.000<br>CI 0.000–0.006 | 0.000<br>CI 0.000–0.014 | 0.000, 3 seeds | 0.000, 3 seeds | 0.000, 3 seeds | 0.059 (0.045–0.070)<br>CI 0.031–0.093 | 0.273 (0.196–0.351)<br>CI 0.153–0.410 | meets | meets |
| aso | 1.5 | 0.081 (0.067–0.093)<br>CI 0.049–0.119 | 0.245 (0.211–0.268)<br>CI 0.166–0.324 | 0.454 (0.389–0.500), 3 seeds | 0.537 (0.432–0.704), 3 seeds | 0.406 (0.333–0.472), 3 seeds | 0.028 (0.013–0.037)<br>CI 0.007–0.055 | 0.150 (0.098–0.185)<br>CI 0.068–0.236 | meets | meets |
| aso | 2 | 0.131 (0.103–0.162)<br>CI 0.081–0.193 | 0.331 (0.298–0.385)<br>CI 0.246–0.445 | 0.629 (0.569–0.720), 3 seeds | 0.661 (0.514–0.778), 3 seeds | 0.565 (0.500–0.667), 3 seeds | 0.021 (0.010–0.030)<br>CI 0.005–0.047 | 0.098 (0.079–0.117)<br>CI 0.052–0.161 | meets | meets |
| aso | 3 | 0.231 (0.220–0.248)<br>CI 0.189–0.284 | 0.416 (0.370–0.472)<br>CI 0.314–0.532 | 0.753 (0.708–0.839), 3 seeds | 0.822 (0.757–0.857), 3 seeds | 0.706 (0.639–0.794), 3 seeds | 0.011 (0.007–0.015)<br>CI 0.003–0.028 | 0.064 (0.057–0.079)<br>CI 0.035–0.118 | meets | meets |

Defect share of the evaluation rows: 0.306. Mean over seeds, (min–max); CI is the
95% Wilson envelope. Error rates (misses and false alarms caught) are over the seeds that
had such an error at τ. G1: remaining FPR against α; G2: normals not auto-accepted
against r·α. r = 1 is the two-way rule; r = 2 is the demo's band (`demo_ratio`, fixed in
A4.1, not chosen from these results).

#### mvtec_ad / hazelnut, FPR target 0.05

| Setting | r | Normals reviewed | Defects reviewed | Misses caught (seeds) | False alarms caught (seeds) | Remaining FPR | Remaining miss rate | G1 | G2 |
|---|---|---|---|---|---|---|---|---|---|
| m100 | 1 | 0.000<br>CI 0.000–0.028 | 0.000<br>CI 0.000–0.052 | 0.000, 3 seeds | 0.000, 2 seeds | 0.008 (0.000–0.015)<br>CI 0.000–0.054 | 0.029 (0.014–0.043)<br>CI 0.003–0.119 | meets | meets |
| m100 | 1.5 | 0.013 (0.000–0.038)<br>CI 0.000–0.086 | 0.024 (0.000–0.057)<br>CI 0.000–0.138 | 0.444 (0.000–1.000), 3 seeds | 0.500 (0.000–1.000), 2 seeds | 0.003 (0.000–0.008)<br>CI 0.000–0.042 | 0.014 (0.000–0.029)<br>CI 0.000–0.098 | meets | meets |
| m100 | 2 | 0.038 (0.008–0.053)<br>CI 0.001–0.106 | 0.114 (0.014–0.214)<br>CI 0.003–0.324 | 0.667 (0.000–1.000), 3 seeds | 1.000, 2 seeds | 0.000<br>CI 0.000–0.028 | 0.005 (0.000–0.014)<br>CI 0.000–0.077 | meets | meets |
| m100 | 3 | 0.059 (0.031–0.076)<br>CI 0.012–0.135 | 0.143 (0.029–0.286)<br>CI 0.008–0.401 | 1.000, 3 seeds | 1.000, 2 seeds | 0.000<br>CI 0.000–0.028 | 0.000<br>CI 0.000–0.052 | meets | meets |
| m10 | 1 | 0.000<br>CI 0.000–0.028 | 0.000<br>CI 0.000–0.052 | 0.000, 2 seeds | 0.000, 2 seeds | 0.010 (0.000–0.023)<br>CI 0.000–0.065 | 0.019 (0.000–0.029)<br>CI 0.000–0.098 | meets | meets |
| m10 | 1.5 | 0.008 (0.000–0.015)<br>CI 0.000–0.054 | 0.014<br>CI 0.003–0.077 | 0.250 (0.000–0.500), 2 seeds | 0.500 (0.000–1.000), 2 seeds | 0.008 (0.000–0.023)<br>CI 0.000–0.065 | 0.014 (0.000–0.029)<br>CI 0.000–0.098 | meets | meets |
| m10 | 2 | 0.025 (0.008–0.038)<br>CI 0.001–0.086 | 0.067 (0.029–0.114)<br>CI 0.008–0.210 | 0.500 (0.000–1.000), 2 seeds | 0.833 (0.667–1.000), 2 seeds | 0.003 (0.000–0.008)<br>CI 0.000–0.042 | 0.010 (0.000–0.029)<br>CI 0.000–0.098 | meets | meets |
| m10 | 3 | 0.064 (0.038–0.076)<br>CI 0.016–0.135 | 0.133 (0.057–0.186)<br>CI 0.022–0.292 | 1.000, 2 seeds | 0.833 (0.667–1.000), 2 seeds | 0.003 (0.000–0.008)<br>CI 0.000–0.042 | 0.000<br>CI 0.000–0.052 | meets | meets |
| m1 | 1 | 0.000<br>CI 0.000–0.028 | 0.000<br>CI 0.000–0.052 | 0.000, 3 seeds | 0.000, 2 seeds | 0.008 (0.000–0.015)<br>CI 0.000–0.054 | 0.057 (0.014–0.100)<br>CI 0.003–0.192 | meets | meets |
| m1 | 1.5 | 0.023 (0.015–0.031)<br>CI 0.004–0.076 | 0.143 (0.043–0.300)<br>CI 0.015–0.415 | 0.952 (0.857–1.000), 3 seeds | 0.750 (0.500–1.000), 2 seeds | 0.003 (0.000–0.008)<br>CI 0.000–0.042 | 0.005 (0.000–0.014)<br>CI 0.000–0.077 | meets | meets |
| m1 | 2 | 0.025 (0.015–0.031)<br>CI 0.004–0.076 | 0.167 (0.057–0.343)<br>CI 0.022–0.460 | 1.000, 3 seeds | 0.750 (0.500–1.000), 2 seeds | 0.003 (0.000–0.008)<br>CI 0.000–0.042 | 0.000<br>CI 0.000–0.052 | meets | meets |
| m1 | 3 | 0.071 (0.069–0.076)<br>CI 0.037–0.135 | 0.243 (0.114–0.471)<br>CI 0.059–0.587 | 1.000, 3 seeds | 1.000, 2 seeds | 0.000<br>CI 0.000–0.028 | 0.000<br>CI 0.000–0.052 | meets | meets |
| aso | 1 | 0.000<br>CI 0.000–0.028 | 0.000<br>CI 0.000–0.052 | 0.000, 2 seeds | 0.000, 1 seed | 0.005 (0.000–0.015)<br>CI 0.000–0.054 | 0.024 (0.000–0.057)<br>CI 0.000–0.138 | meets | meets |
| aso | 1.5 | 0.003 (0.000–0.008)<br>CI 0.000–0.042 | 0.033 (0.000–0.071)<br>CI 0.000–0.157 | 0.250 (0.000–0.500), 2 seeds | 0.000, 1 seed | 0.005 (0.000–0.015)<br>CI 0.000–0.054 | 0.014 (0.000–0.029)<br>CI 0.000–0.098 | meets | meets |
| aso | 2 | 0.020 (0.000–0.053)<br>CI 0.000–0.106 | 0.067 (0.014–0.100)<br>CI 0.003–0.192 | 0.375 (0.000–0.750), 2 seeds | 0.000, 1 seed | 0.005 (0.000–0.015)<br>CI 0.000–0.054 | 0.010 (0.000–0.014)<br>CI 0.000–0.077 | meets | meets |
| aso | 3 | 0.099<br>CI 0.059–0.162 | 0.171 (0.100–0.243)<br>CI 0.049–0.355 | 1.000, 2 seeds | 1.000, 1 seed | 0.000<br>CI 0.000–0.028 | 0.000<br>CI 0.000–0.052 | meets | meets |

Defect share of the evaluation rows: 0.348. Mean over seeds, (min–max); CI is the
95% Wilson envelope. Error rates (misses and false alarms caught) are over the seeds that
had such an error at τ. G1: remaining FPR against α; G2: normals not auto-accepted
against r·α. r = 1 is the two-way rule; r = 2 is the demo's band (`demo_ratio`, fixed in
A4.1, not chosen from these results).

#### mvtec_ad / screw, FPR target 0.05

| Setting | r | Normals reviewed | Defects reviewed | Misses caught (seeds) | False alarms caught (seeds) | Remaining FPR | Remaining miss rate | G1 | G2 |
|---|---|---|---|---|---|---|---|---|---|
| m100 | 1 | 0.000<br>CI 0.000–0.037 | 0.000<br>CI 0.000–0.031 | 0.000, 3 seeds | 0.000, 2 seeds | 0.030 (0.000–0.050)<br>CI 0.000–0.111 | 0.361 (0.261–0.546)<br>CI 0.190–0.633 | meets | meets |
| m100 | 1.5 | 0.020 (0.010–0.040)<br>CI 0.002–0.097 | 0.258 (0.025–0.580)<br>CI 0.009–0.665 | 0.337 (0.061–0.692), 3 seeds | 0.100 (0.000–0.200), 2 seeds | 0.026 (0.000–0.040)<br>CI 0.000–0.097 | 0.207 (0.168–0.261)<br>CI 0.112–0.346 | meets | meets |
| m100 | 2 | 0.023 (0.010–0.050)<br>CI 0.002–0.111 | 0.347 (0.109–0.622)<br>CI 0.065–0.704 | 0.490 (0.152–0.738), 3 seeds | 0.100 (0.000–0.200), 2 seeds | 0.026 (0.000–0.040)<br>CI 0.000–0.097 | 0.162 (0.109–0.235)<br>CI 0.065–0.319 | meets | meets |
| m100 | 3 | 0.036 (0.030–0.050)<br>CI 0.010–0.111 | 0.482 (0.277–0.739)<br>CI 0.205–0.810 | 0.676 (0.455–0.831), 3 seeds | 0.225 (0.200–0.250), 2 seeds | 0.023 (0.000–0.040)<br>CI 0.000–0.097 | 0.104 (0.067–0.151)<br>CI 0.034–0.226 | meets | meets |
| m10 | 1 | 0.000<br>CI 0.000–0.037 | 0.000<br>CI 0.000–0.031 | 0.000, 3 seeds | 0.000, 3 seeds | 0.036 (0.020–0.050)<br>CI 0.005–0.111 | 0.389 (0.319–0.529)<br>CI 0.242–0.617 | meets | meets |
| m10 | 1.5 | 0.013 (0.000–0.030)<br>CI 0.000–0.084 | 0.176 (0.050–0.395)<br>CI 0.023–0.485 | 0.234 (0.105–0.492), 3 seeds | 0.400 (0.000–1.000), 3 seeds | 0.026 (0.000–0.040)<br>CI 0.000–0.097 | 0.280 (0.269–0.286)<br>CI 0.197–0.373 | meets | meets |
| m10 | 2 | 0.017 (0.000–0.030)<br>CI 0.000–0.084 | 0.241 (0.118–0.420)<br>CI 0.071–0.510 | 0.297 (0.158–0.524), 3 seeds | 0.400 (0.000–1.000), 3 seeds | 0.026 (0.000–0.040)<br>CI 0.000–0.097 | 0.258 (0.252–0.269)<br>CI 0.183–0.355 | meets | meets |
| m10 | 3 | 0.083 (0.069–0.089)<br>CI 0.034–0.161 | 0.555 (0.462–0.681)<br>CI 0.375–0.758 | 0.772 (0.711–0.841), 3 seeds | 0.683 (0.250–1.000), 3 seeds | 0.013 (0.000–0.030)<br>CI 0.000–0.084 | 0.084 (0.076–0.092)<br>CI 0.040–0.158 | meets | meets |
| m1 | 1 | 0.000<br>CI 0.000–0.037 | 0.000<br>CI 0.000–0.031 | 0.000, 3 seeds | 0.000, 3 seeds | 0.023 (0.010–0.040)<br>CI 0.002–0.097 | 0.499 (0.361–0.605)<br>CI 0.281–0.688 | meets | meets |
| m1 | 1.5 | 0.003 (0.000–0.010)<br>CI 0.000–0.054 | 0.059 (0.008–0.092)<br>CI 0.001–0.158 | 0.047 (0.023–0.063), 3 seeds | 0.333 (0.000–1.000), 3 seeds | 0.020 (0.000–0.040)<br>CI 0.000–0.097 | 0.473 (0.353–0.571)<br>CI 0.273–0.657 | meets | meets |
| m1 | 2 | 0.020 (0.010–0.030)<br>CI 0.002–0.084 | 0.185 (0.076–0.244)<br>CI 0.040–0.328 | 0.186 (0.140–0.238), 3 seeds | 0.333 (0.000–1.000), 3 seeds | 0.020 (0.000–0.040)<br>CI 0.000–0.097 | 0.403 (0.311–0.496)<br>CI 0.235–0.584 | meets | meets |
| m1 | 3 | 0.066 (0.059–0.079)<br>CI 0.028–0.149 | 0.364 (0.193–0.479)<br>CI 0.132–0.568 | 0.422 (0.302–0.492), 3 seeds | 0.583 (0.250–1.000), 3 seeds | 0.013 (0.000–0.030)<br>CI 0.000–0.084 | 0.280 (0.252–0.319)<br>CI 0.183–0.408 | meets | meets |
| aso | 1 | 0.000<br>CI 0.000–0.037 | 0.000<br>CI 0.000–0.031 | 0.000, 3 seeds | 0.000, 2 seeds | 0.020 (0.000–0.030)<br>CI 0.000–0.084 | 0.462 (0.345–0.521)<br>CI 0.265–0.609 | meets | meets |
| aso | 1.5 | 0.003 (0.000–0.010)<br>CI 0.000–0.054 | 0.048 (0.008–0.126)<br>CI 0.001–0.198 | 0.038 (0.000–0.113), 3 seeds | 0.167 (0.000–0.333), 2 seeds | 0.017 (0.000–0.030)<br>CI 0.000–0.084 | 0.443 (0.345–0.521)<br>CI 0.265–0.609 | meets | meets |
| aso | 2 | 0.033 (0.020–0.050)<br>CI 0.005–0.111 | 0.311 (0.185–0.378)<br>CI 0.125–0.468 | 0.345 (0.293–0.403), 3 seeds | 0.333 (0.000–0.667), 2 seeds | 0.013 (0.000–0.030)<br>CI 0.000–0.084 | 0.300 (0.244–0.345)<br>CI 0.175–0.434 | meets | meets |
| aso | 3 | 0.106 (0.079–0.149)<br>CI 0.041–0.231 | 0.465 (0.361–0.521)<br>CI 0.281–0.609 | 0.544 (0.500–0.597), 3 seeds | 0.333 (0.000–0.667), 2 seeds | 0.013 (0.000–0.030)<br>CI 0.000–0.084 | 0.210 (0.160–0.261)<br>CI 0.105–0.346 | meets | meets |

Defect share of the evaluation rows: 0.541. Mean over seeds, (min–max); CI is the
95% Wilson envelope. Error rates (misses and false alarms caught) are over the seeds that
had such an error at τ. G1: remaining FPR against α; G2: normals not auto-accepted
against r·α. r = 1 is the two-way rule; r = 2 is the demo's band (`demo_ratio`, fixed in
A4.1, not chosen from these results).

#### isp_ad / pooled, FPR target 0.05

| Setting | r | Normals reviewed | Defects reviewed | Misses caught (seeds) | False alarms caught (seeds) | Point misses caught (seeds) | Remaining FPR | Remaining miss rate | G1 | G2 |
|---|---|---|---|---|---|---|---|---|---|---|
| m100 | 1 | 0.000<br>CI 0.000–0.006 | 0.000<br>CI 0.000–0.014 | 0.000, 3 seeds | 0.000, 3 seeds | 0.000, 3 seeds | 0.020 (0.013–0.030)<br>CI 0.007–0.047 | 0.521 (0.487–0.555)<br>CI 0.427–0.613 | meets | meets |
| m100 | 1.5 | 0.024 (0.017–0.033)<br>CI 0.009–0.051 | 0.167 (0.094–0.260)<br>CI 0.065–0.316 | 0.198 (0.085–0.333), 3 seeds | 0.366 (0.222–0.500), 3 seeds | 0.182 (0.110–0.286), 3 seeds | 0.013 (0.008–0.023)<br>CI 0.004–0.039 | 0.415 (0.370–0.445)<br>CI 0.314–0.505 | meets | meets |
| m100 | 2 | 0.051 (0.045–0.058)<br>CI 0.031–0.080 | 0.272 (0.200–0.389)<br>CI 0.156–0.449 | 0.333 (0.186–0.517), 3 seeds | 0.612 (0.600–0.625), 3 seeds | 0.296 (0.207–0.440), 3 seeds | 0.008 (0.005–0.012)<br>CI 0.002–0.024 | 0.343 (0.268–0.396)<br>CI 0.218–0.456 | meets | meets |
| m100 | 3 | 0.099 (0.088–0.110)<br>CI 0.068–0.138 | 0.406 (0.328–0.517)<br>CI 0.275–0.576 | 0.532 (0.380–0.694), 3 seeds | 0.799 (0.722–0.875), 3 seeds | 0.505 (0.366–0.655), 3 seeds | 0.004 (0.002–0.008)<br>CI 0.000–0.019 | 0.240 (0.170–0.302)<br>CI 0.129–0.360 | meets | meets |
| m10 | 1 | 0.000<br>CI 0.000–0.006 | 0.000<br>CI 0.000–0.014 | 0.000, 3 seeds | 0.000, 3 seeds | 0.000, 3 seeds | 0.022 (0.013–0.028)<br>CI 0.007–0.045 | 0.511 (0.498–0.528)<br>CI 0.438–0.588 | meets | meets |
| m10 | 1.5 | 0.024 (0.018–0.035)<br>CI 0.010–0.053 | 0.180 (0.151–0.211)<br>CI 0.113–0.264 | 0.238 (0.205–0.279), 3 seeds | 0.403 (0.235–0.600), 3 seeds | 0.202 (0.169–0.253), 3 seeds | 0.013 (0.008–0.022)<br>CI 0.004–0.037 | 0.389 (0.381–0.396)<br>CI 0.325–0.456 | meets | meets |
| m10 | 2 | 0.048 (0.045–0.052)<br>CI 0.031–0.072 | 0.299 (0.226–0.426)<br>CI 0.180–0.487 | 0.405 (0.250–0.586), 3 seeds | 0.588 (0.500–0.733), 3 seeds | 0.366 (0.244–0.530), 3 seeds | 0.009 (0.007–0.013)<br>CI 0.003–0.026 | 0.302 (0.219–0.374)<br>CI 0.173–0.433 | meets | meets |
| m10 | 3 | 0.088 (0.080–0.093)<br>CI 0.061–0.119 | 0.442 (0.355–0.528)<br>CI 0.300–0.588 | 0.631 (0.455–0.736), 3 seeds | 0.671 (0.588–0.800), 3 seeds | 0.592 (0.427–0.711), 3 seeds | 0.007 (0.005–0.012)<br>CI 0.002–0.024 | 0.187 (0.140–0.272)<br>CI 0.103–0.328 | meets | meets |
| m1 | 1 | 0.000<br>CI 0.000–0.006 | 0.000<br>CI 0.000–0.014 | 0.000, 3 seeds | 0.000, 3 seeds | 0.000, 3 seeds | 0.019 (0.013–0.025)<br>CI 0.007–0.041 | 0.458 (0.389–0.498)<br>CI 0.332–0.558 | meets | meets |
| m1 | 1.5 | 0.030 (0.022–0.037)<br>CI 0.013–0.055 | 0.169 (0.155–0.181)<br>CI 0.116–0.232 | 0.225 (0.174–0.252), 3 seeds | 0.471 (0.333–0.625), 3 seeds | 0.223 (0.165–0.273), 3 seeds | 0.011 (0.005–0.017)<br>CI 0.002–0.030 | 0.356 (0.291–0.411)<br>CI 0.239–0.471 | meets | meets |
| m1 | 2 | 0.059 (0.038–0.075)<br>CI 0.026–0.099 | 0.294 (0.215–0.377)<br>CI 0.170–0.437 | 0.460 (0.265–0.680), 3 seeds | 0.587 (0.467–0.750), 3 seeds | 0.418 (0.235–0.652), 3 seeds | 0.008 (0.003–0.013)<br>CI 0.001–0.026 | 0.255 (0.125–0.366)<br>CI 0.090–0.426 | meets | meets |
| m1 | 3 | 0.095 (0.073–0.117)<br>CI 0.055–0.145 | 0.434 (0.408–0.468)<br>CI 0.350–0.528 | 0.687 (0.643–0.767), 3 seeds | 0.684 (0.636–0.750), 3 seeds | 0.612 (0.549–0.712), 3 seeds | 0.006 (0.003–0.008)<br>CI 0.001–0.019 | 0.146 (0.091–0.174)<br>CI 0.062–0.224 | meets | meets |
| aso | 1 | 0.000<br>CI 0.000–0.006 | 0.000<br>CI 0.000–0.014 | 0.000, 3 seeds | 0.000, 3 seeds | 0.000, 3 seeds | 0.019 (0.013–0.025)<br>CI 0.007–0.041 | 0.453 (0.381–0.491)<br>CI 0.325–0.550 | meets | meets |
| aso | 1.5 | 0.029 (0.020–0.035)<br>CI 0.011–0.053 | 0.172 (0.166–0.177)<br>CI 0.126–0.228 | 0.224 (0.192–0.248), 3 seeds | 0.471 (0.333–0.625), 3 seeds | 0.211 (0.181–0.246), 3 seeds | 0.011 (0.005–0.017)<br>CI 0.002–0.030 | 0.352 (0.287–0.396)<br>CI 0.236–0.456 | meets | meets |
| aso | 2 | 0.048 (0.035–0.057)<br>CI 0.023–0.078 | 0.270 (0.223–0.298)<br>CI 0.177–0.356 | 0.404 (0.285–0.485), 3 seeds | 0.471 (0.333–0.625), 3 seeds | 0.343 (0.241–0.446), 3 seeds | 0.011 (0.005–0.017)<br>CI 0.002–0.030 | 0.273 (0.196–0.351)<br>CI 0.153–0.410 | meets | meets |
| aso | 3 | 0.102 (0.073–0.120)<br>CI 0.055–0.148 | 0.435 (0.415–0.457)<br>CI 0.357–0.517 | 0.675 (0.623–0.743), 3 seeds | 0.662 (0.600–0.750), 3 seeds | 0.608 (0.554–0.708), 3 seeds | 0.007 (0.003–0.010)<br>CI 0.001–0.022 | 0.150 (0.098–0.185)<br>CI 0.068–0.236 | meets | meets |

Defect share of the evaluation rows: 0.306. Mean over seeds, (min–max); CI is the
95% Wilson envelope. Error rates (misses and false alarms caught) are over the seeds that
had such an error at τ. G1: remaining FPR against α; G2: normals not auto-accepted
against r·α. r = 1 is the two-way rule; r = 2 is the demo's band (`demo_ratio`, fixed in
A4.1, not chosen from these results).

### Memory effects at fixed r (α = 0.1, rows that move)

#### mvtec_ad: rows that move, FPR target 0.1

| Row | r | Comparison | Δ Misses caught | Δ Normal review rate | Δ Remaining miss rate | Moves |
|---|---|---|---|---|---|---|
| hazelnut | 1.5 | m1 vs m100 | n/a | +0.020 (+0.008 to +0.031) | +0.000 (+0.000 to +0.000) | normal review ↑ |
| hazelnut | 1.5 | aso vs m100 | +0.000 (+0.000 to +0.000) | +0.059 (+0.046 to +0.069) | +0.000 (+0.000 to +0.000) | normal review ↑ |
| hazelnut | 1.5 | aso vs m1 | n/a | +0.038 (+0.038 to +0.038) | +0.000 (+0.000 to +0.000) | normal review ↑ |
| screw | 1.5 | m10 vs m100 | +0.308 (+0.276 to +0.334) | +0.043 (+0.030 to +0.050) | -0.020 (-0.059 to +0.008) | misses caught ↑, normal review ↑ |
| screw | 1.5 | m1 vs m100 | -0.072 (-0.168 to +0.003) | +0.036 (+0.020 to +0.050) | +0.176 (+0.101 to +0.227) | normal review ↑, remaining miss ↑ |
| screw | 1.5 | aso vs m100 | -0.061 (-0.109 to -0.012) | +0.076 (+0.050 to +0.119) | +0.106 (+0.008 to +0.168) | misses caught ↓, normal review ↑, remaining miss ↑ |
| screw | 2 | m10 vs m100 | +0.172 (+0.050 to +0.237) | +0.040 (+0.010 to +0.079) | -0.006 (-0.008 to +0.000) | misses caught ↑, normal review ↑ |
| screw | 2 | m1 vs m100 | -0.021 (-0.128 to +0.051) | +0.089 (+0.089 to +0.089) | +0.104 (+0.059 to +0.160) | normal review ↑, remaining miss ↑ |
| screw | 2 | aso vs m100 | -0.079 (-0.183 to +0.007) | +0.073 (+0.040 to +0.129) | +0.081 (+0.017 to +0.134) | normal review ↑, remaining miss ↑ |
| screw | 3 | m1 vs m100 | -0.200 (-0.263 to -0.163) | +0.043 (-0.040 to +0.119) | +0.101 (+0.059 to +0.151) | misses caught ↓, remaining miss ↑ |
| pooled | 1.5 | m10 vs m100 | +0.303 (+0.276 to +0.334) | +0.027 (+0.026 to +0.030) | -0.012 (-0.037 to +0.005) | misses caught ↑, normal review ↑ |
| pooled | 1.5 | m1 vs m100 | -0.084 (-0.168 to -0.033) | +0.027 (+0.022 to +0.039) | +0.111 (+0.063 to +0.143) | misses caught ↓, normal review ↑, remaining miss ↑ |
| pooled | 1.5 | aso vs m100 | -0.059 (-0.127 to +0.010) | +0.066 (+0.052 to +0.086) | +0.067 (+0.005 to +0.106) | normal review ↑, remaining miss ↑ |
| pooled | 1.5 | aso vs m1 | +0.025 (-0.094 to +0.177) | +0.039 (+0.022 to +0.065) | -0.044 (-0.058 to -0.037) | normal review ↑ |
| pooled | 2 | m10 vs m100 | +0.168 (+0.050 to +0.228) | +0.014 (+0.004 to +0.022) | -0.004 (-0.005 to +0.000) | misses caught ↑ |
| pooled | 2 | m1 vs m100 | -0.030 (-0.128 to +0.051) | +0.050 (+0.030 to +0.069) | +0.065 (+0.037 to +0.101) | normal review ↑, remaining miss ↑ |
| pooled | 2 | aso vs m100 | -0.080 (-0.183 to -0.008) | +0.047 (+0.017 to +0.091) | +0.051 (+0.011 to +0.085) | normal review ↑, remaining miss ↑ |
| pooled | 3 | m1 vs m100 | -0.201 (-0.266 to -0.163) | +0.029 (-0.004 to +0.069) | +0.063 (+0.037 to +0.095) | misses caught ↓, remaining miss ↑ |

Δ = setting − reference per seed (paired), mean (min to max). A metric moves
when the per-seed ranges do not overlap (the A3.4 reading rule).

#### isp_ad: rows that move, FPR target 0.1

| Row | r | Comparison | Δ Misses caught | Δ Normal review rate | Δ Remaining miss rate | Moves |
|---|---|---|---|---|---|---|
| LSM_2 | 1.5 | m10 vs m100 | -0.361 (-0.600 to -0.150) | -0.032 (-0.045 to -0.020) | +0.000 (-0.010 to +0.010) | misses caught ↓, normal review ↓ |
| LSM_2 | 2 | m10 vs m100 | -0.306 (-0.500 to -0.150) | -0.025 (-0.040 to -0.010) | +0.000 (+0.000 to +0.000) | misses caught ↓ |
| LSM_2 | 3 | m10 vs m100 | -0.439 (-0.500 to -0.350) | -0.017 (-0.050 to +0.015) | +0.010 (+0.010 to +0.010) | misses caught ↓ |
| LSM_1 | 1.5 | m1 vs m100 | +0.144 (+0.013 to +0.388) | +0.005 (-0.045 to +0.045) | -0.165 (-0.200 to -0.137) | remaining miss ↓ |
| LSM_1 | 1.5 | aso vs m100 | +0.103 (-0.056 to +0.357) | +0.020 (-0.020 to +0.045) | -0.161 (-0.200 to -0.126) | remaining miss ↓ |
| ASM | 2 | aso vs m100 | +0.165 (+0.118 to +0.219) | +0.020 (-0.010 to +0.065) | -0.090 (-0.135 to -0.068) | misses caught ↑ |
| ASM | 3 | m1 vs m100 | +0.046 (+0.026 to +0.068) | +0.022 (-0.005 to +0.045) | -0.027 (-0.054 to -0.014) | misses caught ↑, remaining miss ↓ |
| ASM | 3 | aso vs m100 | +0.046 (+0.026 to +0.068) | +0.028 (-0.005 to +0.075) | -0.027 (-0.054 to -0.014) | misses caught ↑, remaining miss ↓ |
| pooled | 1.5 | aso vs m100 | +0.146 (+0.069 to +0.235) | +0.008 (+0.003 to +0.017) | -0.091 (-0.117 to -0.072) | misses caught ↑ |
| pooled | 2 | aso vs m100 | +0.118 (+0.033 to +0.225) | +0.000 (-0.012 to +0.012) | -0.072 (-0.102 to -0.038) | misses caught ↑ |

Δ = setting − reference per seed (paired), mean (min to max). A metric moves
when the per-seed ranges do not overlap (the A3.4 reading rule).

### Illustration: an operator's view at 1% defects (r = 2, α = 0.1)

Per 1,000 items at a defect share of 1%, from the per-group mean rates (protocol, "A4.2's analysis"). **Illustrative only:** the evaluation sets are 27–54% defects, and a line's real defect rate decides these numbers.

| Row | Setting | Sent to review | Defects rescued | False alarms avoided | Defects still auto-accepted |
|---|---|---|---|---|---|
| mvtec_ad / hazelnut | m100 | 93.5 | 0.0 | 22.7 | 0.0 |
| mvtec_ad / hazelnut | m10 | 88.6 | 0.1 | 17.6 | 0.0 |
| mvtec_ad / hazelnut | m1 | 113.8 | 0.0 | 20.2 | 0.0 |
| mvtec_ad / hazelnut | aso | 121.5 | 0.1 | 22.7 | 0.0 |
| mvtec_ad / screw | m100 | 58.2 | 1.1 | 9.8 | 0.6 |
| mvtec_ad / screw | m10 | 98.9 | 2.1 | 13.1 | 0.5 |
| mvtec_ad / screw | m1 | 148.4 | 2.4 | 22.9 | 1.6 |
| mvtec_ad / screw | aso | 130.9 | 1.6 | 26.1 | 1.4 |
| isp_ad / pooled | m100 | 132.3 | 1.7 | 33.0 | 1.7 |
| isp_ad / pooled | m10 | 123.8 | 1.8 | 30.8 | 1.2 |
| isp_ad / pooled | m1 | 122.1 | 1.5 | 42.9 | 1.0 |
| isp_ad / pooled | aso | 132.6 | 1.7 | 38.0 | 1.0 |

### Readings

1. **The guarantees hold on every row.** G1 (remaining FPR ≤ α) and G2 (normals not auto-accepted ≤ r·α) meet on all 96 MVTec AD rows and all 192 ISP-AD rows, at every target, and neither clearly breaks anywhere. With a band (r ≥ 1.5), the highest mean remaining FPR in the tables above is 0.040 on MVTec AD (screw m100, r = 1.5, α = 0.1) and 0.037 for ISP-AD pooled (m1, r = 1.5, α = 0.1); the highest of the two-way rule (r = 1) is 0.050 and 0.067. G2's closest row is LSM_1 aso at r = 1.5, α = 0.1, with 0.135 of normals not auto-accepted against 0.150 (`isp_ad/review_zone_alpha0.1.csv`).
2. **Misses caught and review load both grow with r.** For `m100` at α = 0.1:
   - **MVTec AD pooled:** the band catches 0.377 / 0.640 / 0.920 of the misses at r = 1.5 / 2 / 3, while 0.029 / 0.078 / 0.181 of normals and 0.102 / 0.182 / 0.298 of defects are reviewed; the remaining miss rate falls from 0.104 (r = 1) to 0.065 / 0.035 / 0.009.
   - **ISP-AD pooled:** 0.308 / 0.511 / 0.728 of the misses, at 0.072 / 0.131 / 0.236 of normals and 0.197 / 0.307 / 0.467 of defects reviewed; the remaining miss rate falls from 0.343 to 0.240 / 0.170 / 0.093.
3. **False alarms caught rest on few errors on MVTec AD.** At α = 0.1 the rate is defined on 2–3 seeds per MVTec AD row (hazelnut aso: 2), at α = 0.05 on 1–3 (hazelnut aso: 1). Hazelnut's misses are rarer still: misses caught is defined on 0–2 seeds at α = 0.1, and on none for m1, which misses no defect at τ. Pooled MVTec AD `m100` catches 0.333 / 0.417 / 0.611 of the false alarms at r = 1.5 / 2 / 3; ISP-AD pooled 0.463 / 0.566 / 0.735.
4. **Point defects on ISP-AD are caught at the same rate as all defects.** Pooled `m100` at α = 0.1 catches 0.305 / 0.497 / 0.721 of the point misses at r = 1.5 / 2 / 3, against 0.308 / 0.511 / 0.728 of all misses.
5. **On MVTec AD the same band costs more with a smaller bank; on ISP-AD it mostly does not.**
   - **MVTec AD:** at a fixed r, `m1` and `aso` review more normals and leave more misses than `m100` on screw and pooled (pooled at r = 2: normal review +0.050 and +0.047, remaining miss rate +0.065 and +0.051, all moves), so keeping the same miss rate with a smaller bank takes a wider band and more review. `m10` instead catches a larger share of its misses (pooled +0.303 at r = 1.5, +0.168 at r = 2).
   - **ISP-AD:** pooled, only `aso` against `m100` moves, catching more of the misses (+0.146 at r = 1.5, +0.118 at r = 2). Per modality, LSM_2 `m10` catches fewer (−0.306 to −0.439), and LSM_1 `m1` and `aso` leave fewer misses at r = 1.5 (−0.165, −0.161).
   - **aso against m1** never moves on ISP-AD, as A3.3's near-duplicate note predicts; on MVTec AD it moves only in normal review at r = 1.5 (hazelnut +0.038, pooled +0.039).
6. **What 1% defects would mean for an operator.** For ISP-AD pooled `m100` at r = 2, the band sends 132.3 of every 1,000 items to review, rescues 1.7 defects from being auto-accepted, avoids 33.0 false alarms, and still auto-accepts 1.7 defects. MVTec AD screw `m100`: 58.2 reviewed, 1.1 rescued, 9.8 false alarms avoided, 0.6 still accepted. At a low defect rate most reviewed items are good ones. Whether that is worth it depends on the cost of a review against the cost of a miss and on the line's defect rate, so **no band width is recommended here** (rule 4); the demo keeps r = 2, fixed in A4.1.
7. **Empty bands are reported, not patched.** Every r = 1 row reviews nothing and equals the two-way rule. On ISP-AD at α = 0.02, the r = 1.5 band is empty on all 36 runs (its lower rank equals τ's, 150), so that row also reviews nothing (in `isp_ad/review_zone_alpha0.02.md`), exactly as the protocol's rank table predicts.

Figures are P4.2's (Pratyush), drawn from `artifacts/results/review_zone/`.

## ASO early stopping (A4.3, optional): setup time against full ASO

**Question.** ASO (A2.2) picks k\* from the greedy curve d(k), but it needs the whole curve up to k₁₀, so it saves inference time and not setup time. Can greedy stop as soon as the curve says enough, and what does that do to k\*, setup time, FPR and recall?

**Rule** (protocol, "ASO early stopping (A4.3, optional side study)", committed before any early-stop metric existed: `ab3d355`, 2026-12-01 02:40 IST):
1. While greedy runs, keep U(k) = min over j ≤ k of √(k̃(j)² + (d(j) / d(2))²), with k̃ = (k − 1) / (k₁₀ − 1) known from the start.
2. Stop at the first k with U(k) ≤ k̃(k). This is **certified**: min-max's d̃ only shrinks as the unknown d₁₀ grows, so U bounds the best R so far, and every later k has R ≥ k̃ > k̃(k_stop). So full ASO's k\* ≤ k_stop.
3. Extrapolate d₁₀ with a log-log line over k ∈ [k_stop / 2, k_stop], clipped to ≤ d(k_stop).
4. k\*_es = the min-max argmin over 1..k_stop with that d̂₁₀. No free parameter in the stop; the ½ window was chosen on these support curves only.

**How it is run.** `python scripts/aso_early_stop.py --dataset mvtec_ad` and `--dataset isp_ad`.
- **Curves and costs** come from each run's recorded `m10/greedy.npz`: a stopped run is a prefix of the recorded one. Seconds are the recorded CPU greedy times of the bank builds.
- **Live check:** hazelnut and LSM_1 seed 01 re-ran greedy on the CPU with the stop on; order and d equal the recorded prefix exactly.
- **Early-stopped banks** are `m10`'s first k\*_es patches. They are scored with the study's scoring on MPS where k\*_es ≠ k\* (4 runs); elsewhere they are the `aso` bank. One such run per dataset was re-scored too and is bit-identical to its `scores.parquet`.
- **Metrics** are image level only: τ from `calib` only, FPR, recall, point recall and image AUROC as in `argus report`. Full ASO through the same code equals `argus report`'s `aso` rows to 1e-12.
- Outputs: `artifacts/results/aso_early_stop/`.

### Curves and setup time (CPU greedy)

| Dataset | Category | Seed | k10 | k* (full) | k_stop (k_stop/k10) | k*_es | d̂10/d10 | s(k*) | s(k_stop) | s(k10) = aso_search_s | Saved | Live s(k_stop) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mvtec_ad | hazelnut | 01 | 15,680 | 2,501 | 8,005 (0.51) | 2,501 | 1.055 | 3.8 | 11.8 | 23.1 | 49% | 12.1 |
| mvtec_ad | hazelnut | 02 | 15,680 | 2,267 | 7,589 (0.48) | 2,267 | 1.061 | 3.5 | 11.4 | 23.3 | 51% |  |
| mvtec_ad | hazelnut | 03 | 15,680 | 2,319 | 7,795 (0.50) | 2,292 (-1.2%) | 1.054 | 3.6 | 11.5 | 22.9 | 50% |  |
| mvtec_ad | screw | 01 | 12,544 | 1,632 | 4,937 (0.39) | 1,632 | 0.998 | 2.1 | 6.1 | 15.2 | 60% |  |
| mvtec_ad | screw | 02 | 12,544 | 1,547 | 4,928 (0.39) | 1,547 | 1.000 | 2.0 | 6.1 | 15.2 | 60% |  |
| mvtec_ad | screw | 03 | 12,544 | 1,608 | 4,975 (0.40) | 1,608 | 1.010 | 2.1 | 6.1 | 15.2 | 60% |  |
| isp_ad | LSM_2 | 01 | 30,720 | 2,646 | 9,529 (0.31) | 2,646 | 1.018 | 8.1 | 26.8 | 84.2 | 68% |  |
| isp_ad | LSM_2 | 02 | 30,720 | 3,118 | 11,164 (0.36) | 3,061 (-1.8%) | 1.011 | 8.6 | 30.5 | 84.6 | 64% |  |
| isp_ad | LSM_2 | 03 | 30,720 | 2,949 | 10,693 (0.35) | 2,949 | 1.011 | 8.8 | 30.9 | 87.2 | 65% |  |
| isp_ad | LSM_1 | 01 | 30,720 | 3,206 | 11,854 (0.39) | 3,206 | 1.024 | 9.0 | 32.4 | 83.6 | 61% | 32.6 |
| isp_ad | LSM_1 | 02 | 30,720 | 3,012 | 10,783 (0.35) | 3,012 | 1.022 | 9.2 | 31.5 | 86.4 | 64% |  |
| isp_ad | LSM_1 | 03 | 30,720 | 3,203 | 11,390 (0.37) | 3,203 | 1.018 | 9.3 | 31.6 | 82.9 | 62% |  |
| isp_ad | ASM | 01 | 30,720 | 2,823 | 10,159 (0.33) | 2,570 (-9.0%) | 1.010 | 7.9 | 27.8 | 83.5 | 67% |  |
| isp_ad | ASM | 02 | 30,720 | 2,443 | 9,141 (0.30) | 2,443 | 1.016 | 7.1 | 25.0 | 83.7 | 70% |  |
| isp_ad | ASM | 03 | 30,720 | 2,476 | 9,618 (0.31) | 2,436 (-1.6%) | 1.015 | 7.2 | 26.4 | 83.4 | 68% |  |

s(k) is the seconds of greedy, setup included, to reach k points. Saved = 1 − s(k_stop) / s(k₁₀). Live s(k_stop) is the stopped re-run, which includes the stop's own per-step check.

### FPR, recall and AUROC: full ASO against early stop

#### mvtec_ad, α = 0.1

| Category | Setting | k (per seed) | FPR | Recall | Image AUROC | Reading |
|---|---|---|---|---|---|---|
| hazelnut | full ASO | 2,501, 2,267, 2,319 | 0.025 (0.000–0.053) | 0.990 (0.986–1.000) | 0.999 (0.999–1.000) | |
| hazelnut | early stop | 2,501, 2,267, 2,292* | 0.025 (0.000–0.053) | 0.990 (0.986–1.000) | 0.999 (0.999–1.000) | |
| hazelnut | Δ (early − full) | 1 of 3 changed | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | not resolved (Δ = 0 on every seed), AUROC flat |
| screw | full ASO | 1,632, 1,547, 1,608 | 0.046 (0.020–0.059) | 0.700 (0.655–0.756) | 0.931 (0.925–0.935) | |
| screw | early stop | 1,632, 1,547, 1,608 | 0.046 (0.020–0.059) | 0.700 (0.655–0.756) | 0.931 (0.925–0.935) | |
| screw | Δ (early − full) | 0 of 3 changed | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | identical by construction |

#### mvtec_ad, α = 0.05

| Category | Setting | k (per seed) | FPR | Recall | Image AUROC | Reading |
|---|---|---|---|---|---|---|
| hazelnut | full ASO | 2,501, 2,267, 2,319 | 0.005 (0.000–0.015) | 0.976 (0.943–1.000) | 0.999 (0.999–1.000) | |
| hazelnut | early stop | 2,501, 2,267, 2,292* | 0.005 (0.000–0.015) | 0.976 (0.943–1.000) | 0.999 (0.999–1.000) | |
| hazelnut | Δ (early − full) | 1 of 3 changed | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | not resolved (Δ = 0 on every seed), AUROC flat |
| screw | full ASO | 1,632, 1,547, 1,608 | 0.020 (0.000–0.030) | 0.538 (0.479–0.655) | 0.931 (0.925–0.935) | |
| screw | early stop | 1,632, 1,547, 1,608 | 0.020 (0.000–0.030) | 0.538 (0.479–0.655) | 0.931 (0.925–0.935) | |
| screw | Δ (early − full) | 0 of 3 changed | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | identical by construction |

#### isp_ad, α = 0.1

| Category | Setting | k (per seed) | FPR | Recall | Point recall | Image AUROC | Reading |
|---|---|---|---|---|---|---|---|
| LSM_2 | full ASO | 2,646, 3,118, 2,949 | 0.048 (0.020–0.075) | 0.948 (0.938–0.969) | 0.848 (0.818–0.909) | 0.988 (0.979–0.994) | |
| LSM_2 | early stop | 2,646, 3,061*, 2,949 | 0.050 (0.025–0.075) | 0.948 (0.938–0.969) | 0.848 (0.818–0.909) | 0.987 (0.979–0.993) | |
| LSM_2 | Δ (early − full) | 1 of 3 changed | +0.0017 (+0.0000 to +0.0050) | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | -0.0001 (-0.0004 to +0.0000) | not resolved, AUROC flat |
| LSM_1 | full ASO | 3,206, 3,012, 3,203 | 0.077 (0.060–0.105) | 0.670 (0.621–0.737) | 0.500 (0.413–0.609) | 0.902 (0.886–0.915) | |
| LSM_1 | early stop | 3,206, 3,012, 3,203 | 0.077 (0.060–0.105) | 0.670 (0.621–0.737) | 0.500 (0.413–0.609) | 0.902 (0.886–0.915) | |
| LSM_1 | Δ (early − full) | 0 of 3 changed | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | identical by construction |
| ASM | full ASO | 2,823, 2,443, 2,476 | 0.052 (0.050–0.055) | 0.514 (0.270–0.676) | 0.439 (0.195–0.634) | 0.943 (0.929–0.952) | |
| ASM | early stop | 2,570*, 2,443, 2,436* | 0.053 (0.050–0.055) | 0.532 (0.270–0.689) | 0.463 (0.195–0.659) | 0.944 (0.929–0.952) | |
| ASM | Δ (early − full) | 2 of 3 changed | +0.0017 (+0.0000 to +0.0050) | +0.0180 (+0.0000 to +0.0405) | +0.0244 (+0.0000 to +0.0488) | +0.0008 (+0.0000 to +0.0024) | not resolved, AUROC flat |

#### isp_ad, α = 0.05

| Category | Setting | k (per seed) | FPR | Recall | Point recall | Image AUROC | Reading |
|---|---|---|---|---|---|---|---|
| LSM_2 | full ASO | 2,646, 3,118, 2,949 | 0.022 (0.010–0.040) | 0.913 (0.885–0.948) | 0.747 (0.667–0.848) | 0.988 (0.979–0.994) | |
| LSM_2 | early stop | 2,646, 3,061*, 2,949 | 0.022 (0.010–0.040) | 0.913 (0.885–0.948) | 0.747 (0.667–0.848) | 0.987 (0.979–0.993) | |
| LSM_2 | Δ (early − full) | 1 of 3 changed | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | -0.0001 (-0.0004 to +0.0000) | not resolved, AUROC flat |
| LSM_1 | full ASO | 3,206, 3,012, 3,203 | 0.015 (0.010–0.020) | 0.488 (0.379–0.579) | 0.275 (0.152–0.370) | 0.902 (0.886–0.915) | |
| LSM_1 | early stop | 3,206, 3,012, 3,203 | 0.015 (0.010–0.020) | 0.488 (0.379–0.579) | 0.275 (0.152–0.370) | 0.902 (0.886–0.915) | |
| LSM_1 | Δ (early − full) | 0 of 3 changed | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | identical by construction |
| ASM | full ASO | 2,823, 2,443, 2,476 | 0.020 (0.005–0.035) | 0.149 (0.041–0.243) | 0.146 (0.049–0.244) | 0.943 (0.929–0.952) | |
| ASM | early stop | 2,570*, 2,443, 2,436* | 0.020 (0.005–0.035) | 0.149 (0.041–0.243) | 0.146 (0.049–0.244) | 0.944 (0.929–0.952) | |
| ASM | Δ (early − full) | 2 of 3 changed | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | +0.0008 (+0.0000 to +0.0024) | not resolved, AUROC flat |

#### isp_ad, α = 0.02

| Category | Setting | k (per seed) | FPR | Recall | Point recall | Image AUROC | Reading |
|---|---|---|---|---|---|---|---|
| LSM_2 | full ASO | 2,646, 3,118, 2,949 | 0.012 (0.000–0.035) | 0.865 (0.802–0.948) | 0.606 (0.424–0.848) | 0.988 (0.979–0.994) | |
| LSM_2 | early stop | 2,646, 3,061*, 2,949 | 0.012 (0.000–0.035) | 0.865 (0.802–0.948) | 0.606 (0.424–0.848) | 0.987 (0.979–0.993) | |
| LSM_2 | Δ (early − full) | 1 of 3 changed | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | -0.0001 (-0.0004 to +0.0000) | not resolved, AUROC flat |
| LSM_1 | full ASO | 3,206, 3,012, 3,203 | 0.005 (0.005–0.005) | 0.189 (0.000–0.326) | 0.080 (0.000–0.130) | 0.902 (0.886–0.915) | |
| LSM_1 | early stop | 3,206, 3,012, 3,203 | 0.005 (0.005–0.005) | 0.189 (0.000–0.326) | 0.080 (0.000–0.130) | 0.902 (0.886–0.915) | |
| LSM_1 | Δ (early − full) | 0 of 3 changed | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | identical by construction |
| ASM | full ASO | 2,823, 2,443, 2,476 | 0.012 (0.005–0.015) | 0.068 (0.014–0.122) | 0.057 (0.024–0.073) | 0.943 (0.929–0.952) | |
| ASM | early stop | 2,570*, 2,443, 2,436* | 0.012 (0.005–0.015) | 0.068 (0.014–0.122) | 0.057 (0.024–0.073) | 0.944 (0.929–0.952) | |
| ASM | Δ (early − full) | 2 of 3 changed | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | +0.0000 (+0.0000 to +0.0000) | +0.0008 (+0.0000 to +0.0024) | not resolved, AUROC flat |

Mean (min–max) over seeds; Δ is paired per seed. * marks a seed whose k\*_es differs from k\*; the other seeds use the `aso` bank itself (identical by construction). Image level only. τ is refitted on each early-stopped bank's own `calib` scores; it came out unchanged in every changed run at every target.

### Readings

1. **(a) Setup saved.** Greedy stops at 0.30–0.51 of k₁₀, and ASO's real setup time falls by 49–70%:
   - hazelnut 22.9–23.3 s → 11.4–11.8 s;
   - screw 15.2 s → 6.1 s;
   - ISP-AD 82.9–87.2 s → 25.0–32.4 s.

   The live re-runs take 12.1 s against 11.8 s recorded (hazelnut) and 32.6 s against 32.4 s (LSM_1), so the stop's own check costs under 3%. Greedy still runs 3–4 times past k\* (k\*/k_stop = 0.26–0.33): that is the price of the certificate.
2. **(b) k\* is unchanged in 11 of 15 runs.** It is within 2% in 3 runs (hazelnut seed 03 −1.2%, ASM seed 03 −1.6%, LSM_2 seed 02 −1.8%) and 9.0% smaller in one (ASM seed 01: 2,570 against 2,823). Every miss is smaller, never larger. d̂₁₀ / d₁₀ is 0.998–1.061. In every run, full ASO's k\* ≤ k_stop, as the proof says.
3. **(c) Nothing moves.** No FPR, recall or point recall moves under the A3.4 rule at any target on either dataset. AUROC is flat everywhere (largest |mean Δ| 0.0008, ASM), so every row reads "not resolved" or "identical by construction", as expected with 1–2 changed runs per category.
   - A prefix bank can only raise a score, and τ did not change, so the early-stopped banks only add flags. Their counts move only at α = 0.1 on ISP-AD:
     - ASM seed 01: +1 false alarm (10 → 11 of 200) and +3 detected defects (44 → 47 of 74, 2 of them point defects: 20 → 22 of 41);
     - ASM seed 03: +1 defect (50 → 51, a point defect);
     - LSM_2 seed 02: +1 false alarm (4 → 5).
   - At α = 0.05 and 0.02, and on MVTec AD at every target, no count changes.
   - Image scores change for 6 of 301 rows (hazelnut seed 03), 33 of 446 (LSM_2 seed 02), 150 of 424 (ASM seed 01) and 33 of 424 (ASM seed 03), by at most 5.5%, 5.1%, 11.2% and 8.2%.
4. **(d) What ASO really costs at setup.** The main tables' `aso` "Setup s" (P3.1: 3.6 s hazelnut, 2.1 s screw; A3.4: 7.4–9.2 s ISP-AD) is s(k\*), the time to reach k\*. ASO cannot stop there, because it only knows k\* after running greedy to k₁₀. Its real cost is s(k₁₀) = `aso_search_s`: 23.1 s, 15.2 s and 83.5–85.4 s (category means), as much as `m10` itself. The certified stop roughly halves that on MVTec AD and cuts it to about a third on ISP-AD. The main tables are left as they are; the write-up (5.1) should quote both numbers.
5. **(e) Limits.**
   - Image level only: no heatmaps were written for the early-stopped banks, so there is no pixel AUROC or PRO.
   - Timings are CPU greedy on one Mac, as every bank was built.
   - 15 runs, 4 of them changed.
   - The ½ fit window was chosen on these same 15 support curves (before any metric), so k\*_es's agreement with k\* is in-sample. The guarantee k\* ≤ k_stop is not: it is a proof. The stop certifies where k\* lies, not that k\*_es = k\*, which depends on the extrapolated d̂₁₀.

## Stress tests (P4.1)

**Question.** A threshold τ fitted on clean calibration images promises FPR ≤ α with 95% confidence, as long as new good images come from the same conditions. Factory conditions drift. How much drift does the promise survive, and do smaller memory banks lose it sooner?

**How it is measured.**
- MVTec AD, every category, memory setting and seed. The `eval_normal` and `test` images are perturbed (brightness, contrast, blur, JPEG; five severities each, `configs/experiments/stress.yaml`) and scored with the clean run's memory bank (P3.4): `argus stress-run --dataset mvtec_ad`, which needs the images under `$ARGUS_DATA_DIR` and skips folders already done. Then `argus stress-report --dataset mvtec_ad --category <c>` per category.
- τ is the clean run's, read from its threshold file and never refitted. Severity 0 is the clean run itself.
- At every severity: FPR and recall with 95% Wilson intervals, as mean and min–max over seeds.

**Tables** (`artifacts/results/stress/{dataset}/{category}/`, shown on the Results page):

| File | Content |
|---|---|
| `stress_alpha{α}.csv` | One row per perturbation, severity and setting: FPR and recall, mean over seeds with range and CI envelope. |
| `stress_alpha{α}_seeds.csv` | The same per seed, with τ. |
| `stress_alpha{α}_breaks.csv` | Per perturbation and setting: the first severity where mean FPR exceeds α, and where even the lowest per-seed Wilson lower bound is above α (clearly breaks). Empty when the promise holds at every severity. |
| `stress_alpha{α}.md` | The breaks table as perturbation × setting, for this write-up. |

**Runs.** 480 stress folders (2 categories × 4 settings × 3 seeds × 4 perturbations × 5 severities), all passing `argus check-scores`, scored on the Mac (MPS) from the A3.1 banks. Levels: brightness and contrast factor 0.9, 0.8, 0.7, 0.6, 0.5; Gaussian blur radius 0.5, 1, 2, 3, 4 px at the original resolution; JPEG quality 90, 70, 50, 30, 10. Figures: `docs/figures/stress_mvtec_ad_{hazelnut,screw}_alpha{0.1,0.05}.png` (`make figures`).

**First severity at which mean FPR exceeds the target** ("clearly" = even the lowest per-seed Wilson lower bound is above it; "holds to 5" = never):

### hazelnut, target 10%

| Perturbation | m100 | m10 | m1 | aso |
|---|---|---|---|---|
| blur | 5 | 5 | 5 | 5 |
| brightness | holds to 5 | holds to 5 | holds to 5 | holds to 5 |
| contrast | holds to 5 | holds to 5 | holds to 5 | holds to 5 |
| jpeg | 4 (clearly 4) | 4 (clearly 4) | 4 (clearly 4) | 4 (clearly 4) |

### hazelnut, target 5%

| Perturbation | m100 | m10 | m1 | aso |
|---|---|---|---|---|
| blur | holds to 5 | holds to 5 | holds to 5 | holds to 5 |
| brightness | holds to 5 | holds to 5 | holds to 5 | holds to 5 |
| contrast | holds to 5 | holds to 5 | holds to 5 | holds to 5 |
| jpeg | 4 (clearly 5) | 4 (clearly 4) | 4 (clearly 4) | 4 (clearly 4) |

### screw, target 10%

| Perturbation | m100 | m10 | m1 | aso |
|---|---|---|---|---|
| blur | 3 (clearly 4) | 4 (clearly 4) | 3 (clearly 4) | 3 (clearly 4) |
| brightness | 5 (clearly 5) | 5 (clearly 5) | 4 | 4 (clearly 5) |
| contrast | 5 | 5 | 5 | 5 |
| jpeg | 4 (clearly 4) | 4 (clearly 4) | 4 (clearly 4) | 4 (clearly 4) |

### screw, target 5%

| Perturbation | m100 | m10 | m1 | aso |
|---|---|---|---|---|
| blur | 3 (clearly 4) | 4 (clearly 4) | 3 (clearly 4) | 3 (clearly 4) |
| brightness | 5 | 5 | 5 | 4 |
| contrast | 5 | 5 | 5 | 5 |
| jpeg | 4 (clearly 5) | 4 (clearly 4) | 4 (clearly 4) | 4 (clearly 4) |

**Readings.**
1. **The promise fails as a cliff, not a slope.** Up to a point FPR stays at its clean level, then it jumps. JPEG at quality 50 leaves every setting at or below 4.6% FPR (10% target); at quality 30 FPR is 0.29–0.94 on hazelnut and 0.30–0.44 on screw, and at quality 10 every good part is flagged (FPR 1.00). Screw under blur holds at radius 1 px (≤ 5.0%) and breaks at radius 2 px (0.14–0.16; `m10` 0.096), then reaches 0.69–0.83 at 3 px. A calibrated τ gives no warning before the cliff: the measured FPR one step earlier looks healthy.
2. **Which drift matters depends on the part.** Brightness and contrast down to half never break hazelnut; on screw they break only at the last one or two levels (brightness 0.5: FPR 0.22–0.30; contrast 0.5: 0.13–0.22 at the 10% target). Blur breaks hazelnut only at radius 4 px and only at the 10% target (FPR 0.12–0.16), but screw already at 2 px, where its thin thread edges blur away. JPEG breaks both at quality 30.
3. **Smaller banks do not consistently break earlier.** The first-break severity is the same for all four settings in most cells. Where it differs, the order is mixed: on screw blur, `m10` exceeds at severity 4 while `m100`, `m1` and ASO exceed at 3; on screw brightness at 10%, `m1` and ASO exceed at 4 and the others at 5. Beyond the first break, size does change how badly it fails in one case: hazelnut JPEG quality 30, FPR 0.29 (`m100`), 0.51 (`m10`), 0.94 (`m1`) and 0.91 (ASO). So memory size mostly costs recall at the clean operating point (see the MVTec AD section), not the severity at which drift breaks the FPR promise.
4. **Recall rises as FPR breaks, and that is not good news.** On screw at the 10% target, recall goes from 0.60–0.84 clean to 0.95–0.99 at blur radius 3 px and 1.00 at radius 4 px: the perturbation raises every score, so defects are flagged along with the good parts. Recall under drift must be read together with FPR.
5. **What it means for deployment.** The guarantee is only as good as the match between calibration and production images. A JPEG setting or focus change of the size tested here invalidates τ outright, so a line needs monitoring of image quality (or of the score distribution of known-good parts) and recalibration after any imaging change, whatever the memory size.


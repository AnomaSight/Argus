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

## Stress tests (P4.1) — draft, no real runs yet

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

**What to read off.**
1. Which perturbations break the promise at all, and at what severity.
2. Whether the order across settings is consistent: a smaller bank that exceeds α at a lower severity than `m100` for the same perturbation, across perturbations, is evidence that memory size costs robustness, not only accuracy.
3. Recall at the same severities: drift that raises good images' scores usually raises defects' too, so recall can rise while FPR breaks.

On MVTec AD the FPR intervals are about 8–9 points wide (protocol, "Precision limit"), so "exceeds" at a single severity is weak evidence on its own; "clearly breaks" and a consistent order across perturbations are what the conclusions rest on.

*Results: pending P3.4 score files.*

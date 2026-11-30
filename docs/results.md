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


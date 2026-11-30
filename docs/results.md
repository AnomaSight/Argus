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
1. **The FPR promise holds in every cell.** No seed's measured FPR is above its target in any of the 48 (category, setting, seed, target) runs: the highest is 0.059 at 10% (screw) and 0.050 at 5% (screw m100). Every per-seed Wilson lower bound is below the target, so nothing even suggests a breach. The measured FPRs mostly sit well under α (hazelnut at 5%: 0.5–1.0%), as the Wilks rule's conservatism predicts (docs/report.md, "Calibration").
2. **Hazelnut: memory size changes nothing visible.** Image AUROC is 0.999–1.000, pixel AUROC 0.985–0.986 and PRO 0.94–0.95 at every size, down to the 1% bank (6 MB against 613 MB, 5.5× faster per image). Recall at the cut-off is 0.94–1.00 everywhere, with seed ranges that overlap. A null result, reported as protocol rule 5 asks.
3. **Screw: AUROC hides what memory costs at the operating point.** From 100% to 10% memory, image AUROC moves by 0.004 (0.967 → 0.963) and pixel AUROC not at all, but recall at the 10% target drops by 0.10 (0.838 → 0.742), with non-overlapping seed ranges (0.765–0.891 against 0.731–0.748). At 1% memory, AUROC falls by 0.05 (to 0.917) while recall falls by 0.24 (to 0.597). The same ordering holds at the 5% target (0.639 → 0.611 → 0.501), with wider seed ranges.
4. **ASO lands between 10% and 1% on screw.** It keeps 1.2–1.3% of the full bank and gets recall 0.700 at the 10% target and 0.538 at 5% (AUROC 0.931). On hazelnut every size is already at the ceiling, so ASO's choice (1.5%) costs nothing there. ASO's automatic size is cheap (6 MB, 2 s of search), but on screw it gives up recall that the 10% bank keeps.
5. **Screw's recall is seed-sensitive.** At the 5% target, m100's recall ranges 0.454–0.739 across seeds, against an image AUROC range of 0.960–0.975. With m = 100, τ is the second-largest calibration score, so one calibration image moves the cut-off, and on screw, where defects and goods overlap, that moves recall. More calibration images would tighten this.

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

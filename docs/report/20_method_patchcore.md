# Method: data and the PatchCore pipeline

This section describes the data, how each image is given a role, and the detector that turns an image into a score. The memory settings and ASO follow in `21_method_memory_aso.md`, and how the cut-off τ (the score above which an image is flagged as a defect) is set is in `22_method_calibration.md`. Every rule here was fixed in `docs/experiment_protocol.md` before the first score file existed.

## Datasets

Both datasets give only photos of good products for training, and photos of real defects, with pixel masks, for testing. That is the setting of normal-only anomaly detection: the detector learns what normal looks like and flags whatever is far from it.

**MVTec AD** (Bergmann et al., 2019) is the standard benchmark for this kind of method. We use two of its categories.
- **Hazelnut** has many training images (391), which leaves room to hold some out for calibration. PatchCore already ranks its test images almost perfectly, so memory size may change nothing visible here.
- **Screw** is the category where shrinking memory hurt most in the ASO paper: image AUROC fell from 98.7 to 98.0 (Kamiya et al., 2026, Table 1 and Table 2). Image AUROC is the probability that a randomly chosen defect image scores above a randomly chosen good one, from 0.5 (guessing) to 1 (perfect); it needs no cut-off. It gives the memory study a chance to show an effect.

We do not use more categories because of the split rules, not compute. Each category needs 100 calibration images and at least 100 good images to measure the false-positive rate on. Most MVTec AD categories have only about 200–280 training images and 20–30 good test images. Meeting both rules would leave them a much smaller memory bank than hazelnut and screw, which would confound a study of memory size.

**ISP-AD** (Krassnig and Gruber, 2026) is real factory data from three imaging modalities, LSM-2, LSM-1 and ASM. Deng (2026) used it to test a distribution-free cut-off with full-memory PatchCore, so it lets us compare with a published operating point. We use only its unsupervised archive (Zenodo record 14911043, version 1.0). Counting the download turned up two things that shaped the design.
- **Deng's defect column is points and area, not points and total.** Deng's Table 1 lists defects as "point / all", but every "all" value equals the number of area-defect images. The real totals are 96, 95 and 74, and Deng's recall denominators, 99, 138 and 123 over three seeds, confirm 33, 46 and 41 point defects.
- **There are too few training goods.** Deng's design needs 650 normal images per modality, but `train/good` holds only 401 for LSM-2 and 500 for ASM. We therefore pool each modality's train and test goods and draw every normal role from that pool.

## Splits

Every image gets one role (contract C1 in `docs/architecture.md`):
- **support** images build the memory bank;
- **calib** images are used only to fit the cut-off τ;
- **eval_normal** images are good images used only to measure the false-positive rate;
- **test** images are the original test set: goods and defects on MVTec AD, and defects only on ISP-AD.

| Dataset | Category | Normal pool | Support | Calib | Eval normal | FPR normals | Test defects (point) |
|---|---|---|---|---|---|---|---|
| MVTec AD | hazelnut | 391 | 200 | 100 | 91 | 131 | 70 |
| MVTec AD | screw | 320 | 160 | 100 | 60 | 101 | 119 |
| ISP-AD | LSM-2 | 783 | 300 | 150 | 200 | 200 | 96 (33) |
| ISP-AD | LSM-1 | 5,148 | 300 | 150 | 200 | 200 | 95 (46) |
| ISP-AD | ASM | 2,416 | 300 | 150 | 200 | 200 | 74 (41) |

The normal pool is a category's `train/good` on MVTec AD and its `train/good` plus `test/good` on ISP-AD. The pool is sorted by image name and shuffled with a seeded random generator; the first images become support, the next calib and the next eval_normal, and the rest are unused. We use Deng's three seeds, 20260801–20260803, on both datasets, so each category has three splits. The test set is the same for every seed.

- **What FPR is measured on.** On MVTec AD, the false-positive rate (FPR, the share of good images flagged as defects) is measured on eval_normal plus the original test goods (40 for hazelnut, 41 for screw). On ISP-AD it is measured on eval_normal only, 200 images, exactly as in Deng. Pooled goods not drawn in a seed (133, 4,498 and 1,766) stay unused: adding them would break the comparison with Deng and give the modalities uneven precision.
- **Why calibration and evaluation goods are alike.** Every normal role comes from the same pool, so calibration and evaluation images are exchangeable. That is what the distribution-free cut-off needs. On ISP-AD a large share of each role comes from `test/good` (about 80% for ASM, 50% for LSM-2 and 30% for LSM-1), in proportion to the pool.
- **Why these sizes.** With 100 calibration images, MVTec AD supports FPR targets of 10% and 5% at 95% confidence, which need at least 29 and 59 images. A 2% target needs 149, which MVTec AD cannot spare, so it is run on ISP-AD only, where there are 150.
- **The precision limit.** FPR is coarse at any split we can afford. At a true FPR of 5%, the 95% Wilson interval (Wilson, 1927), a standard confidence interval for a proportion, is about 8 points wide with 131 normals ([2.6%, 10.6%]) and about 9 points with 101 ([2.1%, 11.1%]). With 200 normals on ISP-AD it is [2.7%, 9.0%]. A per-seed FPR difference of a few points between memory settings therefore cannot be resolved on MVTec AD, and ISP-AD is the more precise test.

## The PatchCore pipeline

PatchCore (Roth et al., 2022) describes each image as a grid of patch features from a frozen pretrained network, stores the features of good images in a memory bank, and scores a new image by how far its patches are from the bank. Our pipeline follows the official code, with two choices of our own, stated below.

1. **Preprocessing.** MVTec AD uses PatchCore's preset: resize to 256, then centre-crop to 224. ISP-AD uses Deng's: resize to 256 × 256 with no crop. Both normalise with ImageNet's mean and standard deviation.
2. **Features.** A WideResNet-50-2 (Zagoruyko and Komodakis, 2016) with torchvision's ImageNet weights, frozen. We take layers 2 and 3, average each patch over its 3 × 3 neighbourhood, upsample layer 3 to layer 2's grid, and pool the concatenation to 1,024 dimensions. This gives a 28 × 28 grid of patches at 224 pixels and 32 × 32 at 256, that is 784 and 1,024 patches per image.
3. **Memory bank.** The features of every support patch: 156,800 for hazelnut, 125,440 for screw and 307,200 for each ISP-AD modality. The memory settings shrink this bank (`21_method_memory_aso.md`).
4. **Score.** Each patch's score is its Euclidean distance to its single nearest memory patch (k = 1), found by exact search in float32. We use no approximate search, because the cut-off relies on exact scores. The image score is the largest patch score.
5. **Heatmap.** Patch scores are upsampled bilinearly to the input size and smoothed with a Gaussian of σ = 4.

**No neighbourhood reweighting.** PatchCore's paper optionally rescales the image score by how isolated the matched memory patch is (its Eq. 7). We do not, on either dataset. One scoring rule then covers both datasets, and it matches Deng's setup, which uses the plain largest distance.

**A float16 feature cache.** Features depend only on the image and the feature settings, so each image's features are computed once and stored as float16. Every seed, split and memory setting reuses them. The detector that the demo and the stress tests call (contract C3) computes fresh features, and it rounds them to float16 exactly as the cache stores them. Without that rounding, its scores would drift from the stored scores by more than the contract allows. With it, the detector reproduces the score files exactly: on all 24 check runs, for all four memory settings, the largest relative difference between detector and file is 0 (`artifacts/checks/a3*_detector_vs_file_*.json`).

## Reproducing official PatchCore

Before the study, we checked that our PatchCore reproduces the published WideResNet-50 numbers on MVTec AD. If it did not, every later result would be suspect. This check is kept apart from the study (fair-test rule 6): it uses every `train/good` image as support (hazelnut 391 images, 306,544 patches; screw 320 images, 250,880 patches), scores the original test set, and keeps a 10% greedy coreset (`21_method_memory_aso.md`) on the three seeds. We compare image AUROC with the official code's own results file (amazon-science/patchcore-inspection at commit `fcaa92f`, WideResNet-50, 224 pixels, 10% coreset). The pass band, fixed before the run, is ±1 point.

| Category | Ours, 10% coreset, mean (min–max) over 3 seeds | Official, 10% coreset | Difference | Verdict |
|---|---|---|---|---|
| hazelnut | 1.0000 (1.0000–1.0000) | 1.0000 | +0.0000 | PASS |
| screw | 0.9816 (0.9793–0.9834) | 0.9877 | −0.0061 | PASS |

Source: `artifacts/baseline/results/baseline_summary.csv`, the `m10` rows.

- **Hazelnut matches exactly.** Image AUROC is 1.0000 on every seed, like the official model, and pixel AUROC over all test images is 0.9868 against the official 0.9868.
- **Screw is 0.61 points below the official value,** inside the band. Our full-memory bank on screw reaches 0.9861 (one seed), so part of the gap is the coreset. The rest may come from our greedy sampler, which differs from the official one in two valid ways: one seeded random start instead of starting from the mean distance to several random points, and a Gaussian random projection instead of a randomly initialised linear layer. That cannot be tested without running the official code.
- **Squared or plain distances do not matter.** The official code ranks by squared Euclidean distances, and we use plain ones. Squaring keeps the ranking, so image AUROC is identical.

The full baseline tables, with pixel AUROC and PRO, are in `docs/results.md`, "Baseline check (A2.7)".

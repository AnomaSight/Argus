# Experiment protocol

Every rule of the study, fixed before any score file exists (task 0.5). The datasets, splits and downloads come first (0.4, A1.1, A1.2); the method, calibration, metrics and fair-test rules follow from "Memory settings" on. Contracts C1–C5 in `docs/architecture.md` give the file formats; this file says what is run and how it is judged.

**The study in one line:** for each dataset, category and seed, build one PatchCore memory bank at four sizes, fit a distribution-free threshold on held-out good images, and check whether the promised false-positive rate still holds and what recall it costs as memory shrinks.

## Datasets, categories and split sizes (0.4)

Configs: `configs/datasets/mvtec_ad.yaml` and `configs/datasets/isp_ad.yaml`. Roles follow contract C1. Both datasets use Deng's three seeds, 20260801–20260803.

| Dataset | Category | Train good | Support | Calib | Eval normal | Test good | FPR normals | Test defects |
|---|---|---|---|---|---|---|---|---|
| MVTec AD | hazelnut | 391 | 200 | 100 | 91 | 40 | 131 | 70 |
| MVTec AD | screw | 320 | 160 | 100 | 60 | 41 | 101 | 119 |
| ISP-AD | LSM-2 | 401 | 300 | 150 | 200 | 382 ᵃ | 200 | 96 (33 point) |
| ISP-AD | LSM-1 | 3,678 | 300 | 150 | 200 | 1,470 ᵃ | 200 | 95 (46 point) |
| ISP-AD | ASM | 500 | 300 | 150 | 200 | 1,916 ᵃ | 200 | 74 (41 point) |

"FPR normals" counts every good image FPR is measured on (C1): on MVTec AD, `eval_normal` plus the original test goods; on ISP-AD, `eval_normal` only.

ᵃ ISP-AD counts are from the A1.1 download. C1 pools each modality's train and test goods before drawing the 650 split images, because LSM-2 and ASM have fewer than 650 train goods. Test goods are therefore not added to FPR normals, and pooled goods not drawn in a seed are unused. See "Downloaded counts (A1.1)" below.

**Why these MVTec AD categories.**
- **Hazelnut** has many training images (391), which leaves room to hold some out for calibration. But PatchCore already reaches 100% image AUROC on it, so memory size may change nothing visible.
- **Screw** is added because it is the clearest category where shrinking memory hurt in the ASO paper (about −0.7 AUROC). It gives the memory sweep a chance to show an effect.
- **Why not more:** the split rules, not compute, limit the choice. Each category needs 100 calibration images and at least 100 FPR normals, and most MVTec AD categories have only about 200–280 training images and 20–30 good test images. Meeting both rules would leave them a much smaller memory bank than hazelnut and screw, which would confound a study of memory size. Adding categories would mean lowering calibration to 59 images and dropping the 10% target on MVTec AD.

**Why these split sizes.**
- **Calibration:** 100 calibration images everywhere on MVTec AD. That supports the 10% and 5% FPR targets at 95% confidence, which need at least 29 and 59 images. The 2% target needs 149, which MVTec AD's training sets cannot spare, so it is run on ISP-AD only.
- **Support:** the rest of each training set is shared between support and evaluation normals. Hazelnut keeps the plan's starting point of 200 support images. Screw keeps half its training set (160) as support, since a smaller memory is exactly what hurts it.
- **The ≥ 100 rule:** both categories have at least 100 FPR normals (131 and 101), meeting the 0.4 requirement.
- **PatchCore baseline:** support is not the full training set, so AUROC on these splits may sit slightly below the papers' numbers. The paper-comparison baseline (A2.7) is run on the full training set separately.

**Precision limit.** FPR on MVTec AD is coarse at any split we can afford. At a true FPR of 5%, the 95% Wilson interval is about 8 points wide with 131 normals ([2.6%, 10.6%]) and about 9 points with 101 ([2.1%, 11.1%]). Moving more images from support to evaluation would hardly narrow this. Per-seed FPR differences between memory settings smaller than a few points therefore cannot be resolved on MVTec AD. ISP-AD, with 200 evaluation normals ([2.7%, 9.0%]) and three seeds, is the more precise test.

**ISP-AD** copies Deng's design exactly (Table 1): per modality, 300 support, 150 calibration and 200 evaluation normals, plus every real defect in `test`. This allows a direct comparison with Deng's 100%-memory results before adding 10%, 1% and ASO.
- **Normal images (counted in A1.1):** the split needs 650 per modality. `train/good` alone has 401 (LSM-2), 3,678 (LSM-1) and 500 (ASM); with `test/good` added, 783, 5,148 and 2,416.
- **Deng's defect column (resolved in A1.1):** Table 1's "point / all" is really points / area, so ASM's 33 is its area count, not a total below 41. Totals are 96, 95 and 74.
- **Comparing recall:** Deng's recall counts point defects only, while ours counts all defects. Point defects stay identifiable through `defect_type` for a like-for-like comparison.

**Sources.**
- **MVTec AD:** the standard split, as listed in published benchmark tables. A1.1 verifies the counts after download and fails loudly if they differ from `expected_counts`.
- **ISP-AD:** Deng, arXiv:2608.15090, Table 1.

## Downloaded counts (A1.1)

Commands: `make data-isp` and `make data-mvtec ARCHIVE=<path or URL>` (scripts in `scripts/`). Both lay the data out under `$ARGUS_DATA_DIR` (default `data/`), check the counts below with `python -m argus.data.verify`, and write `.argus_source.json` (archive, hash, counts, date) next to the data. Rerunning skips anything already present and verified.

### ISP-AD

Source: Zenodo record 14911043, v1.0, CC BY-NC-SA 4.0. Only `unsupervised.zip` is downloaded (425,983,226 B, MD5 `edfb54cb26629b53963fa08bec9e4a6b`, SHA-256 `79ccb202c034d972a1e73a55ec286ac1d689766b94eb0ea35f7b61f6c9f8ad3e`). The record's six supervised and additional archives (0.55–5.5 GB each) are not used.

| Modality (folder) | `train/good` | `test/good` | Normals (train + test) | `test/points` | `test/area` | Defects |
|---|---|---|---|---|---|---|
| LSM-2 (`LSM_2`) | 401 | 382 | 783 | 33 | 63 | 96 |
| LSM-1 (`LSM_1`) | 3,678 | 1,470 | 5,148 | 46 | 49 | 95 |
| ASM (`ASM`) | 500 | 1,916 | 2,416 | 41 | 33 | 74 |

Every defect image has a mask with the same filename under `ground_truth/{points,area}/`.

- **Folder names:** the archive's own names (`LSM_1`, `LSM_2`, `ASM`) are kept, and the config keys match them, because C1 ties `{category}` to the folder name and ISP-AD's own loaders expect these names. Prose keeps "LSM-1".
- **Not extracted:** `LSM_1/train/good_reduced/` (500 files, each a byte-identical copy of a `train/good` image, checked by CRC32; keeping both would let the same image land in two roles) and the archive's `configs/` folder (other methods' settings). `license.txt` and `changelog.txt` are kept in `data/isp_ad/`.
- **Deng's Table 1:** the "point / all" column (LSM-2 33/63, LSM-1 46/49, ASM 41/33) is really points / area: every "all" value equals the `area` folder count. The real defect totals are 96, 95 and 74. Deng's recall denominators in Table 2 (99 = 33×3, 138 = 46×3, 123 = 41×3) confirm the point counts. This also explains the apparent ASM inconsistency noted in 0.4.
- **Normal pool (C1):** Deng's split needs 650 normals per modality, but `train/good` has only 401 for LSM-2 and 500 for ASM. C1 therefore pools `train/good` and `test/good`, draws support, calibration and evaluation normals from that pool per seed, and keeps only defects in `test`. Pooled normals not drawn in a seed (133, 4,498 and 1,766) are unused, so FPR uses exactly 200 normals per modality, as in Deng. Using them as extra FPR normals was considered and rejected: it would break the comparison with Deng and make the modalities' precision uneven.

### MVTec AD

Source: the archive downloaded from mvtec.com after accepting the licence (CC BY-NC-SA 4.0). MVTec does not publish checksums, so the script checks file counts against `configs/datasets/mvtec_ad.yaml` and records the archive's SHA-256 so both laptops can confirm they used the same file. Only the configured categories are extracted.

| Category | `train/good` | `test/good` | Test defects | Defect types |
|---|---|---|---|---|
| hazelnut | 391 | 40 | 70 | crack 18, cut 17, hole 18, print 17 |
| screw | 320 | 41 | 119 | manipulated_front 24, scratch_head 24, scratch_neck 25, thread_side 23, thread_top 23 |

Verified on the full archive `mvtec_anomaly_detection.tar.xz` (5,264,982,680 B, SHA-256 `cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d`). The totals are enforced from the config. The per-type breakdown is printed but not enforced, and it matched the usual MVTec AD split exactly. Every defect image has its `ground_truth/{type}/{id}_mask.png`.

- The archive has no wrapper folder: the categories, `license.txt` and `readme.txt` sit at the top level, and each category folder also carries its own `license.txt` and `readme.txt`, which are kept.
- The archive stores folders and files as owner read-only (`r-x`, `r--`). The script makes the extracted tree owner-writable, otherwise it could not be moved into place or cleaned up.

## Split manifests (A1.2)

`make splits` writes the contract C1 manifests to `artifacts/splits/{dataset}/{category}/seed{n}.csv`, and `make check-splits` validates them. `artifacts/` is not committed, so each machine regenerates them. A machine has the same splits as everyone else when its files match the hashes below; `argus splits` prints the first 12 characters of each hash.

**Algorithm** (`argus.data.splits`). The category must first pass the A1.1 count check. Its normal pool (MVTec AD: `train/good`; ISP-AD: `train/good` plus `test/good`, per C1) is sorted by `image_id`, and `numpy.random.default_rng(seed).permutation` orders it. The first `support`, the next `calib` and the next `eval_normal` entries take those roles. The rest of the pool is unused, and every test image goes in `test`.

Generated with numpy 2.5.5 (Python 3.14). numpy guarantees the bit stream of `default_rng`'s generator but not that `Generator` methods such as `permutation` give the same output in every version (NEP 19). If the hashes differ on another machine, compare numpy versions first. `tests/test_splits.py` pins a golden manifest hash so CI catches such a change.

| Dataset | Category | Seed | Support | Calib | Eval normal | Test | SHA-256 |
|---|---|---|---|---|---|---|---|
| mvtec_ad | hazelnut | 20260801 | 200 | 100 | 91 | 110 | `b019c4449de52f2dccac24b9e7802ac341bcb2f3ef3b6ee1582640c6365606bc` |
| mvtec_ad | hazelnut | 20260802 | 200 | 100 | 91 | 110 | `fbabf50ba3e300c35049a10133a38804e364455326f3775c0c1d171fc8e3bf69` |
| mvtec_ad | hazelnut | 20260803 | 200 | 100 | 91 | 110 | `641c0bdf9d9677ac78564af75e19d4c7e738118c2612e5fdffc8814f7486349f` |
| mvtec_ad | screw | 20260801 | 160 | 100 | 60 | 160 | `bdd7d9ebc689caae5a244f7744db7ead60b7e67c9154af90e0495d00626a4194` |
| mvtec_ad | screw | 20260802 | 160 | 100 | 60 | 160 | `8646cc7aa2eba7953d9ce91bcbaeea7228e7207acfcdf38581c0c24c2a48b81a` |
| mvtec_ad | screw | 20260803 | 160 | 100 | 60 | 160 | `93c41f0b2330020a462106fe9d5f138de2e50770f23a50a3d8bd4fd0071ebc9a` |
| isp_ad | LSM_2 | 20260801 | 300 | 150 | 200 | 96 | `4778ae89fdeb5d43e88b77c4208dfe7a30a8b94aa7782f214c71a9f490a92640` |
| isp_ad | LSM_2 | 20260802 | 300 | 150 | 200 | 96 | `4637f94f3e1c087ee15aca85573cc6df372b8e0f91a154f42ea83cd19ae2b15a` |
| isp_ad | LSM_2 | 20260803 | 300 | 150 | 200 | 96 | `8ba817c55f25a325ceff44b0fb5a807b1e5fdacdef7cc94e8e1d711a2b97b976` |
| isp_ad | LSM_1 | 20260801 | 300 | 150 | 200 | 95 | `dac6b65fecc43b0e9d93a267da62c00822650c6a75449afe1d008d103cd86f89` |
| isp_ad | LSM_1 | 20260802 | 300 | 150 | 200 | 95 | `c34e5d6804e8d7d087aa759a0a1851c5972f34daaaceb2221b8eb733e8ebfe95` |
| isp_ad | LSM_1 | 20260803 | 300 | 150 | 200 | 95 | `78f7bb41438571cf9c947d09fedb4c4337aa20787d78c7061ef975c726d766da` |
| isp_ad | ASM | 20260801 | 300 | 150 | 200 | 74 | `de08678eef4a16f0a134619c08ca85e072ac1c7beeae960576cc7510fe900a5a` |
| isp_ad | ASM | 20260802 | 300 | 150 | 200 | 74 | `45a25a00d9db09735b42814efbb758ac9f4046ba5c7e9c35a2f38b0ea0bdccae` |
| isp_ad | ASM | 20260803 | 300 | 150 | 200 | 74 | `090740b7878d7321938157b391c06c227f9fb446c3d3fc600ae638a9154f5eb0` |

`test` is identical across seeds: MVTec AD's whole original test set (hazelnut 40 good + 70 defect, screw 41 + 119), and ISP-AD's defects only (points + area). Because ISP-AD draws from the pooled goods, a large share of its 650 split images come from `test/good`: about 80% for ASM, 50% for LSM-2 and 30% for LSM-1, in proportion to the pool. Every role is drawn from the same pool, so calibration and evaluation normals stay exchangeable, which is what the Wilks threshold needs.

## Memory settings and what is held fixed

The memory setting is the only thing that changes within a dataset. Four settings per run (C2 `{setting}`):

| Setting | Memory bank |
|---|---|
| `m100` | Every support patch, no sampling. |
| `m10` | The first 10% of the greedy coreset order. |
| `m1` | The first 1% of the same order. |
| `aso` | The first k* patches of the same order, k* chosen by ASO. |

- **One greedy run per (dataset, category, seed).** Greedy k-centre selection on a seeded random projection to 128 dimensions, run to 10% and recording the order and the coverage distance d(k) at every step (A2.1). `m1` and `aso` are prefixes of that order, so the three sampled banks are nested and differ only in size.
- **ASO (A2.2).** k* minimises √(k̃² + d̃²) over 1 ≤ k ≤ k₁₀, with both axes rescaled to [0, 1] (min-max): k̃ = (k − 1) / (k₁₀ − 1) and d̃ = (d(k) − d(k₁₀)) / (d_first − d(k₁₀)), where d_first is the first finite d (d(2), since d(1) = ∞). ASO therefore picks a size of at most 10%. This is not the paper's Eq. 6 as written (d̃ = d(k) / d(k₁₀)), which on our curves picks about half of the 10% bank (k*/k₁₀ ≈ 0.56 hazelnut, 0.47 screw) instead of the paper's reported 0.168 and 0.130; min-max gives 0.15 and 0.13 (see the change log). `aso(..., normalisation="d10")` keeps Eq. 6 for comparison. The normalisation is fixed here; it is not tuned on any result.
- **Held fixed for every setting:**
  - Backbone: WideResNet-50-2 with torchvision's ImageNet weights (`IMAGENET1K_V1`), frozen.
  - Features: layers 2 and 3, 3 × 3 local average, layer 3 upsampled to layer 2's grid, pooled to 1,024 dimensions (A1.3). 28 × 28 patches at 224 input, 32 × 32 at 256.
  - Preprocessing: MVTec AD uses the `patchcore` preset (resize 256, centre-crop 224); ISP-AD uses `deng` (resize to 256 × 256, no crop), as in Deng.
  - Search: exact Euclidean nearest neighbour in float32 (A1.5). No approximate search, because calibration relies on exact scores.
  - Score: each patch's distance to its single nearest memory patch; the image score is the largest patch score. No neighbourhood reweighting (PatchCore's Eq. 7), on both datasets, so one scoring rule covers both and matches Deng's setup.
  - Heatmap: patch scores upsampled bilinearly to input size, then Gaussian smoothing with σ = 4.
  - Support images: the C1 `support` role. The paper-comparison baseline on the full training set (A2.7) is a separate sanity check and is not part of the study.

### ASO early stopping (A4.3, optional side study)

ASO needs d(k) up to k₁₀ before it knows k\*, so its real setup cost is greedy to k₁₀ (`aso_search_s`), not the time to reach k\* (`setup_s`). This side study stops greedy as soon as the running curve proves that k\* is already behind it. The rule was fixed before any FPR, recall or AUROC of an early-stopped bank was computed (`argus.memory.aso.CertifiedStop` and `aso_early_stop`).

- **The rule (no free parameter):**
  1. Run greedy as usual. At each step k ≥ 2, update U(k) = min over j ≤ k of √(k̃(j)² + (d(j) / d_first)²), with k̃ = (k − 1) / (k₁₀ − 1) from the known k₁₀ = int(0.1 N) and d_first = d(2).
  2. **Stop at the first k with U(k) ≤ k̃(k).** If there is none before k₁₀, run to k₁₀; full ASO is then the special case.
  3. **Estimate d₁₀:** fit log d(k) = a + b·log k by least squares over k ∈ [⌊k_stop / 2⌋, k_stop]; d̂₁₀ = min(exp(a + b·log k₁₀), d(k_stop)), which must be > 0.
  4. **k\*_es** = the min-max argmin over 1 ≤ k ≤ k_stop with d(k₁₀) replaced by d̂₁₀ (ties to the smaller k, R(1) = ∞).
- **Why the stop is certified:** d̃ under min-max decreases in the unknown d₁₀ ∈ [0, d(k)], so d(j) / d_first bounds it from above and U(k) bounds the true minimum of R over 1..k from above. Every later j has R(j) ≥ k̃(j) > k̃(k). So at k_stop, full ASO's k\* ≤ k_stop, and the selection order up to it is known. The issue's relative-slope threshold is not used: it has a free threshold and window to tune, and it says nothing about where k\* lies.
- **The study's `aso` setting is unchanged.** Early stopping is not a fifth setting: no bank is rebuilt, and `bank.py`, the pipeline and the main tables do not change.
- **The comparison** (`scripts/aso_early_stop.py`), per (dataset, category, seed):
  - **Curves and costs,** from the recorded `greedy.npz` (a stopped run is a prefix of the recorded one): k\*, k_stop, k\*_es, d̂₁₀ / d₁₀, and setup time s(k\*), s(k_stop) and s(k₁₀) = `aso_search_s` from the recorded CPU seconds. One run per dataset is re-run live on the CPU with the stop, and its order and d must equal the recorded prefix.
  - **The early-stopped bank** is `m10`'s first k\*_es patches (`m10` is stored in selection order), scored on the run's non-support rows with the study's scoring. Where k\*_es = k\*, it is the `aso` bank, and its metrics are identical by construction.
  - **Image level only,** for every target the run supports: τ from `calib` scores only (`fit_threshold`), then FPR on `label = 0` rows of `eval_normal` and `test`, recall on `label = 1` rows of `test`, point recall on ISP-AD, and image AUROC on the same rows. No pixel metrics. Kept out of the main tables, like rule 6's baseline.
  - **Reading:** full ASO is recomputed on the same code path and must equal `argus report`'s `aso` rows. Per category: the paired per-seed Δ (early stop − full ASO) as mean (min–max); a metric **moves** when the per-seed ranges do not overlap (the A3.4 reading rule); AUROC is flat when |mean Δ| ≤ 0.01; anything else is not resolved.

## Calibration

- **Rule (C4):** Wilks' one-sided distribution-free tolerance threshold, as in Deng. τ is the k-th smallest of the m calibration scores, with k the smallest rank for which P(Binomial(m, 1 − α) ≤ k − 1) ≥ 1 − δ. If calibration and new good images come from the same conditions, then with probability at least 1 − δ the true FPR of the rule is at most α.
- **Confidence:** δ = 0.05 (95%) everywhere.
- **Targets:** α = 10%, 5% and 2% (`configs/experiments/fpr_targets.yaml`). A target is run only where m ≥ the minimum size: 29, 59 and 149 images. MVTec AD (m = 100) therefore gets 10% and 5%; ISP-AD (m = 150) gets all three.
- **Decision rule:** an image is flagged as a defect if and only if `score > tau`, strictly, everywhere (metrics, backend, review zone).
- **What τ is fitted on:** only the `calib` scores of the same run. One τ per (dataset, category, setting, seed, target), saved as a C4 threshold file before any evaluation row is read.

## Metrics

All metrics are computed per run (setting × seed) at each target by `argus report` (P2.2).

| Metric | Rows | Notes |
|---|---|---|
| FPR, with 95% Wilson interval | Every `label = 0` row in `eval_normal` and `test` | MVTec AD: 131 (hazelnut) and 101 (screw) images; ISP-AD: 200. The primary outcome: is FPR ≤ α? |
| Recall, with 95% Wilson interval | Every `label = 1` row in `test` | On ISP-AD, recall for point defects alone is also reported, to compare with Deng, whose recall counts point defects only. |
| Image AUROC | The same rows as FPR and recall | Threshold-free ranking. ISP-AD's `test` holds only defects, so the good images come from `eval_normal`; using the same rows on MVTec AD keeps one definition. It is not the papers' test-set-only AUROC; A2.7 makes that comparison. |
| Pixel AUROC | Every pixel of every `test` image with a mask, plus test goods | Masks go through the run's preset with nearest resampling (C2). Defects without a mask are left out of both pixel metrics. |
| PRO | As pixel AUROC | MVTec AD reference definition: 8-connected regions weigh equally, integrated to pixel FPR 0.3 and divided by 0.3. |
| Bank size (MiB) | — | `bank_mb` from `run.json`. |
| Time per image (ms) | — | `ms_per_image`: preprocessed tensor to score plus heatmap, batch size 1, first 5 images excluded (C2). |
| Setup time (s) | — | `setup_s`: greedy selection time to reach the bank's size; 0 for `m100` (C2). |

## Aggregation over seeds

- Each table row is one (dataset, category, setting, target). Its metrics are the **mean over the three seeds** with the **minimum and maximum** beside it.
- The FPR and recall intervals shown are the **envelope** of the per-seed Wilson intervals (lowest lower bound, highest upper bound). Counts are not pooled across seeds, because every seed shares the same `test` images.
- Every per-seed number is published too (`*_seeds.csv`), so no result exists only as an average.
- A setting **meets** a target when its mean FPR is ≤ α. It **clearly breaks** the target when even the lowest per-seed Wilson lower bound is above α, so every seed's interval lies above the target. On MVTec AD the intervals are about 8–9 points wide (see "Precision limit"), so a difference between settings smaller than that is reported as not resolved, not as a finding.
- **Pooled over ISP-AD modalities (A3.4).** "Pooled" means the three modalities taken as one inspection system, each modality keeping its own τ.
  - **FPR, recall and point recall: pooled counts, per seed.** For each seed, false positives, flagged defects and flagged point defects are summed over the modalities, and so are the normals, defects and point defects (600, 265 and 120). The rate and its 95% Wilson interval come from those sums. Seeds are then aggregated as above: mean with min–max, and the Wilson envelope. Counts are pooled across modalities (different images), never across seeds.
  - **Image AUROC, pixel AUROC and PRO: the mean of the three modalities' values, per seed** (macro), then aggregated over seeds. Scores from different banks are on different scales, so no AUROC is computed over a mixed pool.
  - **Costs:** the mean over modalities. "Meets" and "clearly breaks" apply to pooled rows exactly as to any other row.
- **Reading a memory effect (A3.4).** For each row (a modality or pooled, at one target), each setting is compared with `m100`, and `aso` is also compared with `m1` (automatic against fixed 1%).
  - **Paired per-seed difference:** Δ_s = metric(setting, seed s) − metric(reference, seed s), for FPR, recall, point recall and image AUROC; reported as the mean Δ with its (min–max) over seeds. The banks of one seed share its split, so the differences are paired.
  - **A metric moves** when the setting's per-seed min–max range and the reference's do **not overlap**, strictly; touching ranges overlap. With three seeds this implies all three Δ_s have the same sign.
  - **AUROC is flat** when |mean Δ image AUROC| ≤ 0.01 (the 1-point band of A2.7).
  - **Hidden cost:** AUROC is flat while FPR, recall or point recall moves. These rows are marked.
  - Everything else is **not resolved**. A move of FPR that still meets the target is reported as a move that meets it, not as a break.

## Fair-test rules

1. **Everything above is fixed before the first score file.** Settings, backbone, preprocessing, ASO rule, targets, δ, metrics and aggregation do not change after results are seen. If one has to change (for example a bug fix), the change, its date and its reason go in the change log below, and every affected table is regenerated.
2. **The test set is locked in code.** `fit_threshold` only ever receives `calib` rows. Evaluation code calls `load_threshold` before it reads any `eval_normal` or `test` row and stops if the threshold file is missing or stale (C4). No τ can be fitted or refitted after looking at evaluation scores.
3. **One threshold per setting per seed per target.** No threshold is shared, picked or adjusted across settings or seeds.
4. **Nothing is tuned on evaluation or test images:** not the memory sizes, the ASO normalisation, σ, the layers or the review band.
5. **Every result is reported,** including settings that break a target, targets skipped for too few calibration images, and null results (for example no visible effect of memory on hazelnut).
6. **The paper-comparison baseline is kept apart.** A2.7 (full training set) only checks that the implementation reproduces published AUROC. Its numbers are never mixed into the study's tables.

## Stress tests (P3.4, P4.1)

- **Question:** does a τ calibrated on clean images keep its FPR promise when imaging conditions drift?
- **Data:** MVTec AD, every category, setting and seed. Only `eval_normal` and `test` images are perturbed; calibration images never are.
- **Perturbations:** brightness, contrast, Gaussian blur and JPEG compression, five severities each (`configs/experiments/stress.yaml`, P2.4). They are applied to the original image before preprocessing, and they are deterministic.
- **Scoring:** the clean run's memory bank and the clean run's τ (C2 stress folders). τ is never refitted on perturbed images.
- **Reported:** FPR and recall with Wilson intervals at every severity, the first severity where mean FPR exceeds α, the first where it clearly breaks (as defined above), and whether smaller banks break earlier.

## Review zone (A4.1)

A three-way decision (good, review, defect) with a band around τ, fitted on calibration scores only (`argus.calibration.review_zone`, rule `wilks-low-mirror-high-v1`). The rule below was written by A4.1 before any evaluation or test score of a study run was read.

- **The rule:** for one run, a target α with its τ = `fit_threshold(calib, α, δ)` (rank k, see "Calibration") and a width ratio r ≥ 1:
  - `tau_low` = the Wilks threshold at the looser target r·α on the same `calib` scores and δ: `tau_low = s(k_low)`, with k_low = `wilks_rank(m, r·α, δ)`.
  - `tau_high = tau + (tau − tau_low)`: the lower edge mirrored about τ.
  - **Verdict (C5):** `good` if `score ≤ tau_low`, `defect` if `score > tau_high`, otherwise `review`. Strict comparisons, as in C4. At r = 1 both edges equal τ, which is the two-way rule `score > tau`.
- **What it guarantees,** under the same assumption as τ (calibration and new good images are independent draws from the same conditions):
  - **G1:** good images sent straight to `defect` (`score > tau_high`) are at most **α** of good images, with probability ≥ 1 − δ. `tau_high ≥ tau`, so the edge inherits τ's guarantee.
  - **G2:** good images not auto-accepted (`score > tau_low`: `review` or `defect`) are at most **r·α**, with probability ≥ 1 − δ. This bounds the review load from good images.
  - Each holds at 95%; both together at ≥ 90% (union bound).
  - **No guarantee on defects.** Calibration holds no defects; how many misses and false alarms the band catches is what A4.2 measures.
- **Why this rule:**
  - **The lower edge is where a guarantee is possible.** τ sits at rank 96–150, so 95–149 calibration scores lie below it; k_low lands at ranks 78–150 (table below).
  - **The upper edge cannot be guaranteed by ranks at these m.** Above τ there are only 0–8 calibration scores (m − k). A stricter Wilks target α/r falls below `min_alpha(m)` (0.0295 at m = 100, 0.0198 at m = 150), so no rank supports it, in 6 of the 15 (m, α, r) cells with r ∈ {1.5, 2, 3}, and at every r for α = 2%; elsewhere it lands at most 4 ranks below the largest calibration score (rank m − 4 to m). Rank offsets above τ hit the same wall. Mirroring keeps a real band above τ, where false alarms sit, without claiming anything the data cannot support, and keeps G1.
  - **Calibration-only and scale-free.** Both edges move with any positive affine rescaling of the scores (`a·s + b`, a > 0), which matters because the memory settings change the score scale. It also matches the frontend, which shifts both edges by the same amount when the τ slider moves.
  - **Rejected:** a stricter Wilks target or rank offsets for the upper edge (degenerate, above); fixed score offsets (not scale-free); anything fitted on defects or on evaluation rows (rule 4; calibration has no defects).
- **Grid** (`configs/experiments/review_zone.yaml`): r ∈ {1, 1.5, 2, 3}, at every target of `fpr_targets.yaml` and δ = 0.05. r = 1 is the no-band row. `demo_ratio = 2` is the band the demo serves (P4.4); it is fixed here and not chosen from A4.2's results.
  - `ratio < 1` or `ratio·α ≥ 1` raises `ValueError`. A (run, α) that τ cannot support (α = 2% on MVTec AD) raises `CalibrationSizeError` and is skipped with a warning, as for τ.
  - **Degenerate cells are reported, not patched.** At m = 150, α = 2%, r = 1.5, k_low = 150 equals τ's rank, so the band is empty.
- **Ranks** (`wilks_rank`, δ = 0.05): τ's rank k → k_low at r = 1.5, 2, 3.

  | m | α | k | k_low, r = 1.5 | r = 2 | r = 3 |
  |---|---|---|---|---|---|
  | 100 (MVTec AD) | 0.10 | 96 | 92 | 87 | 78 |
  | 100 | 0.05 | 99 | 98 | 96 | 92 |
  | 150 (ISP-AD) | 0.10 | 142 | 135 | 129 | 115 |
  | 150 | 0.05 | 148 | 145 | 142 | 135 |
  | 150 | 0.02 | 150 | 150 (empty band) | 149 | 146 |

- **Files:** `argus review-zone` fits every run × target × ratio from `calib` rows only and saves `thresholds/review_alpha{α:g}_delta{δ:g}_r{r:g}.json` (C4). A4.2 calls `load_review_zone` before it reads any evaluation row (rule 2); it refuses stale files, another rule, and a τ that disagrees with the run's C4 threshold file.
- **A4.2's measures** (`band_outcome`), fixed here so nothing about how the band is judged is chosen after results exist:
  - **Rows:** normals are every `label = 0` row in `eval_normal` and `test` (the FPR rows); defects are every `label = 1` row in `test` (the recall rows). On ISP-AD the point-defect subset is reported too, as for recall.
  - **Errors at τ:** a false alarm is a normal with `score > tau` (fp); a miss is a defect with `score ≤ tau` (fn).
  - **Counts:** `fp_caught` (normals with `tau < score ≤ tau_high`), `fn_caught` (defects with `tau_low < score ≤ tau`), `normals_reviewed` and `defects_reviewed` (rows in the band), `fp_left` (normals > `tau_high`), `fn_left` (defects ≤ `tau_low`). Always `fp = fp_caught + fp_left` and `fn = fn_caught + fn_left`.
  - **Rates:** false alarms caught `fp_caught / fp`, misses caught `fn_caught / fn`, errors caught `(fp_caught + fn_caught) / (fp + fn)` (each NaN when its denominator is 0); normal and defect review rates; remaining FPR `fp_left / n_normal` and remaining miss rate `fn_left / n_defect`. Every rate over a whole group (normals or defects) has a 95% Wilson interval.
  - **Review load is reported per group as the headline,** because it does not depend on prevalence. The evaluation sets are 27–54% defects (hazelnut 70 of 201, screw 119 of 220, ISP-AD 74–96 of 274–296; table above), far more than a production line. A pooled share of all items reviewed is reported only beside it, labelled with the split's defect share.
  - **Over seeds:** mean with min–max, and the envelope of the per-seed Wilson intervals, as in "Aggregation over seeds".
- **Rule 4 applies:** the ratios, the mirroring and `demo_ratio` are fixed here and not changed after any result.
- **A4.2's analysis**, fixed before any band outcome on a real evaluation row was computed:
  - **The lock:** every run's review-zone file is loaded (`load_review_zone`) before any of its evaluation rows is read; `calib` rows are never read by the study.
  - **Rates over errors** (false alarms caught, misses caught, errors caught, and the point-defect version) are undefined for a seed with no such error. Their mean (min–max) is over the seeds where they are defined, and the number of those seeds is reported beside it. Counts are never summed across seeds.
  - **Pooled rows,** as in "Pooled over ISP-AD modalities (A3.4)": per seed, every band count is summed over the categories, each with its own zone; rates and Wilson intervals come from the sums; then seeds are aggregated as usual. They are computed for both datasets.
  - **Empirical check of the guarantees,** per row: **G1** meets when the mean remaining FPR (normals above `tau_high`) is ≤ α and clearly breaks when the lowest per-seed Wilson lower bound is above α; **G2** the same for the share of normals not auto-accepted (above `tau_low`, that is reviewed plus `fp_left`) against r·α. A break is reported as a finding.
  - **Memory comparison at a fixed r ≥ 1.5:** each setting against `m100`, and `aso` against `m1`, on misses caught, the normal review rate and the remaining miss rate; paired per-seed Δ as mean (min–max), and a **move** when the per-seed ranges do not overlap (the A3.4 reading rule).
  - **Operator illustration at a defect share p = 1%,** labelled illustrative: per 1,000 items, sent to review = 1000·((1 − p)·normal review rate + p·defect review rate); defects rescued = 1000·p·`fn_caught`/defects; false alarms avoided = 1000·(1 − p)·`fp_caught`/normals; defects still auto-accepted = 1000·p·remaining miss rate, all from the per-group mean rates. It converts the prevalence-free rates into an operator's view and is not a separate result.
  - **No best width is chosen** (rule 4): the trade-off is reported for every r, and `demo_ratio` stays 2.

## Change log

**First score file: 2026-11-29, A2.8 (#29).** `argus run` at `main` `b2cc7bd3e2c38afa1b53f31844efe9c9ec59cd3d` wrote `scores/mvtec_ad/hazelnut/{m100,m10,m1,aso}/seed20260801`. Everything above was fixed before it (rule 1). Any later change is logged below with its date and reason. The review-zone band rule (A4.1) is still to be written, before any test result is looked at.

**Review-zone band rule: 2026-11-30, A4.1 (#43).** Written at `main` `364ea25f4ee0590aa4bdf2cd81e9ad6811d7516f`. No FPR, recall, AUROC or other metric of the study's score files had been read, and no `eval_normal` or `test` score had been looked at. A2.8 and A3.1 checked structure only: `argus report` was run on temporary copies of the run folders, which were deleted afterwards. Only file layout and ranges were checked (for example that every metric cell is finite and in [0, 1], and min ≤ mean ≤ max), and no metric value was printed or read. A2.7's paper-comparison baseline (rule 6) reported image and pixel AUROC on MVTec AD's test images from separate full-training-set banks. No score distribution near any τ was examined, and the rule above was not derived from it.

Changes to this protocol after the first score file exists.

**ISP-AD pooled rows and the memory-effect reading rule: 2026-12-01, A3.4 (#38).** Added "Pooled over ISP-AD modalities (A3.4)" and "Reading a memory effect (A3.4)" under "Aggregation over seeds". Both were written before any ISP-AD `m10`, `m1` or `aso` metric was computed; those score folders (A3.3) had been checked for structure only (schema, detector against file, nesting). What had already been seen: the ISP-AD `m100` results at α = 0.1 (A3.2, `docs/results.md`); A3.2's `argus report` also computed `m100` tables at α = 0.05 and 0.02 (2026-11-30, 23:07), which no one is known to have read: their contents were never printed, they were not in any handoff tar or on Drive, the files record no access after they were written, and none of Pratyush's pushed work quotes an ISP-AD result (his key-numbers draft lists ISP-AD as pending). Arvind delegated this answer to the record above; Pratyush is asked to confirm it in the A3.4 PR. The reading rule follows the non-overlap criterion that P3.1 (#114) applied to MVTec AD after seeing its tables; it is fixed here for ISP-AD before its memory-sweep tables exist.

**Review-zone study analysis rules: 2026-12-01, A4.2 (#44).** Added "A4.2's analysis" under "Review zone (A4.1)": the lock, undefined error rates and their seed counts, pooled band rows, the empirical G1/G2 check, the memory comparison at fixed r, and the 1% operator illustration. They were written before any band outcome on a real evaluation row was computed; no review-zone file existed on a real run on Arvind's machine. The band rule, the grid (r ∈ {1, 1.5, 2, 3}, `demo_ratio` 2) and the measures themselves date from A4.1 (#111). What had already been seen: FPR and recall at τ for every run (P3.1 for MVTec AD, A3.4 for ISP-AD), so the two-way rule's false-alarm and miss counts were known in aggregate; and the demo (P4.4) shows `review` verdicts for single uploaded images with the r = 2 band. Whether anyone looked at demo verdicts beyond single images was not checked; Arvind delegated the answer, and this entry states only what is known.

**ASO early-stopping rule: 2026-12-01, A4.3 (#45, optional side study).** Added "ASO early stopping (A4.3, optional side study)" under "Memory settings". The rule and its fit window were chosen on the 15 support-set greedy curves only (`greedy.npz`: d(k) and seconds, no score). Using d(k_stop) itself as the end point gave k\* 8–18% too small on every curve, so d₁₀ is extrapolated. The fit window [⌊k_stop / 2⌋, k_stop] was chosen over [⌊3k_stop / 4⌋, k_stop] after comparing both on these curves: the ¾ window missed screw seed 01's k\* by −7%, and the ½ window matches it. Both were written before any FPR, recall or AUROC of an early-stopped bank was computed. What had already been seen: every metric of the study's `aso` setting (P3.1, A3.4, A4.2); that k\*_es equals k\* in 11 of the 15 runs, so those runs' metrics were known in advance, being the `aso` rows; and a check that a prefix-sliced `m10` bank reproduces hazelnut seed 01's `aso` and `m1` score files bit for bit, which compared scores with files and computed no metric.

Before the first score file:

- **2026-11-29, ASO normalisation (A2.2, D1): Eq. 6 as written → min-max on both axes.** Measured on support-set greedy curves only (no score file existed). With Eq. 6, k*/k₁₀ was 0.563 / 0.591 / 0.577 on hazelnut and 0.474 / 0.473 / 0.478 on screw (seeds 20260801–03), against ASO Table 2's 0.168 and 0.130; an official-style sampler, all 391 hazelnut train images and no projection left it unchanged (0.54–0.56). Min-max gives 0.160 / 0.145 / 0.148 and 0.130 / 0.123 / 0.128, which is k* ≈ 1.3–1.6% of the support patches, the auto-sized setting the study plans to compare (about 1–1.7%, about 86% below `m10`). Chosen because it matches the paper's reported sizes; not tuned on any evaluation or test score. WRN-101 and the paper's 10 trials remain untested.
- **2026-11-29, "clearly breaks" (P4.1): "a seed's" → "the lowest per-seed" Wilson lower bound above α.** Wording fix so the protocol matches the stress tables and the Results page, which mark a clear break only when every seed's interval lies above the target. Decided before any score file; no result involved.

# Method: memory settings and ASO

The study's one varied factor is the size of PatchCore's memory bank. This section explains how the four sizes are built, how ASO chooses its size automatically, what that choice really costs, and an early-stopping rule we added for it (task A4.3). The pipeline itself is in `20_method_patchcore.md`.

## Four memory settings from one greedy run

A full memory bank keeps every support patch, which makes it large and slow to search. PatchCore (Roth et al., 2022) shrinks it with a **greedy coreset**: a smaller set of patches chosen so that every stored patch has a chosen one nearby. Greedy selection starts from one random patch and repeatedly adds the patch that is farthest from all patches chosen so far. To make this fast, distances are computed on a random projection of the features to 128 dimensions; the projection is used only to choose, and the bank keeps the original 1,024-dimensional features.

For each dataset, category and seed we run greedy **once**, up to 10% of the support patches (k₁₀), and record the order in which patches are picked. The four settings are then:

| Setting | Memory bank |
|---|---|
| `m100` | every support patch, no sampling |
| `m10` | the first 10% of the greedy order |
| `m1` | the first 1% of the same order |
| `aso` | the first k\* patches of the same order, with k\* chosen by ASO (below) |

Because the three sampled banks are prefixes of one order, they are **nested**: each smaller bank is contained in every larger one, and they differ only in size. With exact nearest-neighbour search, a patch's distance to a smaller bank can never be lower than to a larger one, so no image can score lower with less memory. We checked this chain on every image of all 15 (category, seed) runs with exact comparisons, and found 0 violations (`artifacts/checks/a33_nesting_mvtec_ad.md` and `a33_nesting_isp_ad.md`).

| Category | Support patches | `m10` | `m1` | `aso` k\*, three seeds | k\* as a share of the bank |
|---|---|---|---|---|---|
| hazelnut | 156,800 | 15,680 | 1,568 | 2,267–2,501 | 1.45–1.60% |
| screw | 125,440 | 12,544 | 1,254 | 1,547–1,632 | 1.23–1.30% |
| LSM-2 | 307,200 | 30,720 | 3,072 | 2,646–3,118 | 0.86–1.01% |
| LSM-1 | 307,200 | 30,720 | 3,072 | 3,012–3,206 | 0.98–1.04% |
| ASM | 307,200 | 30,720 | 3,072 | 2,443–2,823 | 0.80–0.92% |

Sources: `artifacts/results/aso_early_stop/{dataset}_curves.csv` (support patches, k₁₀ and k\*), the nesting checks (`m1`) and the run summaries in `artifacts/checks/` (shares).

**On ISP-AD, `aso` and `m1` are near-duplicates.** ASO lands within a few per cent of the 1% bank, so the two share most of their patches and give identical scores for 38–93% of images, against 20–40% on MVTec AD (nesting checks). Any difference between them on ISP-AD is small by construction. That is a finding about ASO's sizing on this data, not a bug.

## ASO: choosing the memory size automatically

PatchCore's official code always keeps 10%. ASO (Kamiya et al., 2026) instead picks a size per product from the greedy run itself. At step k of greedy, let d(k) be the distance at which the k-th patch is picked, that is, the largest distance from any unchosen patch to its nearest chosen one. It measures how much of normal appearance is still uncovered. d(k) only falls as k grows: quickly at first, then slowly. ASO scales both axes and picks the point of the curve closest to the ideal corner of "few patches and no gap" (the paper's Eqs. 5–8). With both axes scaled to run from 0 to 1, as we use it:

$$\tilde k = \frac{k-1}{k_{10}-1}, \qquad \tilde d = \frac{d(k) - d(k_{10})}{d(2) - d(k_{10})}, \qquad R(k) = \sqrt{\tilde k^2 + \tilde d^2},$$

and k\* is the smallest k that minimises R(k) over 1 ≤ k ≤ k₁₀ (d(1) is infinite, since the first patch has nothing to be near).

**Why not the paper's scaling as written.** The paper's Eq. 6 divides k by k₁₀ and d(k) by d(k₁₀). We tried that first, on the support curves alone. It kept 0.563, 0.591 and 0.577 of the 10% bank on hazelnut's three seeds and 0.474, 0.473 and 0.478 on screw's, against the paper's reported 0.168 and 0.130 (Kamiya et al., 2026, Table 2). Dividing by d(k₁₀) leaves every scaled gap at 1 or more, so the curve never approaches the corner and the chosen point slides far along it. Changing the sampler, using all of hazelnut's training images or dropping the projection did not close the difference. Scaling both axes from 0 to 1 gives 0.160, 0.145 and 0.148 on hazelnut and 0.130, 0.123 and 0.128 on screw, matching the paper's reported sizes. This decision was made on 2026-11-29 from the shape of the support curves only, before any score file existed, and is logged in the protocol's change log. We cannot confirm which scaling the authors' code uses: it is not public, and we have not tested their WideResNet-101 backbone or their 10 trials.

> Figure pending (P4.2): `aso_isp_ad_{LSM_2,LSM_1,ASM}.png` — the scaled curve R(k) with k\* marked, three seeds per modality. The MVTec AD versions exist: `docs/figures/aso_mvtec_ad_hazelnut.png` and `aso_mvtec_ad_screw.png`.

## What ASO really costs at setup

ASO makes inspection faster, because it searches a small bank. It does not make setup faster. The main tables report each bank's setup time as the seconds of greedy selection needed to reach its size; for `aso` that is s(k\*), the time to reach k\*. But ASO only knows k\* once greedy has reached k₁₀, because the scaling needs d(k₁₀). Its real setup cost is therefore s(k₁₀), the same as building `m10`.

| Category | s(k\*), the tables' "Setup s" | s(k₁₀), ASO's real cost |
|---|---|---|
| hazelnut | 3.6 | 23.1 |
| screw | 2.1 | 15.2 |
| LSM-2 | 8.5 | 85.4 |
| LSM-1 | 9.2 | 84.3 |
| ASM | 7.4 | 83.5 |

Seconds, mean over 3 seeds, greedy on the CPU of one laptop; source `artifacts/results/aso_early_stop/{dataset}_curves.csv`. The existing results tables are left as they are; this is the number to quote for ASO's setup.

## Stopping greedy early, with a guarantee

Can greedy stop as soon as the curve has said enough? The catch is that d(k₁₀) is unknown until the end. But k₁₀ is known from the start (10% of the support patches), so k̃ is known at every step, and the unknown d(k₁₀) lies somewhere between 0 and the current d(k). The scaled gap d̃ only shrinks as d(k₁₀) grows, so d(j)/d(2) is an upper bound on it. That gives a running upper bound on the best R seen so far:

$$U(k) = \min_{j \le k} \sqrt{\tilde k(j)^2 + \left(d(j)/d(2)\right)^2}.$$

Every later point has R(j) ≥ k̃(j) > k̃(k). So at the first k where U(k) ≤ k̃(k), full ASO's k\* is guaranteed to lie at or before it, whatever d(k₁₀) turns out to be. Greedy stops there, at k_stop. The rule has no free parameter, and it costs one comparison per step.

The stop certifies where k\* lies, not its exact value, because the scaling still needs d(k₁₀). We estimate it by fitting a straight line to log d(k) against log k over the second half of the run, k_stop/2 to k_stop, and extrapolating to k₁₀ (clipped so it is not above d(k_stop)). k\* is then chosen as usual, over 1 to k_stop, with that estimate. The fit window was chosen by comparing it with a three-quarter window on the 15 support curves only. The rule and the comparison that judges it were committed to the protocol (commit `ab3d355`, 2026-12-01) before any FPR or recall of an early-stopped bank was computed.

**Results** (`artifacts/results/aso_early_stop/`):
- **Greedy stops at 0.30–0.51 of k₁₀,** and ASO's real setup time falls by 49–70%: from 23.1 to 11.6 seconds on hazelnut, from 15.2 to 6.1 on screw, and from 83.5–85.4 to 26.4–31.8 on ISP-AD (means over 3 seeds per category). A live re-run with the stop switched on took 12.1 seconds against 11.8 recorded (hazelnut, seed 01) and 32.6 against 32.4 (LSM-1, seed 01), and picked exactly the recorded prefix.
- **Full ASO's k\* was at or before k_stop in all 15 runs,** as the proof says. The stop still comes well after k\*: on hazelnut seed 01, k\* = 2,501 and k_stop = 8,005.
- **The estimated k\* equals full ASO's in 11 of 15 runs.** It is smaller in the other 4: by 1.2% (hazelnut, seed 03), 1.6% (ASM, seed 03), 1.8% (LSM-2, seed 02) and 9.0% (ASM, seed 01).
- **Nothing moves.** For the 4 changed runs we scored the smaller banks and compared them with full ASO under the study's reading rule. No FPR, recall or point recall moves at any target, and image AUROC is flat everywhere (the largest mean difference is 0.0008, on ASM). τ came out unchanged in every changed run. Since a smaller prefix bank can only raise scores, the early-stopped banks only add flags: at the 10% target, ASM seed 01 gained 1 false alarm and 3 detected defects.

**Limits of this side study.** It is image-level only (no heatmaps were written for the early-stopped banks). The timings are CPU greedy on one laptop. It covers 15 runs, only 4 of which changed. The fit window was chosen on these same 15 support curves, so the estimate's agreement with full ASO is in-sample; the guarantee that k\* ≤ k_stop is not, because it is a proof. Early stopping is not one of the study's memory settings, and the `aso` setting is unchanged.

> Figure pending (P4.2, optional): `aso_setup_time.png` — s(k\*), s(k_stop) and s(k₁₀) per run.

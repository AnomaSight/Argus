# Final report: "Detecting Unseen Defects by Learning What's Normal"

Arvind Kaushik and Pratyush Garg, Faculty of Technology, University of Delhi.

The report is written in Markdown, one file per section, so the two authors' pull requests do not conflict. It can be turned into PDF or Word later with pandoc, by passing the section files in the order of the outline below (`pandoc 00_abstract.md 10_introduction.md … references.md -o report.pdf`).

`docs/results.md` is the appendix: it holds every full table that the sections summarise. `docs/experiment_protocol.md` holds the rules and their change log.

## Outline

| Order | File | Section | Owner | Status |
|---|---|---|---|---|
| 1 | `00_abstract.md` | Abstract | unassigned | not started |
| 2 | `10_introduction.md` | Introduction: the problem, the question, the contributions | unassigned | not started |
| 3 | `11_related_work.md` | Related work (can condense the Sem 1 literature review) | unassigned | not started |
| 4 | `20_method_patchcore.md` | Method: datasets and splits, the PatchCore pipeline, the reproduction check | Arvind (5.1) | draft |
| 5 | `21_method_memory_aso.md` | Method: memory settings, ASO, ASO's setup cost and early stopping | Arvind (5.1) | draft |
| 6 | `22_method_calibration.md` | Method: calibration (Wilks) and sample-size planning | Pratyush (5.2) | not started |
| 7 | `40_results_isp_ad.md` | Results: ISP-AD, the reproduction of Deng and the memory sweep | Arvind (5.1) | draft |
| 8 | `41_results_mvtec_ad.md` | Results: MVTec AD | Pratyush (5.2) | not started |
| 9 | `42_results_review_zone.md` | Results: the human review band, both datasets | Arvind (5.1) | draft |
| 10 | `43_results_stress.md` | Results: stress tests | Pratyush (5.2) | not started |
| 11 | `50_demo.md` | The demo | Pratyush (5.2) | not started |
| 12 | `60_discussion.md` | Discussion | unassigned | not started |
| 13 | `61_limitations.md` | Limitations (can gather the sections' "Limits" lists) | unassigned | not started |
| 14 | `70_conclusion.md` | Conclusion | unassigned | not started |
| 15 | `references.md` | References | shared | started (5.1's entries) |

The layout was proposed in 5.1 (#51) and agreed with Pratyush. Datasets and splits are part of Arvind's method section (A1.1 and A1.2 were his). The unassigned sections are to be split between the authors later.

## Shared rules

**Numbers.**
- Every number in a section is copied from a file, never retyped from memory or from `docs/results.md` prose. Allowed sources:
  - `artifacts/results/**` (preferred) and `artifacts/checks/**`;
  - `docs/experiment_protocol.md`, for design constants (split sizes, seeds, ranks, targets);
  - the papers, for their reported values, with table and page.
- Every number is registered in `numbers_5.1.csv` (Arvind) or `numbers_5.2.csv` (Pratyush), with columns `id, file, text_as_written, value, source, locator, note`.
  - `source` is the file path, relative to the repo root.
  - `locator`, for a CSV: `row: col=value&col=value; column: name`, optionally `; agg: min|max|mean|sum|count|absmax` (over the matching rows; `row: all` matches every row) and `; scale: 100` (for percentages). For anything else, or for a number the checker cannot read from one CSV (a difference of two cells, a count over two files): a short human locator (a table heading, a JSON key, a page), which makes the row "check by hand".
- `python scripts/check_report_numbers.py docs/report/numbers_5.1.csv` reads every CSV-sourced cell, rounds it the way the text is written and compares; it lists every number in the registered files that is not registered, and prints the other rows as "check by hand". It exits 1 on a mismatch or an unregistered number. It is 5.6's starting point.
- **Ignored by the checker:** headings, list numbers, figure, table, equation and section numbers, years, seeds, arXiv ids, numbers inside names (`m100`, `LSM_2`, `WRN-50`, `A3.4`), inline code, math (`$…$`) and links.
- **Rounding:** rates to 3 decimals, or as percentages to 1 decimal, as the source table shows; counts exact; times to 1 decimal. Wherever a mean appears, say "mean (min–max) over 3 seeds".

**Figures.** Figures come from P4.2 (`scripts/make_figures.py`, Pratyush) and are cited by file name from `docs/figures/`. Nobody else draws figures, so the style stays consistent. Until a figure exists, a section writes `> Figure pending (P4.2): <file name> — <what it shows>`.

**Tables.** At most 2–3 compact tables per section. The full tables stay in `docs/results.md`, the appendix, which a section links to.

**Claims.**
- Use the protocol's words: "meets", "clearly breaks", "moves", "flat", "not resolved". Something is an effect only when the pre-registered rule flags it.
- Gains are reported as gains. An explanation for a result is offered as a hypothesis unless something tested it.
- State the order of events plainly: which rules were written before which results (with the commits), and what had been seen when.
- Deng (arXiv:2608.15090) is a preprint, not peer-reviewed.
- No recommended review-band width and no "best memory size" beyond what the tables show.

**Citations.** Author–year in the text, for example (Roth et al., 2022), with full entries in `references.md`. Each entry is taken from the paper itself; a detail that could not be confirmed is marked `[check]`.

**Style.** Plain English, short sentences, active voice. Define each term at first use (FPR, recall, AUROC, τ, Wilks, coreset, k\*, review band). Formulas in `$…$` only where needed. Match the tone of the Sem 1 literature review. Aim for about 1,200–1,800 words per section, plus tables.

## Figures these sections need (for P4.2)

Proposed names follow `make_figures.py`'s pattern. Status as of 2026-12-01.

| File (in `docs/figures/`) | What it shows | From | Used in | Status |
|---|---|---|---|---|
| `memory_isp_ad_pooled_alpha0.1.png` | FPR, recall, point recall and image AUROC against memory setting, pooled over the three ISP-AD modalities, with seed ranges and the target line | `artifacts/results/isp_ad/memory_sweep_pooled_alpha0.1.csv` | `40_results_isp_ad.md` | pending: `make_figures.py` globs only per-category CSVs |
| `memory_isp_ad_{LSM_2,LSM_1,ASM}_alpha0.1.png` | The same per modality | `artifacts/results/isp_ad/{modality}/memory_sweep_alpha0.1.csv` | `40_results_isp_ad.md` | pending: the function exists, not yet run on ISP-AD |
| `aso_isp_ad_{LSM_2,LSM_1,ASM}.png` | ASO's min-max curve R(k) with k\* marked, three seeds | `artifacts/banks/isp_ad/*/aso/seed*/aso_curve.csv` | `21_method_memory_aso.md` | pending: the function exists, not yet run on ISP-AD |
| `aso_mvtec_ad_{hazelnut,screw}.png` | The same on MVTec AD | `artifacts/banks/mvtec_ad/*/aso/seed*/aso_curve.csv` | `21_method_memory_aso.md` | exists |
| `review_zone_{mvtec_ad,isp_ad}_pooled_alpha0.1.png` | Misses caught and false alarms caught against the normal review rate, for r = 1 → 3, one line per memory setting | `artifacts/results/review_zone/{dataset}/review_zone_alpha0.1.csv` | `42_results_review_zone.md` | pending: no function yet |
| `aso_setup_time.png` (optional) | s(k\*), s(k_stop) and s(k₁₀) per run | `artifacts/results/aso_early_stop/{dataset}_curves.csv` | `21_method_memory_aso.md` | pending: no function yet |

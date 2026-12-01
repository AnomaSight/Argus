# Final number check (5.6)

Run on 2026-12-01 against `main` at `cefb8db` plus the 5.5 review fixes, on Pratyush's
laptop.

## What was run

| Step | Command | Result |
|---|---|---|
| Rebuild the MVTec AD tables from the 24 score files | `make report DATASET=mvtec_ad` | done |
| Compare them with the tables pasted in `docs/results.md` | `make compare` | hazelnut, 10% and 5% targets: **identical** |
| Re-run the ASO early-stop study on MVTec AD | `python scripts/aso_early_stop.py --dataset mvtec_ad` | full ASO equals `argus report`'s `aso` rows to 1e-12. A re-score at k\* is bit-identical. Early stop changes 1 of 6 runs (hazelnut seed 03: 2,292 against 2,319, 1.2% smaller), and nothing moves. All of this as `21_method_memory_aso.md` says. |
| Check 5.2's register | `python scripts/check_report_numbers.py docs/report/numbers_5.2.csv` | 133 rows: 45 verified, 88 by hand, **0 problems** |
| Check 5.1's register | `python scripts/check_report_numbers.py docs/report/numbers_5.1.csv` | 404 rows: 205 verified, 165 by hand, 34 not checkable here (below) |

## The 34 rows not checkable on this laptop

None of them is a wrong number. Each has a reason it could not be checked here.
- **24 rows** read `artifacts/results/aso_early_stop/isp_ad_*`, which needs the ISP-AD feature
  cache. That cache is on Arvind's machine only. On his machine the register passes with 0
  problems (#130).
- **9 rows** read `artifacts/baseline/results/baseline_summary.csv` (A2.7, run on Arvind's
  Colab). I checked all 9 by hand against `docs/results.md`, "Baseline check (A2.7)":
  306,544 and 250,880 patches, hazelnut 1.0000, screw 0.9816 (0.9793–0.9834) against the
  official 0.9877, hazelnut pixel AUROC 0.9868, and screw full memory 0.9861. All match.
- **1 row** (s21-075) is a timing: the live greedy re-run with early stop took 12.1 s on
  Arvind's laptop and 7.1 s on this one. It is CPU time on different machines, so the
  difference is expected. The report's 12.1 s stays, because it is measured on the same
  machine as the 11.8 s recorded run it is compared with.

## Verdict

Every number in `docs/report/` has a source. The regenerated MVTec AD tables match the
report. The ISP-AD numbers pass on the machine that holds their artifacts.

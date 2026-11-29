# Results

Numbers in this file come only from `artifacts/results/`, written by `argus report` (P2.2) and `argus stress-report` (P4.1). The rules behind them are in `docs/experiment_protocol.md`. Sections without real runs yet hold the method and the table layout only.

## Stress tests (P4.1) — draft, no real runs yet

**Question.** A threshold τ fitted on clean calibration images promises FPR ≤ α with 95% confidence, as long as new good images come from the same conditions. Factory conditions drift. How much drift does the promise survive, and do smaller memory banks lose it sooner?

**How it is measured.**
- MVTec AD, every category, memory setting and seed. The `eval_normal` and `test` images are perturbed (brightness, contrast, blur, JPEG; five severities each, `configs/experiments/stress.yaml`) and scored with the clean run's memory bank (P3.4).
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

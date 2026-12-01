# Stress tests: does the promise survive drift?

**Setup.** Every evaluation image of every run was perturbed (brightness and contrast ×0.9 to
×0.5, Gaussian blur 0.5–4 px, JPEG quality 90 to 10; five levels each) and scored with the clean
run's bank and τ, never refitted: 480 runs, all passing the C2 checker (`argus stress-run`,
P3.4; `argus stress-report`, P4.1). Full tables: docs/results.md, "Stress tests (P4.1)".
Figures: `docs/figures/stress_mvtec_ad_{hazelnut,screw}_alpha{0.1,0.05}.png`.

**Findings.**
1. **The promise fails as a cliff, not a slope.** JPEG quality 50 keeps FPR at or below 4.6%
   (10% target); quality 30 flags 29–94% of good hazelnuts and 30–44% of good screws; quality 10
   flags every good part. Screw holds at 1 px of blur and breaks at 2 px. The step before each
   break looks healthy, so the measured FPR gives no warning.
2. **Which drift matters depends on the part.** Brightness and contrast down to half never break
   hazelnut and break screw only at the strongest levels; blur breaks screw at 2 px but hazelnut
   only at 4 px.
3. **Smaller banks do not break earlier.** The first-break severity is the same for all memory
   sizes in most cells, and the exceptions go both ways. Memory size costs clean recall, not drift
   robustness.
4. **Rising recall under drift is not good news**: it rises only because everything is flagged.

**Beyond the rig.** The same held-out photos placed on another background (white, wood) are
flagged 100% of the time, as is another object; screw photos mirrored, rotated by 90°, zoomed in
by 25% or given a colour cast are flagged 88–100%. PatchCore learns this rig's images, background
and pose included: it is not a general "is this part broken" model, and a deployment must
recalibrate after any change to the camera, lighting or fixture (`scripts/real_world_check.py`;
docs/key_numbers.md, section 5).

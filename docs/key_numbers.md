# Key numbers (MVTec AD): for slides and the write-up

Every number below is computed from the saved result files, not typed by hand:
`artifacts/results/mvtec_ad/` (`argus report`, `argus spatial-lift`), `artifacts/results/stress/`
(`argus stress-report`), `artifacts/results/real_world/` (`scripts/real_world_check.py`), and the
per-image scores in `artifacts/scores/` for the counts. The full tables and method are in
`docs/results.md`. Scope: MVTec AD only; ISP-AD (A3.2–A3.4) and the review-zone study (A4.2)
are in `docs/results.md` and `docs/report/`. The MVTec AD and stress numbers passed Arvind's
review at G3 (#114, #116).

## The setup in one line each

- **Data:** MVTec AD hazelnut and screw (real factory photos, one fixed camera rig). Per seed:
  hazelnut 200 support (the memory bank's good images), 100 calibration, 131 good + 70 defective
  for evaluation; screw 160 support, 100 calibration, 101 good + 119 defective.
- **Model:** PatchCore, WideResNet-50 features, nearest-neighbour distance to a memory bank of
  good patches. Memory kept: 100%, 10%, 1%, or ASO's automatic size (1.2–1.6%).
- **Cut-off τ:** Wilks' rule on the 100 calibration scores, 95% confidence. With 100 images,
  τ = 96th of 100 scores for a 10% target and 99th of 100 for 5%; a 2% target needs at least
  149 images, so it is not run on MVTec AD.
- **Runs:** 2 objects × 4 memory sizes × 3 seeds = 24 runs, each scored at 2 targets.

## Implementation check (Arvind, A2.7): matches the published PatchCore

Image AUROC on the standard full-training setup: hazelnut 1.000 (official 1.000), screw 0.982
(official 0.988, inside the 1-point pass band). Source: `docs/results.md`, baseline section.

## 1. Main results: what happens at the calibrated cut-off

| Object | Memory | Target | Good parts flagged (FPR) | Defects caught (recall) | False alarms / seed | Missed defects / seed | Image AUROC | Pixel AUROC | PRO | Bank | ms / image |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hazelnut | 100% | 10% | 3.8% (0.8%–5.3%) | 99.5% (98.6%–100.0%) | 5.0 of 131 | 0.3 of 70 | 1.000 | 0.986 | 0.941 | 612.5 MB | 207 |
| hazelnut | 10% | 10% | 2.8% (0.8%–4.6%) | 99.0% (97.1%–100.0%) | 3.7 of 131 | 0.7 of 70 | 0.999 | 0.986 | 0.944 | 61.2 MB | 53 |
| hazelnut | 1% | 10% | 2.8% (1.5%–3.8%) | 100.0% (100.0%–100.0%) | 3.7 of 131 | 0.0 of 70 | 0.999 | 0.985 | 0.945 | 6.1 MB | 37 |
| hazelnut | ASO | 10% | 2.5% (0.0%–5.3%) | 99.0% (98.6%–100.0%) | 3.3 of 131 | 0.7 of 70 | 0.999 | 0.986 | 0.946 | 9.2 MB | 38 |
| hazelnut | 100% | 5% | 0.8% (0.0%–1.5%) | 97.1% (95.7%–98.6%) | 1.0 of 131 | 2.0 of 70 | 1.000 | 0.986 | 0.941 | 612.5 MB | 207 |
| hazelnut | 10% | 5% | 1.0% (0.0%–2.3%) | 98.1% (97.1%–100.0%) | 1.3 of 131 | 1.3 of 70 | 0.999 | 0.986 | 0.944 | 61.2 MB | 53 |
| hazelnut | 1% | 5% | 0.8% (0.0%–1.5%) | 94.3% (90.0%–98.6%) | 1.0 of 131 | 4.0 of 70 | 0.999 | 0.985 | 0.945 | 6.1 MB | 37 |
| hazelnut | ASO | 5% | 0.5% (0.0%–1.5%) | 97.6% (94.3%–100.0%) | 0.7 of 131 | 1.7 of 70 | 0.999 | 0.986 | 0.946 | 9.2 MB | 38 |
| screw | 100% | 10% | 5.0% (5.0%–5.0%) | 83.8% (76.5%–89.1%) | 5.0 of 101 | 19.3 of 119 | 0.967 | 0.992 | 0.960 | 490.0 MB | 194 |
| screw | 10% | 10% | 4.3% (3.0%–5.9%) | 74.2% (73.1%–74.8%) | 4.3 of 101 | 30.7 of 119 | 0.963 | 0.992 | 0.960 | 49.0 MB | 51 |
| screw | 1% | 10% | 4.0% (3.0%–5.0%) | 59.7% (50.4%–68.9%) | 4.0 of 101 | 48.0 of 119 | 0.917 | 0.980 | 0.915 | 4.9 MB | 38 |
| screw | ASO | 10% | 4.6% (2.0%–5.9%) | 70.0% (65.5%–75.6%) | 4.7 of 101 | 35.7 of 119 | 0.931 | 0.984 | 0.931 | 6.2 MB | 38 |
| screw | 100% | 5% | 3.0% (0.0%–5.0%) | 63.9% (45.4%–73.9%) | 3.0 of 101 | 43.0 of 119 | 0.967 | 0.992 | 0.960 | 490.0 MB | 194 |
| screw | 10% | 5% | 3.6% (2.0%–5.0%) | 61.1% (47.1%–68.1%) | 3.7 of 101 | 46.3 of 119 | 0.963 | 0.992 | 0.960 | 49.0 MB | 51 |
| screw | 1% | 5% | 2.3% (1.0%–4.0%) | 50.1% (39.5%–63.9%) | 2.3 of 101 | 59.3 of 119 | 0.917 | 0.980 | 0.915 | 4.9 MB | 38 |
| screw | ASO | 5% | 2.0% (0.0%–3.0%) | 53.8% (47.9%–65.5%) | 2.0 of 101 | 55.0 of 119 | 0.931 | 0.984 | 0.931 | 6.2 MB | 38 |

FPR and recall: mean over 3 seeds (min–max). False alarms and misses: average count per seed.

**Headline numbers.**
- **The guarantee held in 48 of 48 runs:** no run flagged more good parts than its target
  (highest 5.9% for a 10% target, 4.95%, 5 of 101 good screws, for 5%).
- **The measured false-alarm rate mostly sits well under the target** (hazelnut 0.5–1.0% for a
  5% target), because the 95%-confidence rule is conservative by design. Screw comes closest:
  3.6% on average with 10% memory at the 5% target.
- **Hazelnut:** 1% memory is as good as 100% (6 MB instead of 613 MB, 5.5× faster).
- **Screw:** 100% → 10% memory moves AUROC by 0.004 but costs **10 points of recall** (83.8% →
  74.2%) at the 10% target; 1% memory costs 24 points (to 59.7%) while AUROC drops 0.05.

## 2. Which defects it misses (recall per defect type)

| Object | Defect type | Images | 100% memory, 10% target | 100% memory, 5% target | 1% memory, 10% target | 1% memory, 5% target |
|---|---|---|---|---|---|---|
| hazelnut | crack | 18 | 100.0% | 98.1% | 100.0% | 94.4% |
| hazelnut | cut | 17 | 98.0% | 90.2% | 100.0% | 84.3% |
| hazelnut | hole | 18 | 100.0% | 100.0% | 100.0% | 98.1% |
| hazelnut | print | 17 | 100.0% | 100.0% | 100.0% | 100.0% |
| screw | manipulated front | 24 | 80.6% | 50.0% | 44.4% | 31.9% |
| screw | scratch head | 24 | 95.8% | 68.1% | 62.5% | 43.1% |
| screw | scratch neck | 25 | 98.7% | 96.0% | 92.0% | 92.0% |
| screw | thread side | 23 | 52.2% | 30.4% | 30.4% | 23.2% |
| screw | thread top | 23 | 89.9% | 72.5% | 66.7% | 58.0% |

## 3. Does the heatmap point at the real defect? (spatial lift)

"Paired": the image raised an alarm **and** its hottest spot is on that image's defect mask (one
grid cell of slack). "Crossed": the same hotspot checked against *other* images' masks, i.e. what
chance placement gives. Lift = paired − crossed; every permutation test p < 0.001.

| Object | Memory | Target | Alarm with hotspot on the defect (paired) | Chance (crossed) | Lift (seed range) |
|---|---|---|---|---|---|
| hazelnut | 100% | 10% | 99.5% | 35.5% | 0.64 (0.63–0.65) |
| hazelnut | 10% | 10% | 99.0% | 35.3% | 0.64 (0.62–0.65) |
| hazelnut | 1% | 10% | 100.0% | 35.9% | 0.64 (0.64–0.65) |
| hazelnut | ASO | 10% | 99.0% | 35.2% | 0.64 (0.63–0.65) |
| hazelnut | 100% | 5% | 97.1% | 34.9% | 0.62 (0.62–0.63) |
| hazelnut | 10% | 5% | 98.1% | 34.9% | 0.63 (0.62–0.65) |
| hazelnut | 1% | 5% | 94.3% | 33.7% | 0.61 (0.58–0.63) |
| hazelnut | ASO | 5% | 97.6% | 34.8% | 0.63 (0.60–0.65) |
| screw | 100% | 10% | 74.2% | 4.3% | 0.70 (0.63–0.75) |
| screw | 10% | 10% | 67.8% | 4.0% | 0.64 (0.63–0.64) |
| screw | 1% | 10% | 52.4% | 3.3% | 0.49 (0.42–0.56) |
| screw | ASO | 10% | 61.1% | 3.8% | 0.57 (0.54–0.59) |
| screw | 100% | 5% | 57.4% | 3.5% | 0.54 (0.38–0.63) |
| screw | 10% | 5% | 56.6% | 3.5% | 0.53 (0.41–0.60) |
| screw | 1% | 5% | 45.7% | 2.9% | 0.43 (0.35–0.53) |
| screw | ASO | 5% | 46.8% | 3.1% | 0.44 (0.39–0.52) |

## 4. Image-quality drift (stress tests, 480 runs)

The FPR promise holds for mild changes and then fails abruptly:
- **JPEG:** quality 50 is fine (FPR ≤ 4.6% at a 10% target); quality 30 → 29–94% of good
  hazelnuts and 30–44% of good screws flagged; quality 10 → 100%.
- **Blur:** screw breaks at 2 px radius (14–16% FPR; 10% memory 9.6%) and reaches 69–83% at
  3 px; hazelnut only at 4 px (12–16%).
- **Brightness / contrast** down to half: hazelnut never breaks; screw only at the last level or
  two (brightness 0.5: 22–30%; contrast 0.5: 13–22%).
- **Memory size does not consistently change where it breaks** (same first-break severity in
  most cells, mixed order in the rest). Past the break it can change how badly: at JPEG quality
  30, 29% of good hazelnuts are flagged with 100% memory against 94% with 1%.

## 5. Will it work on photos from the internet or a phone? No.

Held-out photos changed the way a non-factory photo differs, scored at the calibrated τ:

Target 10%: share of **good** parts flagged as defects (mean over 3 seeds, min–max), and defects caught.

| Change to the photo | hazelnut, 100% memory | hazelnut, 1% memory | screw, 100% memory | screw, 1% memory |
|---|---|---|---|---|
| clean | 3.8% (0.8%–5.3%); caught 99.5% | 2.8% (1.5%–3.8%); caught 100.0% | 5.0% (5.0%–5.0%); caught 83.8% | 4.0% (3.0%–5.0%); caught 59.7% |
| flip | 4.1% (0.8%–6.1%); caught 100.0% | 2.0% (0.0%–3.1%); caught 100.0% | 94.7% (93.1%–97.0%); caught 100.0% | 68.3% (54.5%–88.1%); caught 91.0% |
| rotate 90 | 4.8% (0.8%–9.9%); caught 100.0% | 4.8% (2.3%–8.4%); caught 100.0% | 88.1% (85.1%–90.1%); caught 98.0% | 66.3% (51.5%–89.1%); caught 85.7% |
| rotate 15 | 4.1% (0.8%–6.9%); caught 100.0% | 8.4% (3.1%–18.3%); caught 100.0% | 68.0% (64.4%–71.3%); caught 97.5% | 43.2% (34.7%–59.4%); caught 81.5% |
| shift 10% | 8.1% (1.5%–11.5%); caught 100.0% | 14.2% (7.6%–25.2%); caught 100.0% | 100.0% (100.0%–100.0%); caught 100.0% | 99.7% (99.0%–100.0%); caught 99.7% |
| zoom out 0.75 | 20.1% (14.5%–24.4%); caught 98.1% | 38.4% (34.4%–42.0%); caught 97.6% | 100.0% (100.0%–100.0%); caught 100.0% | 100.0% (100.0%–100.0%); caught 100.0% |
| zoom in 1.25 | 15.0% (3.1%–23.7%); caught 100.0% | 18.1% (12.2%–29.0%); caught 100.0% | 100.0% (100.0%–100.0%); caught 100.0% | 100.0% (100.0%–100.0%); caught 100.0% |
| warm lighting | 4.1% (1.5%–5.3%); caught 99.5% | 4.8% (4.6%–5.3%); caught 99.0% | 88.4% (78.2%–96.0%); caught 100.0% | 81.5% (67.3%–99.0%); caught 99.7% |
| greyscale | 94.4% (87.0%–100.0%); caught 100.0% | 99.7% (99.2%–100.0%); caught 100.0% | 5.0% (5.0%–5.0%); caught 83.8% | 4.0% (3.0%–5.0%); caught 59.7% |
| white background | 100.0% (100.0%–100.0%); caught 100.0% | 100.0% (100.0%–100.0%); caught 100.0% | 100.0% (100.0%–100.0%); caught 100.0% | 100.0% (100.0%–100.0%); caught 100.0% |
| wood background | 100.0% (100.0%–100.0%); caught 100.0% | 100.0% (100.0%–100.0%); caught 100.0% | 100.0% (100.0%–100.0%); caught 100.0% | 100.0% (100.0%–100.0%); caught 100.0% |
| other object | 100.0% (100.0%–100.0%) | 100.0% (100.0%–100.0%) | 100.0% (100.0%–100.0%) | 100.0% (100.0%–100.0%) |

Target 5%: share of **good** parts flagged as defects (mean over 3 seeds, min–max), and defects caught.

| Change to the photo | hazelnut, 100% memory | hazelnut, 1% memory | screw, 100% memory | screw, 1% memory |
|---|---|---|---|---|
| clean | 0.8% (0.0%–1.5%); caught 97.1% | 0.8% (0.0%–1.5%); caught 94.3% | 3.0% (0.0%–5.0%); caught 63.9% | 2.3% (1.0%–4.0%); caught 50.1% |
| flip | 0.3% (0.0%–0.8%); caught 97.6% | 0.0% (0.0%–0.0%); caught 95.7% | 72.3% (44.6%–87.1%); caught 92.4% | 51.2% (24.8%–83.2%); caught 78.4% |
| rotate 90 | 0.5% (0.0%–0.8%); caught 98.1% | 0.5% (0.0%–1.5%); caught 96.2% | 64.7% (34.7%–82.2%); caught 89.1% | 51.2% (34.7%–84.2%); caught 75.4% |
| rotate 15 | 0.0% (0.0%–0.0%); caught 98.6% | 2.5% (0.0%–7.6%); caught 97.1% | 50.5% (29.7%–61.4%); caught 82.6% | 35.6% (23.8%–55.4%); caught 70.0% |
| shift 10% | 0.5% (0.0%–0.8%); caught 99.0% | 3.3% (0.8%–6.9%); caught 95.7% | 99.3% (98.0%–100.0%); caught 99.7% | 94.1% (91.1%–100.0%); caught 98.0% |
| zoom out 0.75 | 9.7% (6.9%–12.2%); caught 94.8% | 21.6% (15.3%–27.5%); caught 93.8% | 99.3% (98.0%–100.0%); caught 100.0% | 100.0% (100.0%–100.0%); caught 100.0% |
| zoom in 1.25 | 2.3% (1.5%–3.1%); caught 100.0% | 3.8% (0.8%–9.9%); caught 99.0% | 100.0% (100.0%–100.0%); caught 100.0% | 99.0% (98.0%–100.0%); caught 99.7% |
| warm lighting | 1.0% (0.0%–2.3%); caught 98.6% | 1.3% (0.0%–2.3%); caught 94.3% | 52.1% (15.8%–71.3%); caught 98.3% | 59.7% (31.7%–98.0%); caught 97.8% |
| greyscale | 65.9% (42.7%–80.2%); caught 100.0% | 72.0% (30.5%–96.9%); caught 100.0% | 3.0% (0.0%–5.0%); caught 63.9% | 2.3% (1.0%–4.0%); caught 50.1% |
| white background | 100.0% (100.0%–100.0%); caught 100.0% | 100.0% (100.0%–100.0%); caught 100.0% | 100.0% (100.0%–100.0%); caught 100.0% | 100.0% (100.0%–100.0%); caught 100.0% |
| wood background | 100.0% (100.0%–100.0%); caught 100.0% | 100.0% (100.0%–100.0%); caught 100.0% | 100.0% (100.0%–100.0%); caught 100.0% | 100.0% (100.0%–100.0%); caught 100.0% |
| other object | 100.0% (100.0%–100.0%) | 100.0% (100.0%–100.0%) | 100.0% (100.0%–100.0%) | 100.0% (100.0%–100.0%) |

**What this shows.**
- **Any background other than the rig's flags 100% of good parts**, at every memory size and
  target. So does a different object. A photo from Google or a phone will almost always be
  called "defect", whether or not the part is defective.
- **Framing matters.** Hazelnut tolerates flips, 90° rotations and small shifts, but zooming
  out to 75% flags 20% of good nuts (100% memory, 10% target) and 38% with 1% memory. Screw
  zoomed in by 25% flags 100%.
- **Colour matters.** Hazelnut turned greyscale: 94% of good nuts flagged; a warm colour cast is
  fine (4%). Screw photos are greyscale already, so the greyscale row equals clean, but a warm
  colour cast on them flags 88%.
- **Screw is orientation- and handedness-sensitive:** a mirrored screw (a left-hand thread, which
  does not exist in the data) is flagged 95% of the time; rotations by 90° 88%, by 15° 68%.
- Recall is high in these rows only because nearly everything is flagged.
- Caveat: on screw, "shift" and "zoom out" fill the exposed edge with a flat colour, which
  differs from the rig's textured background; part of their 100% comes from that edge. "Zoom
  in" has no fill and still flags 100%.

**Why.** PatchCore learns what *this rig's* good images look like, patch by patch: background,
lighting, scale and pose included. That is a feature on a production line (anything unusual
is caught) and a limitation everywhere else. It is not a general "is this object broken" model.

## 6. Can we lower the false positives?

- **Yes, by choosing the target, not by tuning on test images.** The false-alarm rate is set by
  α: going from 10% to 5% cuts measured false alarms from 2.5–3.8% to 0.5–1.0% on hazelnut and
  from 4.0–5.0% to 2.0–3.6% on screw, at a recall cost (screw 100% memory: 83.8% → 63.9%).
- **More calibration images** would make τ less conservative (closer to the target) and allow a
  2% target (needs 149); the splits are fixed by the protocol, so this is a recommendation.
- **The review band** (A4.1) sends scores near τ to a person instead of auto-rejecting; its
  measured effect is Arvind's A4.2 study.
- **Not done, on purpose:** adjusting τ, memory size or any setting after looking at test
  results. That would make the false-alarm guarantee meaningless (protocol, fair-test rule 4).

## 7. Shortcomings, stated plainly

1. **Screw recall is low at strict targets:** 63.9% at a 5% target even with full memory;
   thread-side defects are caught 52% (10% target) / 30% (5% target) of the time.
2. **Seed sensitivity:** screw recall at the 5% target ranges 45–74% across seeds (100% memory),
   because with 100 calibration images τ is the second-largest score and one image moves it.
3. **Only two MVTec AD categories** (chosen up front: one easy, one hard).
4. **Rig-specific:** a different background, scale, orientation or camera setting invalidates
   the cut-off (sections 4 and 5); deployment needs recalibration after any imaging change.
5. **The 2% target cannot be run on MVTec AD** (100 calibration images, 149 needed).
6. **Speed:** ~200 ms per image with the full bank on a laptop GPU; 37–53 ms with 1–10%.

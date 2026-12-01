# The demo

`docker compose up --build` (README, "Demo") serves the system at <http://localhost:8080>; the
frontend calls the backend through `/api` (contract C5).

**Inspect.** Pick a model: dataset, category, memory setting and seed, for example
"MVTec AD · hazelnut · 10% memory · seed 20260801". Only banks with a fitted τ for the demo's
target (`ARGUS_ALPHA`, default 5%) are offered. Drop in an image. An animation shows what the
model does: the image is cropped to the model's 224 × 224 view, cut into patches, each patch is
compared with the memory bank, and the patches come back as a heatmap. The verdict is `good` or
`defect` by the same strict rule as the study, or `review` (send to a person) when the score
falls inside the review band that `argus review-zone` fitted for that run (A4.1).

- **The heatmap** is the model's own patch-distance map (PatchCore: nearest-neighbour distance
  per patch, bilinear upsampling, Gaussian σ = 4), drawn at 3× the model input over the same
  crop of the original image at native resolution, with a fixed colour range per model from its
  calibration scores. A good image therefore looks calm, and defects show as smooth regions, not
  patch blocks. An opacity slider fades it over the image.
- **The threshold slider** moves τ on the page and the verdict follows. The calibrated τ is
  marked, next to the image's own score; the note under the slider says that the FPR promise
  holds only at the calibrated τ. This makes the project's point visible: where τ sits changes
  the answer, and only one position comes with a guarantee.
- The backend loads each bank once, on its first request (about 1.6 s for the first model,
  which also loads the backbone, and under 0.5 s for each one after), and answers later
  requests in 0.1–0.2 s on a laptop.

**Results.** Every table under `artifacts/results/`, picked by topic (memory sweep, stress tests,
review zone, spatial lift, real-world photos), sortable,
with seed ranges folded into one cell and FPR cells marked where they exceed the target or
clearly break it.

**Screenshots** (real MVTec AD test images, real A3.1 banks):

- `docs/figures/demo_inspect_crack.jpg`: a cracked hazelnut on the 100% bank. Input on the left,
  memory bank in the middle (156,800 stored patches), the particle heatmap on the right: the crack
  lights up, the rest of the nut stays clear.
- `docs/figures/demo_verdict.jpg`: its verdict, Defect, with the score (2.554) against the
  calibrated τ (2.134), the review band, the threshold slider and the heatmap legend.
- `docs/figures/demo_review.jpg`: a screw with a scratched neck after moving τ to 1.635: its score
  (1.643) now falls inside the shifted review band, so the answer is Review, send to a person,
  and the note says the false-positive promise no longer holds away from the calibrated τ.
- `docs/figures/demo_results.jpg`: the Results page, one topic at a time (memory sweep shown),
  each cell the mean over seeds with the seed range and the Wilson interval underneath.

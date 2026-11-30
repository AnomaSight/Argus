import { useEffect, useRef, useState, type CSSProperties } from "react";

import { getModels, inspect } from "../api/client";
import { decideVerdict, type InspectResponse, type ModelInfo } from "../api/types";
import ImageUpload from "../components/ImageUpload";
import ParticleHeatmap from "../components/ParticleHeatmap";
import ThresholdSlider from "../components/ThresholdSlider";
import VerdictBadge from "../components/VerdictBadge";
import Counter from "../components/Counter";

const SETTING_NAMES: Record<string, string> = { m100: "100% memory", m10: "10% memory", m1: "1% memory", aso: "ASO" };
const DATASETS: Record<string, string> = { mvtec_ad: "MVTec AD", isp_ad: "ISP-AD" };

// The machine: the image enters on the left, is cut into an N x N grid of patches, the patches
// fly into the memory bank, come out on the right, reassemble, and the heatmap and verdict
// develop over them. Purely a visual of what the detector does; the numbers come from the API.
const N = 8;
const TILES = Array.from({ length: N * N }, (_, i) => ({ c: i % N, r: Math.floor(i / N) }));

// Paced on purpose, about 8 s end to end. Seeing the work makes the answer feel earned
// (Buell and Norton's labor illusion); progress that speeds up toward the end feels shorter
// (Harrison et al. 2007); a short held beat before the verdict builds anticipation, and the
// reveal is the peak people remember. Kept under the ~10 s attention limit, with a Skip.
// The detector itself takes milliseconds; this is a visual of what it does, not its runtime.
const READ_MIN = 1200; // scan line over the image, at least this long
const ORDER = ["idle", "reading", "grid", "split", "feed", "emit", "heat", "hold", "done"] as const;
type Phase = (typeof ORDER)[number];
const TIMELINE: [Phase, number][] = [
  // ms after reading ends
  ["split", 800], // grid lines have drawn; the image cracks into patches
  ["feed", 1300], // patches leave in reading order and fly into the memory bank
  ["emit", 3500], // matched patches come out the other side
  ["heat", 5100], // the heatmap develops
  ["hold", 6300], // a held beat before the answer
  ["done", 7100],
];
const TOTAL = READ_MIN + 7100;
const STATUS: Record<Phase, string> = {
  idle: "Waiting for an image",
  reading: "Reading the image",
  grid: "Cropping to 224 × 224",
  split: "Cutting into patches",
  feed: "Matching each patch to its nearest neighbour",
  emit: "Mapping distances back onto the image",
  heat: "Drawing the heatmap",
  hold: "Comparing the score with the threshold",
  done: "Inspection complete",
};
// One plain sentence for the verdict, in C5's rule (strict above, inclusive below).
function explain(score: number, tau: number, band: { tau_low: number; tau_high: number } | null) {
  const f = (x: number) => x.toFixed(3);
  if (!band) {
    return score > tau
      ? `The score ${f(score)} is above the cut-off ${f(tau)}.`
      : `The score ${f(score)} is at or below the cut-off ${f(tau)}.`;
  }
  if (score <= band.tau_low) return `The score ${f(score)} is at or below the review band, which starts at ${f(band.tau_low)}.`;
  if (score > band.tau_high) return `The score ${f(score)} is above the review band, which ends at ${f(band.tau_high)}.`;
  return `The score ${f(score)} falls inside the review band: send this part to a person.`;
}
const pastClasses = (p: Phase) => ORDER.slice(2, ORDER.indexOf(p) + 1).map((x) => `past-${x}`);
type Offset = { dx: number; dy: number; sx: number; sy: number };

export default function InspectPage() {
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [modelId, setModelId] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState<InspectResponse | null>(null);
  const [phase, setPhase] = useState<Phase>("idle");
  const [offsets, setOffsets] = useState<Offset[]>([]);
  const [error, setError] = useState("");
  const [heat, setHeat] = useState(1); // heatmap opacity over the input, once it has landed
  const [tau, setTau] = useState(0); // the slider's cut-off; reset to the calibrated tau per result
  // Per tile, the mean colour of the real heatmap under it: patches come back carrying their distance.
  const [tileHeat, setTileHeat] = useState<string[]>([]);
  const [patches, setPatches] = useState(0); // the model's real patch grid (28 x 28 for 224 px)
  const inPanel = useRef<HTMLDivElement>(null);
  const core = useRef<HTMLDivElement>(null);
  const outPanel = useRef<HTMLDivElement>(null);
  const verdictRef = useRef<HTMLDivElement>(null);
  const timersRef = useRef<number[]>([]);

  const skip = () => {
    timersRef.current.forEach(clearTimeout);
    setPhase("done");
  };

  useEffect(() => {
    getModels()
      .then((m) => {
        setModels(m);
        // Start on the full memory bank, the baseline every other setting is compared with.
        setModelId((id) => id || (m.find((x) => x.setting === "m100") ?? m[0])?.model_id || "");
      })
      .catch((e: Error) => setError(e.message));
  }, []);

  useEffect(() => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  // Score, then run the machine. Changing the model re-runs it on the same image.
  useEffect(() => {
    if (!file || !modelId) return;
    let live = true;
    const timers: number[] = [];
    timersRef.current = timers;
    setPhase("reading");
    setResult(null);
    setError("");
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const minRead = new Promise((r) => setTimeout(r, reduce ? 0 : READ_MIN));
    Promise.all([inspect(file, modelId), minRead])
      .then(([r]) => {
        if (!live) return;
        setResult(r);
        if (reduce) return setPhase("done");
        setOffsets(measure());
        setPhase("grid");
        TIMELINE.forEach(([p, at]) => timers.push(window.setTimeout(() => setPhase(p), at)));
      })
      .catch((e: Error) => {
        if (!live) return;
        setError(e.message);
        setPhase("idle");
        setFile(null);
      });
    return () => {
      live = false;
      timers.forEach(clearTimeout);
    };
  }, [file, modelId]);

  useEffect(() => {
    if (result) setTau(result.tau);
  }, [result]);

  useEffect(() => {
    if (!result) return setTileHeat([]);
    let live = true;
    const img = new Image();
    img.onload = () => {
      if (!live) return;
      const c = document.createElement("canvas");
      c.width = N;
      c.height = N;
      const ctx = c.getContext("2d", { willReadFrequently: true })!;
      ctx.drawImage(img, 0, 0, N, N); // the browser averages each tile's pixels; averaging dilutes alpha, so lift it
      const d = ctx.getImageData(0, 0, N, N).data;
      setTileHeat(TILES.map((_, i) => `rgba(${d[i * 4]}, ${d[i * 4 + 1]}, ${d[i * 4 + 2]}, ${Math.min(0.95, (d[i * 4 + 3] / 255) * 1.8).toFixed(3)})`));
      setPatches(Math.round(img.width / 24) ** 2); // the view is 3x the input, one patch per 8 px
    };
    img.src = `data:image/png;base64,${result.heatmap_png_base64}`;
    return () => {
      live = false;
    };
  }, [result]);

  // Bring the verdict into view once it lands.
  useEffect(() => {
    if (phase === "done") verdictRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [phase]);

  // Where each patch has to travel: from its place in the input to the core, and from the core
  // to its place in the output.
  function measure(): Offset[] {
    const a = inPanel.current!.getBoundingClientRect();
    const k = core.current!.getBoundingClientRect();
    const b = outPanel.current!.getBoundingClientRect();
    const kx = k.left + k.width / 2;
    const ky = k.top + k.height / 2;
    return TILES.map(({ c, r }) => ({
      dx: kx - (a.left + ((c + 0.5) * a.width) / N),
      dy: ky - (a.top + ((r + 0.5) * a.height) / N),
      sx: kx - (b.left + ((c + 0.5) * b.width) / N),
      sy: ky - (b.top + ((r + 0.5) * b.height) / N),
    }));
  }

  const model = models.find((m) => m.model_id === modelId);
  const running = phase !== "idle";
  // The verdict follows the slider with C5's rule; a review band moves with tau.
  const shift = result ? tau - result.tau : 0;
  const band = result?.review_band
    ? { tau_low: result.review_band.tau_low + shift, tau_high: result.review_band.tau_high + shift }
    : null;
  const verdict = result ? decideVerdict(result.score, tau, band) : null;
  const stage = ["machine", `phase-${phase}`, ...pastClasses(phase)].join(" ");
  const animating = running && phase !== "done";
  const tileBg = result ? `url(data:image/png;base64,${result.input_png_base64})` : "none";
  const tileStyle = (i: number, extra: CSSProperties): CSSProperties => ({
    ...extra,
    backgroundImage: tileBg,
    backgroundPosition: `${(TILES[i].c * 100) / (N - 1)}% ${(TILES[i].r * 100) / (N - 1)}%`,
  });

  return (
    <main className="page home">
      <header className="home-head">
        <div>
          <h1>Inspect a part</h1>
          <p>Feed in a photo. Argus cuts it into patches, checks each one against the good parts it remembers, and reports what it finds.</p>
        </div>
        <div className="field">
          <label htmlFor="model">Memory bank</label>
          <select id="model" value={modelId} onChange={(e) => setModelId(e.target.value)}>
            {models.map((m) => (
              <option key={m.model_id} value={m.model_id}>
                {DATASETS[m.dataset] ?? m.dataset} · {m.category} · {SETTING_NAMES[m.setting] ?? m.setting} · seed{" "}
                {m.seed}
              </option>
            ))}
          </select>
        </div>
      </header>

      <section
        className={stage}
        style={{ "--heat": heat } as CSSProperties}
        aria-label="Inspection machine"
      >
        {/* Input */}
        <div className="bay bay-in">
          <p className="bay-label">Input</p>
          <div className="panel" ref={inPanel}>
            {!running ? (
              <ImageUpload onFile={setFile} onError={setError} big />
            ) : (
              <>
                <img className="preview" src={preview} alt="The image being inspected" />
                {result && (
                  <div className="tiles">
                    {TILES.map(({ c, r }, i) => (
                      <span
                        key={i}
                        style={tileStyle(i, {
                          "--dx": `${offsets[i]?.dx ?? 0}px`,
                          "--dy": `${offsets[i]?.dy ?? 0}px`,
                          "--d": `${(r * N + c) * 22}ms`,
                        } as CSSProperties)}
                      />
                    ))}
                  </div>
                )}
                <span className="gridlines" aria-hidden="true" />
                {phase === "reading" && <span className="scanline" />}
              </>
            )}
          </div>
        </div>

        <span className="belt" aria-hidden="true" />

        {/* Core: the memory bank the patches are compared against */}
        <div className="core" ref={core}>
          <p className="bay-label">Memory bank</p>
          <div className="core-grid" aria-hidden="true">
            {Array.from({ length: 100 }, (_, i) => (
              <span key={i} style={{ "--r": `${(i * 37) % 23 * 45}ms` } as CSSProperties} />
            ))}
          </div>
          <p className="core-figure">
            <strong>{model ? model.coreset_size.toLocaleString() : "—"}</strong>
            <span>good patches</span>
          </p>
          {result && patches > 0 && (
            <p className="core-figure">
              <strong>
                <Counter to={patches} run={ORDER.indexOf(phase) >= ORDER.indexOf("feed")} ms={2100} />
              </strong>
              <span>of {patches} patches compared</span>
            </p>
          )}
          {result && ORDER.indexOf(phase) >= ORDER.indexOf("emit") && (
            <p className="core-figure farthest">
              <strong>
                <Counter from={result.heatmap_range[0]} to={result.score} digits={3} run ms={1500} mark={result.tau} />
              </strong>
              <span>farthest patch, the image score</span>
            </p>
          )}
        </div>

        <span className="belt" aria-hidden="true" />

        {/* Output */}
        <div className="bay bay-out">
          <p className="bay-label">Output</p>
          <div className="panel out" ref={outPanel}>
            {result && running && phase !== "reading" ? (
              <>
                <div className="tiles">
                  {TILES.map(({ c, r }, i) => (
                    <span
                      key={i}
                      style={tileStyle(i, {
                        "--sx": `${offsets[i]?.sx ?? 0}px`,
                        "--sy": `${offsets[i]?.sy ?? 0}px`,
                        "--d": `${(r * N + c) * 16}ms`,
                        "--tint": tileHeat[i] ?? "transparent",
                      } as CSSProperties)}
                    />
                  ))}
                </div>
                {/* Once the tiles land, one continuous image replaces them: no tile seams. */}
                <img className="view" src={`data:image/png;base64,${result.input_png_base64}`} alt="" />
                {ORDER.indexOf(phase) >= ORDER.indexOf("heat") && (
                  <ParticleHeatmap
                    className="heat particles"
                    src={result.heatmap_png_base64}
                    play={phase !== "done"}
                    from={core}
                  />
                )}
              </>
            ) : (
              <p className="waiting">{phase === "reading" ? "Reading image" : "The verdict appears here"}</p>
            )}
          </div>
        </div>
        <div className="progress" aria-hidden="true">
          {running && <span key={file?.name + modelId} style={{ animationDuration: `${TOTAL}ms` }} />}
        </div>
        {animating && (
          <div className="status" role="status">
            <span className="status-text live">{STATUS[phase]}</span>
            <button type="button" className="skip" onClick={skip}>
              Skip
            </button>
          </div>
        )}

        {result && phase === "done" && (
          <div className="result" ref={verdictRef}>
            <div className="result-main">
              <VerdictBadge verdict={verdict!} />
              <p className="result-why">{explain(result.score, tau, band)}</p>
              <dl className="figures">
                <div>
                  <dt>Score</dt>
                  <dd>{result.score.toFixed(3)}</dd>
                </div>
                <div>
                  <dt>Cut-off τ</dt>
                  <dd>{tau.toFixed(3)}</dd>
                </div>
                {band && (
                  <div>
                    <dt>Review band</dt>
                    <dd className="band-range">
                      {band.tau_low.toFixed(3)}
                      <span>–</span>
                      {band.tau_high.toFixed(3)}
                    </dd>
                  </div>
                )}
              </dl>
              <p className="result-meta">Scored in {Math.round(result.latency_ms)} ms on the server</p>
              <div className="again">
                <ImageUpload onFile={setFile} onError={setError} />
              </div>
            </div>
            <div className="result-controls">
              <ThresholdSlider
                tau={tau}
                calibrated={result.tau}
                score={result.score}
                range={result.heatmap_range}
                alpha={model?.alpha ?? null}
                band={band}
                onChange={setTau}
              />
              {/* The colour range is fixed per model with tau in the middle (backend: heatmap_range). */}
              <figure
                className="legend"
                aria-label={`Heatmap colour: patch score from ${result.heatmap_range[0].toFixed(2)} (clear) through τ ${result.tau.toFixed(2)} (orange) to ${result.heatmap_range[1].toFixed(2)} (pale yellow)`}
              >
                <figcaption>Heatmap colour is the patch score</figcaption>
                <span className="legend-bar">
                  <i className="legend-tau" />
                </span>
                <span className="legend-labels" aria-hidden="true">
                  <span>
                    {result.heatmap_range[0].toFixed(2)}
                    <small>normal</small>
                  </span>
                  <span>
                    {result.tau.toFixed(2)}
                    <small>calibrated τ</small>
                  </span>
                  <span>
                    {result.heatmap_range[1].toFixed(2)}
                    <small>most anomalous</small>
                  </span>
                </span>
              </figure>
              <label className="opacity">
                <span>Heatmap opacity</span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={heat}
                  onChange={(e) => setHeat(+e.target.value)}
                  aria-valuetext={`${Math.round(heat * 100)}% opacity`}
                />
                <span>{Math.round(heat * 100)}%</span>
              </label>
            </div>
          </div>
        )}
      </section>

      {error && <p className="error" role="alert">{error}</p>}
    </main>
  );
}

import type { CSSProperties } from "react";

import type { ReviewBand } from "../api/types";

interface Props {
  tau: number; // where the cut-off sits now
  calibrated: number; // the fitted tau from the threshold file
  score: number;
  range: [number, number]; // the model's heatmap range: good images sit low, defects high
  alpha: number | null;
  band?: ReviewBand | null; // the review band, already shifted with tau
  onChange: (tau: number) => void;
}

// Move tau and watch the verdict follow. The calibrated tau is marked, because only there does
// the false-positive promise hold.
export default function ThresholdSlider({ tau, calibrated, score, range, alpha, band, onChange }: Props) {
  const lo = Math.min(range[0], score, calibrated, band?.tau_low ?? Infinity);
  const hi = Math.max(range[1], score, calibrated, band?.tau_high ?? -Infinity);
  const pad = (hi - lo) * 0.06;
  const min = lo - pad;
  const max = hi + pad;
  const at = (v: number) => `${((v - min) / (max - min)) * 100}%`;
  const moved = Math.abs(tau - calibrated) > 1e-9;

  return (
    <div className="threshold" style={{ "--t": at(tau) } as CSSProperties}>
      <div className="threshold-head">
        <label htmlFor="tau">Threshold τ</label>
        <span className="threshold-value">{tau.toFixed(3)}</span>
        {moved && (
          <button type="button" className="pill threshold-reset" onClick={() => onChange(calibrated)}>
            Reset to calibrated τ
          </button>
        )}
      </div>
      <div className="threshold-track">
        <input
          id="tau"
          type="range"
          min={min}
          max={max}
          step={(max - min) / 1000}
          value={tau}
          onChange={(e) => onChange(+e.target.value)}
          aria-valuetext={`tau ${tau.toFixed(3)}, ${score > tau ? "above" : "at or below"} the image score`}
        />
        {band && band.tau_high > band.tau_low && (
          <span
            className="band"
            style={{ left: at(band.tau_low), width: `calc(${at(band.tau_high)} - ${at(band.tau_low)})` }}
            title={`review band ${band.tau_low.toFixed(3)} – ${band.tau_high.toFixed(3)}`}
          />
        )}
        <span className="mark calibrated" style={{ left: at(calibrated) }} title={`calibrated τ ${calibrated.toFixed(3)}`} />
        <span className="mark score" style={{ left: at(score) }} title={`score ${score.toFixed(3)}`} />
      </div>
      <div className="threshold-scale" aria-hidden="true">
        <span>
          <i className="dot calibrated" />
          calibrated τ
        </span>
        <span>
          <i className="dot score" />
          this image
        </span>
        {band && (
          <span>
            <i className="dot band" />
            review band
          </span>
        )}
      </div>
      <p className="threshold-note">
        {moved
          ? "Moved τ: the false-positive promise no longer holds. It was fitted for the calibrated τ only."
          : alpha !== null
            ? `At the calibrated τ, at most ${+(alpha * 100).toFixed(2)}% of good images are flagged, with 95% confidence.`
            : "This is the calibrated τ."}
      </p>
    </div>
  );
}

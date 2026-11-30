import type { ReviewBand, Verdict } from "../api/types";

// A score inside the review band goes to a person (A4.1, P4.4); the edges say where the band is.
export default function VerdictBadge({ verdict, band }: { verdict: Verdict; band?: ReviewBand | null }) {
  return (
    <div className="verdict-head">
      <p className={`verdict ${verdict}`} role="status">
        {verdict}
      </p>
      {verdict === "review" && band && (
        <p className="verdict-note">
          Score inside the review band {band.tau_low.toFixed(3)} – {band.tau_high.toFixed(3)}: send to a person.
        </p>
      )}
    </div>
  );
}

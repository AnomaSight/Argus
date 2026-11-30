import { useEffect, useState } from "react";

// Counts from `from` to `to` over `ms` once `run` turns on, easing out; with reduced motion it
// shows `to` at once.
type Props = { from?: number; to: number; digits?: number; run: boolean; ms: number; mark?: number };

// `mark`: the value turns `over` once it passes it (the farthest patch crossing tau).
export default function Counter({ from = 0, to, digits = 0, run, ms, mark }: Props) {
  const [value, setValue] = useState(from);
  useEffect(() => {
    if (!run) return setValue(from);
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return setValue(to);
    let raf = 0;
    const start = performance.now();
    const tick = (now: number) => {
      const p = Math.min(1, (now - start) / ms);
      setValue(from + (to - from) * (1 - Math.pow(1 - p, 3)));
      if (p < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [from, to, run, ms]);
  const over = mark !== undefined && value > mark;
  return <span className={over ? "counter over" : "counter"}>{digits ? value.toFixed(digits) : Math.round(value).toLocaleString()}</span>;
}

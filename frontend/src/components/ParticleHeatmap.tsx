import { useEffect, useRef, type RefObject } from "react";

// The model's real heatmap, drawn as 250,000 particles (a 500 x 500 jittered grid). Each particle
// takes the colour of the backend's heatmap PNG at the exact point where it lands, so the
// settled picture is the model's output, only made of grains. When `play` turns on, the
// particles leave the memory bank (`from`) and settle into place; with `play` off (reduced
// motion, Skip) the settled picture is drawn at once.
const GRID = 500;
const COUNT = GRID * GRID;
const FLIGHT = 1100; // ms per particle
const SPREAD = 700; // ms between the first and the last particle leaving

interface Props {
  src: string; // base64 RGBA PNG from /inspect
  play: boolean;
  from: RefObject<HTMLElement | null>;
  className?: string;
}

// Deterministic jitter, so the same image always settles into the same grains.
function rng(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export default function ParticleHeatmap({ src, play, from, className }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const cv = canvas.current;
    if (!cv) return;
    let raf = 0;
    let live = true;
    const img = new Image();
    img.onload = () => {
      if (!live) return;
      const rect = cv.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const ctx = cv.getContext("2d")!;

      // Read the heatmap at its full resolution.
      const src2 = document.createElement("canvas");
      src2.width = img.width;
      src2.height = img.height;
      const sctx = src2.getContext("2d", { willReadFrequently: true })!;
      sctx.drawImage(img, 0, 0);
      const heat = sctx.getImageData(0, 0, img.width, img.height).data;

      // One particle per grid cell, jittered inside it; colour sampled where it lands.
      // Positions are in units of the panel (0..1), so any canvas resolution can draw them.
      const rand = rng(0x5eed);
      const tx = new Float32Array(COUNT);
      const ty = new Float32Array(COUNT);
      const sx = new Float32Array(COUNT);
      const sy = new Float32Array(COUNT);
      const delay = new Float32Array(COUNT);
      const col = new Uint8ClampedArray(COUNT * 4);
      const f = from.current?.getBoundingClientRect();
      const ox = f && rect.width ? (f.left + f.width / 2 - rect.left) / rect.width : 0.5;
      const oy = f && rect.height ? (f.top + f.height / 2 - rect.top) / rect.height : 0.5;
      for (let i = 0; i < COUNT; i++) {
        const gx = i % GRID;
        const gy = (i / GRID) | 0;
        tx[i] = (gx + rand()) / GRID;
        ty[i] = (gy + rand()) / GRID;
        const px = Math.min(img.width - 1, (tx[i] * img.width) | 0);
        const py = Math.min(img.height - 1, (ty[i] * img.height) | 0);
        const k = (py * img.width + px) * 4;
        col.set(heat.subarray(k, k + 4), i * 4);
        // Leave in reading order, like the patches did, with a little scatter.
        delay[i] = ((gy / GRID) * 0.7 + (gx / GRID) * 0.3) * SPREAD + rand() * 120;
        sx[i] = ox + (rand() - 0.5) * 0.06;
        sy[i] = oy + (rand() - 0.5) * 0.06;
      }

      // In flight: screen resolution, each particle written straight in (no blending), so a
      // frame stays cheap. Settled: full device resolution, alpha-blended, drawn once.
      const draw = (t: number) => {
        const settled = t === Infinity;
        const scale = settled ? dpr : 1;
        const W = Math.max(1, Math.round(rect.width * scale));
        const H = Math.max(1, Math.round(rect.height * scale));
        if (cv.width !== W || cv.height !== H) {
          cv.width = W;
          cv.height = H;
        }
        const frame = ctx.createImageData(W, H);
        const buf = frame.data;
        const px32 = new Uint32Array(buf.buffer);
        const size = Math.max(1, Math.ceil((Math.max(W, H) / GRID) * (settled ? 1.5 : 1.2)));
        for (let i = 0; i < COUNT; i++) {
          const a = col[i * 4 + 3];
          if (a === 0) continue;
          let e = 1;
          if (!settled) {
            const p = (t - delay[i]) / FLIGHT;
            if (p <= 0) continue;
            e = p >= 1 ? 1 : 1 - Math.pow(1 - p, 3); // ease-out: fast leave, gentle landing
          }
          const x0 = ((sx[i] + (tx[i] - sx[i]) * e) * W) | 0;
          const y0 = ((sy[i] + (ty[i] - sy[i]) * e) * H) | 0;
          const r = col[i * 4];
          const g = col[i * 4 + 1];
          const b = col[i * 4 + 2];
          const x1 = Math.min(W, x0 + size);
          const y1 = Math.min(H, y0 + size);
          if (!settled) {
            const v = ((a << 24) | (b << 16) | (g << 8) | r) >>> 0;
            for (let y = Math.max(0, y0); y < y1; y++) px32.fill(v, y * W + Math.max(0, x0), y * W + x1);
            continue;
          }
          const af = a / 255;
          const inv = 1 - af;
          for (let y = Math.max(0, y0); y < y1; y++) {
            for (let o = (y * W + Math.max(0, x0)) * 4, end = (y * W + x1) * 4; o < end; o += 4) {
              buf[o] = r * af + buf[o] * inv;
              buf[o + 1] = g * af + buf[o + 1] * inv;
              buf[o + 2] = b * af + buf[o + 2] * inv;
              buf[o + 3] = a + buf[o + 3] * inv;
            }
          }
        }
        ctx.putImageData(frame, 0, 0);
      };

      if (!play) return draw(Infinity);
      const start = performance.now();
      const end = SPREAD + 120 + FLIGHT;
      const tick = (now: number) => {
        if (!live) return;
        const t = now - start;
        if (t < end) {
          draw(t);
          raf = requestAnimationFrame(tick);
        } else draw(Infinity);
      };
      raf = requestAnimationFrame(tick);
    };
    img.src = `data:image/png;base64,${src}`;
    return () => {
      live = false;
      cancelAnimationFrame(raf);
    };
  }, [src, play, from]);

  return <canvas ref={canvas} className={className} role="img" aria-label="Anomaly heatmap, drawn as 250,000 particles" />;
}

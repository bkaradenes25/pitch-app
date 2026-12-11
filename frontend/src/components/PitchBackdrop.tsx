import { useEffect, useRef } from "react";
import { makeTrails, toScreen, trailCount, trailFrame, type Trail } from "../backdrop";
import type { Theme } from "../theme";

const FRAME_MS = 33; // about 30 fps is plenty for slow, faint trails

const reducedMotion = () =>
  typeof window !== "undefined" && !!window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

/** Faint pitch trails drifting behind the page. Decorative only: ignores the mouse and is hidden from screen readers. */
export function PitchBackdrop({ theme }: { theme: Theme }) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return; // no canvas support (or a test environment): just no background

    const strength = theme === "night" ? 0.5 : 0.3;
    let trails: Trail[] = [];
    let w = 0;
    let h = 0;
    const still = reducedMotion();

    const layout = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      w = window.innerWidth;
      h = window.innerHeight;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      trails = makeTrails(2026, w, h, trailCount(w));
    };

    const draw = (ms: number) => {
      ctx.clearRect(0, 0, w, h);
      for (const tr of trails) {
        const progress = still ? 0.62 : (((ms / 1000 / tr.period + tr.phase) % 1) + 1) % 1;
        const f = trailFrame(progress);
        const n = tr.pts.length - 1;
        const i0 = Math.floor(f.tail * n);
        const i1 = Math.floor(f.head * n);
        if (i1 <= i0) continue;
        ctx.lineCap = "round";
        ctx.strokeStyle = tr.color;
        for (let i = i0; i < i1; i++) {
          const a = toScreen(tr, tr.pts[i], progress);
          const b = toScreen(tr, tr.pts[i + 1], progress);
          const along = (i - i0 + 1) / (i1 - i0); // brighter toward the ball
          ctx.globalAlpha = f.alpha * strength * along * along;
          ctx.lineWidth = 1 + 2 * along;
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.stroke();
        }
        const head = toScreen(tr, tr.pts[i1], progress);
        ctx.fillStyle = tr.color;
        ctx.globalAlpha = f.alpha * strength * 0.35;
        ctx.beginPath();
        ctx.arc(head.x, head.y, 7, 0, Math.PI * 2);
        ctx.fill();
        ctx.globalAlpha = f.alpha * strength * 1.4;
        ctx.beginPath();
        ctx.arc(head.x, head.y, 2.6, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
    };

    layout();
    let raf = 0;
    let last = -Infinity;
    const loop = (now: number) => {
      raf = requestAnimationFrame(loop);
      if (now - last < FRAME_MS) return;
      last = now;
      draw(now);
    };
    const onResize = () => {
      layout();
      if (still) draw(0);
    };
    window.addEventListener("resize", onResize);
    if (still) draw(0); // one frozen frame, no motion
    else raf = requestAnimationFrame(loop);

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", onResize);
    };
  }, [theme]);

  return <canvas ref={ref} className="backdrop" aria-hidden="true" />;
}

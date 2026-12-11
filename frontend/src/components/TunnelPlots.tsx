import { pitchColorCss } from "../pitchColors";
import { PLATE_Y, samplePath } from "../trajectory";
import { gapCurve, positionAtY, TUNNEL_Y } from "../tunnel";
import type { Trajectory } from "../types";

export interface TunnelPitch {
  type: string;
  traj: Trajectory;
}

interface Props {
  a: TunnelPitch;
  b: TunnelPitch;
  y: number; // depth of the scrubber, in feet from the back of the plate (50 = release end, PLATE_Y = plate)
}

const RANGE = 50 - PLATE_Y;
const points = (pts: [number, number][]) => pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");

/** Side view, hitter's view and gap chart for two pitches. Plain SVG, so it needs no WebGL. */
export function TunnelPlots({ a, b, y }: Props) {
  const pitches = [a, b];
  const ca = pitchColorCss(a.type);
  const cb = pitchColorCss(b.type);
  const colors = [ca, cb];

  // ---- side view: pitcher on the left, plate on the right, height up ----
  const sx = (yy: number) => 20 + ((50 - yy) / RANGE) * 320;
  const sz = (z: number) => 180 - (z / 7) * 160;
  const side = pitches.map((p) => points(samplePath(p.traj, 40).map(([, yy, z]) => [sx(yy), sz(z)])));

  // ---- hitter's view: x across, z up ----
  const cx = (x: number) => 120 + x * 36;
  const cz = (z: number) => 220 - (z / 7) * 200;
  const hit = pitches.map((p) => points(samplePath(p.traj, 40).map(([x, , z]) => [cx(x), cz(z)])));
  const now = pitches.map((p) => positionAtY(p.traj, y));
  const tunnel = pitches.map((p) => positionAtY(p.traj, TUNNEL_Y));

  // ---- gap chart ----
  const curve = gapCurve(a.traj, b.traj, 60);
  const maxGap = Math.max(10, Math.ceil(Math.max(...curve.map((c) => c.gapIn), 0) / 10) * 10);
  const gy = (g: number) => 140 - (g / maxGap) * 120;
  const gap = points(curve.map((c) => [sx(c.y), gy(c.gapIn)]));

  return (
    <div className="tplots">
      <figure>
        <figcaption>Side view</figcaption>
        <svg viewBox="0 0 360 200" role="img" aria-label="Side view of both pitches">
          <line x1="20" y1={sz(0)} x2="340" y2={sz(0)} className="t-axis" />
          <line x1={sx(PLATE_Y)} y1={sz(3.5)} x2={sx(PLATE_Y)} y2={sz(1.5)} className="t-zone" />
          <line x1={sx(TUNNEL_Y)} y1="10" x2={sx(TUNNEL_Y)} y2={sz(0)} className="t-marker" />
          <line x1={sx(y)} y1="10" x2={sx(y)} y2={sz(0)} className="t-scrub" />
          {side.map((pts, i) => (
            <polyline key={i} points={pts} fill="none" stroke={colors[i]} strokeWidth="2" />
          ))}
          {now.map((p, i) => p && <circle key={i} cx={sx(p[1])} cy={sz(p[2])} r="4" fill={colors[i]} stroke="#fff" />)}
        </svg>
      </figure>
      <figure>
        <figcaption>Hitter's view</figcaption>
        <svg viewBox="0 0 240 240" role="img" aria-label="Hitter's view of both pitches">
          <rect x={cx(-0.83)} y={cz(3.5)} width={cx(0.83) - cx(-0.83)} height={cz(1.5) - cz(3.5)} className="t-zonebox" />
          {hit.map((pts, i) => (
            <polyline key={i} points={pts} fill="none" stroke={colors[i]} strokeWidth="2" opacity="0.8" />
          ))}
          {tunnel.map((p, i) => p && <circle key={i} cx={cx(p[0])} cy={cz(p[2])} r="5" className="t-ring" stroke={colors[i]} />)}
          {now[0] && now[1] && (
            <line x1={cx(now[0][0])} y1={cz(now[0][2])} x2={cx(now[1][0])} y2={cz(now[1][2])} className="t-link" />
          )}
          {now.map((p, i) => p && <circle key={i} cx={cx(p[0])} cy={cz(p[2])} r="4" fill={colors[i]} stroke="#fff" />)}
        </svg>
      </figure>
      <figure className="wide">
        <figcaption>Gap between the two pitches (inches) as they travel</figcaption>
        <svg viewBox="0 0 360 160" role="img" aria-label="Gap between the pitches over the flight">
          <line x1="20" y1={gy(0)} x2="340" y2={gy(0)} className="t-axis" />
          <line x1={sx(TUNNEL_Y)} y1="10" x2={sx(TUNNEL_Y)} y2={gy(0)} className="t-marker" />
          <line x1={sx(y)} y1="10" x2={sx(y)} y2={gy(0)} className="t-scrub" />
          <polyline points={gap} fill="none" className="t-gap" strokeWidth="2.5" />
          <text x="22" y="14" className="t-label">{maxGap} in</text>
          <text x={sx(TUNNEL_Y) + 4} y={gy(0) - 4} className="t-label">decision point</text>
        </svg>
      </figure>
    </div>
  );
}

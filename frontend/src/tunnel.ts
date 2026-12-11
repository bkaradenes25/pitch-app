/**
 * Pitch tunneling maths. Two pitches "tunnel" when they look the same to the hitter for as long as
 * possible and then separate. Convention used here (one of several in circulation): compare where the
 * two balls are when each is TUNNEL_FT feet from the front of the plate, roughly the last 0.18 s of
 * flight, which is about when a hitter has to commit to swinging. All gaps are measured across the
 * plane the hitter sees (x and z), in inches.
 */
import { flightTime, PLATE_Y, positionAt, type Vec3 } from "./trajectory";
import type { PitchPath, Trajectory } from "./types";

export const TUNNEL_FT = 23.8;
export const TUNNEL_Y = PLATE_Y + TUNNEL_FT; // y coordinate of the decision point
const MIN_TUNNEL_GAP_IN = 1; // keeps the ratio finite when two pitches are practically identical

/** Where the pitch is when it is at depth y (null if it never gets there). */
export function positionAtY(p: Trajectory, y: number): Vec3 | null {
  if (y >= p.y0 - 1e-9) return positionAt(p, 0); // at (or before) the 50 ft point: the start, not the late root
  const t = flightTime(p, y);
  return t === null ? null : positionAt(p, t);
}

/** Distance in inches between two pitches at the same depth y, across the hitter's view (x, z). */
export function gapInches(a: Trajectory, b: Trajectory, y: number): number | null {
  const pa = positionAtY(a, y);
  const pb = positionAtY(b, y);
  if (!pa || !pb) return null;
  return 12 * Math.hypot(pa[0] - pb[0], pa[2] - pb[2]);
}

export interface TunnelMetrics {
  tunnelGapIn: number; // gap at the decision point: smaller = harder to tell apart
  plateGapIn: number; // gap at the plate: bigger = harder to hit both
  ratio: number; // plate gap / tunnel gap (tunnel gap floored at 1 inch)
  aMs: number; // flight time from 50 ft to the plate
  bMs: number;
  timeGapMs: number; // b minus a: how much later (or earlier) the second pitch arrives
}

export function tunnelMetrics(a: Trajectory, b: Trajectory): TunnelMetrics | null {
  const tunnelGapIn = gapInches(a, b, TUNNEL_Y);
  const plateGapIn = gapInches(a, b, PLATE_Y);
  const ta = flightTime(a);
  const tb = flightTime(b);
  if (tunnelGapIn === null || plateGapIn === null || ta === null || tb === null) return null;
  return {
    tunnelGapIn,
    plateGapIn,
    ratio: plateGapIn / Math.max(tunnelGapIn, MIN_TUNNEL_GAP_IN),
    aMs: ta * 1000,
    bMs: tb * 1000,
    timeGapMs: (tb - ta) * 1000,
  };
}

/** The gap as the ball travels: n + 1 samples from 50 ft out to the plate. */
export function gapCurve(a: Trajectory, b: Trajectory, n = 50): { y: number; gapIn: number }[] {
  const start = Math.min(a.y0, b.y0);
  const out: { y: number; gapIn: number }[] = [];
  for (let i = 0; i <= n; i++) {
    const y = start - ((start - PLATE_Y) * i) / n;
    const gapIn = gapInches(a, b, y);
    if (gapIn !== null) out.push({ y, gapIn });
  }
  return out;
}

export interface Pair {
  a: string;
  b: string;
  metrics: TunnelMetrics;
}

/**
 * Pitch-type pairs ranked by plate gap / tunnel gap. Pairs that barely separate at the plate are left
 * out, since two near-identical pitches would otherwise win on the ratio alone.
 */
export function bestPairs(paths: Record<string, PitchPath>, limit = 3, minPlateGapIn = 6): Pair[] {
  const types = Object.keys(paths).sort();
  const pairs: Pair[] = [];
  for (let i = 0; i < types.length; i++) {
    for (let j = i + 1; j < types.length; j++) {
      const m = tunnelMetrics(paths[types[i]].traj, paths[types[j]].traj);
      if (m && m.plateGapIn >= minPlateGapIn) pairs.push({ a: types[i], b: types[j], metrics: m });
    }
  }
  return pairs.sort((p, q) => q.metrics.ratio - p.metrics.ratio).slice(0, limit);
}

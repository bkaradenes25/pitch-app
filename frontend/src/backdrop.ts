/**
 * Pure helpers for the drifting pitch trails behind the page. Each trail is a real flight path
 * (same maths as the 3D view) seen from the side: pitcher on one end, plate on the other, height up.
 * Heights are exaggerated on purpose, so the break is visible at a glance. No DOM and no randomness
 * except the seeded generator passed in, so everything here is testable.
 */
import { pitchColorCss } from "./pitchColors";
import { flightTime, PLATE_Y, positionAt } from "./trajectory";
import type { Trajectory } from "./types";

export type Rng = () => number;

export function mulberry32(seed: number): Rng {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const between = (r: Rng, lo: number, hi: number) => lo + (hi - lo) * r();

/** Rough shapes of each pitch: speed at 50 ft (mph) and vertical acceleration (ft/s^2; gravity alone is -32.2). */
export const PITCH_SHAPES: Record<string, { mph: [number, number]; az: [number, number]; weight: number }> = {
  FF: { mph: [91, 98], az: [-17, -12], weight: 4 },
  SI: { mph: [90, 96], az: [-26, -20], weight: 2 },
  FC: { mph: [86, 92], az: [-27, -21], weight: 1 },
  SL: { mph: [83, 90], az: [-31, -24], weight: 3 },
  CU: { mph: [77, 85], az: [-42, -34], weight: 2 },
  CH: { mph: [82, 89], az: [-29, -22], weight: 2 },
};

export function pickType(r: Rng): string {
  const entries = Object.entries(PITCH_SHAPES);
  let x = r() * entries.reduce((s, [, v]) => s + v.weight, 0);
  for (const [k, v] of entries) {
    x -= v.weight;
    if (x <= 0) return k;
  }
  return entries[0][0];
}

/** A plausible pitch of this type that crosses the plate at a random spot. */
export function makeTrajectory(r: Rng, type: string): Trajectory {
  const s = PITCH_SHAPES[type];
  const y0 = 50;
  const vy0 = -between(r, ...s.mph) * 1.467;
  const ay = between(r, 22, 34);
  const base = { x0: between(r, -3, -1), y0, z0: between(r, 5.2, 6.4), vx0: 0, vy0, vz0: 0, ax: between(r, -12, 12), ay, az: between(r, ...s.az) };
  const T = flightTime({ ...base })!; // depends only on the y terms, which are fixed above
  const px = between(r, -0.8, 0.8);
  const pz = between(r, 1.6, 3.4);
  return {
    ...base,
    vx0: (px - base.x0 - 0.5 * base.ax * T * T) / T,
    vz0: (pz - base.z0 - 0.5 * base.az * T * T) / T,
  };
}

export interface SidePoint {
  u: number; // 0 at 50 ft, 1 at the plate
  z: number; // feet
}

export function sidePath(t: Trajectory, n = 48): SidePoint[] {
  const T = flightTime(t);
  if (T === null) return [];
  return Array.from({ length: n + 1 }, (_, i) => {
    const [, y, z] = positionAt(t, (T * i) / n);
    return { u: (t.y0 - y) / (t.y0 - PLATE_Y), z };
  });
}

export interface Trail {
  type: string;
  color: string;
  pts: SidePoint[];
  ox: number; // screen px where the pitcher's end starts
  oy: number;
  length: number; // px from release to plate
  vscale: number; // px per foot of height (exaggerated)
  dir: 1 | -1; // 1 flies left -> right
  drift: number; // px of vertical wander over one flight
  period: number; // seconds per flight
  phase: number; // 0..1
}

export function makeTrails(seed: number, width: number, height: number, count: number): Trail[] {
  const r = mulberry32(seed);
  const out: Trail[] = [];
  for (let i = 0; i < count; i++) {
    const type = pickType(r);
    const pts = sidePath(makeTrajectory(r, type));
    const length = between(r, 0.35, 0.7) * width;
    const dir: 1 | -1 = r() < 0.5 ? 1 : -1;
    const free = Math.max(0, width - length);
    out.push({
      type, color: pitchColorCss(type), pts, length, dir,
      ox: dir === 1 ? between(r, 0, free) : between(r, 0, free) + length,
      oy: between(r, 0.12, 0.88) * height,
      vscale: between(r, 18, 32),
      drift: between(r, -40, 40),
      period: between(r, 9, 16),
      phase: r(),
    });
  }
  return out;
}

/** Screen position of a point on a trail, at flight progress `progress` (for the drift). */
export function toScreen(tr: Trail, p: SidePoint, progress = 0.5): { x: number; y: number } {
  return {
    x: tr.ox + tr.dir * p.u * tr.length,
    y: tr.oy - (p.z - 4) * tr.vscale + tr.drift * (progress - 0.5),
  };
}

/** Which part of the path is lit, and how visible it is, at progress 0..1 through one cycle. */
export function trailFrame(progress: number): { head: number; tail: number; alpha: number } {
  const p = Math.min(1, Math.max(0, progress));
  const head = Math.min(1, p / 0.7);
  const tail = Math.max(0, (p - 0.3) / 0.7);
  const fadeIn = Math.min(1, p / 0.08);
  const fadeOut = p > 0.85 ? Math.max(0, (1 - p) / 0.15) : 1;
  return { head, tail, alpha: fadeIn * fadeOut };
}

export const trailCount = (width: number): number => (width < 700 ? 4 : 8);

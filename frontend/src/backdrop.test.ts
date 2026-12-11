import { describe, expect, it } from "vitest";
import { makeTrails, makeTrajectory, mulberry32, PITCH_SHAPES, pickType, sidePath, toScreen, trailCount, trailFrame } from "./backdrop";
import { flightTime, plateCrossing } from "./trajectory";

describe("mulberry32", () => {
  it("is repeatable and stays in [0, 1)", () => {
    const a = mulberry32(7), b = mulberry32(7);
    const xs = Array.from({ length: 50 }, () => a());
    expect(xs).toEqual(Array.from({ length: 50 }, () => b()));
    expect(xs.every((x) => x >= 0 && x < 1)).toBe(true);
    expect(mulberry32(8)()).not.toBe(xs[0]);
  });
});

describe("makeTrajectory", () => {
  it("gives every pitch type a believable flight that crosses the plate near the zone", () => {
    const r = mulberry32(1);
    for (const type of Object.keys(PITCH_SHAPES)) {
      for (let i = 0; i < 20; i++) {
        const t = makeTrajectory(r, type);
        const T = flightTime(t)!;
        expect(T).toBeGreaterThan(0.33);
        expect(T).toBeLessThan(0.5);
        const c = plateCrossing(t)!;
        expect(Math.abs(c.plate_x)).toBeLessThan(0.85);
        expect(c.plate_z).toBeGreaterThan(1.5);
        expect(c.plate_z).toBeLessThan(3.5);
      }
    }
  });
  it("gives curveballs a higher arc than four-seamers (more vertical acceleration)", () => {
    const r = mulberry32(3);
    const arc = (type: string) => {
      const p = sidePath(makeTrajectory(r, type), 10);
      return p[5].z - (p[0].z + p[10].z) / 2; // how far the middle bulges above the straight line
    };
    const avg = (type: string) => Array.from({ length: 30 }, () => arc(type)).reduce((a, b) => a + b, 0) / 30;
    expect(avg("CU")).toBeGreaterThan(avg("FF"));
  });
  it("picks every type eventually and only known ones", () => {
    const r = mulberry32(5);
    const seen = new Set(Array.from({ length: 300 }, () => pickType(r)));
    expect([...seen].sort()).toEqual(Object.keys(PITCH_SHAPES).sort());
  });
});

describe("sidePath", () => {
  it("runs from the release end (u = 0) to the plate (u = 1)", () => {
    const pts = sidePath(makeTrajectory(mulberry32(2), "FF"), 10);
    expect(pts).toHaveLength(11);
    expect(pts[0].u).toBeCloseTo(0);
    expect(pts[10].u).toBeCloseTo(1);
    for (let i = 1; i < pts.length; i++) expect(pts[i].u).toBeGreaterThan(pts[i - 1].u);
  });
});

describe("makeTrails", () => {
  const trails = makeTrails(42, 1200, 800, 8);
  it("is deterministic for a seed and has the requested count", () => {
    expect(trails).toHaveLength(8);
    expect(makeTrails(42, 1200, 800, 8)).toEqual(trails);
    expect(makeTrails(43, 1200, 800, 8)).not.toEqual(trails);
  });
  it("keeps every trail's start and end inside the screen width", () => {
    for (const t of trails) {
      const a = toScreen(t, t.pts[0]).x, b = toScreen(t, t.pts[t.pts.length - 1]).x;
      expect(Math.min(a, b)).toBeGreaterThanOrEqual(-1e-6);
      expect(Math.max(a, b)).toBeLessThanOrEqual(1200 + 1e-6);
      expect(t.dir === 1 ? b > a : b < a).toBe(true);
    }
  });
  it("uses fewer trails on a phone-sized screen", () => {
    expect(trailCount(500)).toBeLessThan(trailCount(1400));
  });
});

describe("trailFrame", () => {
  it("fades in, advances the head, then lets the tail catch up and fades out", () => {
    expect(trailFrame(0)).toEqual({ head: 0, tail: 0, alpha: 0 });
    const mid = trailFrame(0.5);
    expect(mid.head).toBeGreaterThan(mid.tail);
    expect(mid.alpha).toBe(1);
    const end = trailFrame(1);
    expect(end.head).toBe(1);
    expect(end.tail).toBe(1);
    expect(end.alpha).toBe(0);
    expect(trailFrame(-3).head).toBe(0);
    expect(trailFrame(9).tail).toBe(1);
  });
});

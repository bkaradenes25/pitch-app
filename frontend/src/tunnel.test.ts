import { describe, expect, it } from "vitest";
import { bestPairs, gapCurve, gapInches, positionAtY, TUNNEL_FT, TUNNEL_Y, tunnelMetrics } from "./tunnel";
import { flightTime, PLATE_Y } from "./trajectory";
import type { Trajectory } from "./types";

const FF: Trajectory = { x0: -1.8, y0: 50, z0: 5.9, vx0: 5, vy0: -136, vz0: -4, ax: -8, ay: 25, az: -15 };
const withAz = (az: number): Trajectory => ({ ...FF, az });

describe("tunnel point", () => {
  it("is 23.8 ft out from the front of the plate", () => {
    expect(TUNNEL_Y - PLATE_Y).toBeCloseTo(TUNNEL_FT);
  });
  it("positionAtY puts the ball at that depth, and null if it never gets there", () => {
    expect(positionAtY(FF, 30)![1]).toBeCloseTo(30, 9);
    expect(positionAtY({ ...FF, vy0: 0, ay: 0 }, 30)).toBeNull();
  });
});

describe("tunnelMetrics", () => {
  it("for two pitches that differ only in vertical break, matches the closed form (gap ~ time squared)", () => {
    const a = FF, b = withAz(-30);
    const m = tunnelMetrics(a, b)!;
    const T = flightTime(a)!, t1 = flightTime(a, TUNNEL_Y)!;
    expect(m.plateGapIn).toBeCloseTo(12 * 0.5 * 15 * T * T, 6);
    expect(m.tunnelGapIn).toBeCloseTo(12 * 0.5 * 15 * t1 * t1, 6);
    expect(m.ratio).toBeCloseTo((T / t1) ** 2, 6);
    expect(m.timeGapMs).toBeCloseTo(0, 6); // same speed, so they arrive together
  });
  it("floors the tunnel gap so identical pitches do not divide by zero", () => {
    const m = tunnelMetrics(FF, FF)!;
    expect(m.tunnelGapIn).toBeCloseTo(0, 9);
    expect(m.ratio).toBeCloseTo(0, 9);
    expect(Number.isFinite(m.ratio)).toBe(true);
  });
  it("reports a slower pitch arriving later", () => {
    const slow: Trajectory = { ...FF, vy0: -118 };
    expect(tunnelMetrics(FF, slow)!.timeGapMs).toBeGreaterThan(20);
    expect(tunnelMetrics(slow, FF)!.timeGapMs).toBeLessThan(-20);
  });
  it("is null when a pitch never arrives", () => {
    expect(tunnelMetrics(FF, { ...FF, vy0: 0, ay: 0 })).toBeNull();
  });
});

describe("gapCurve", () => {
  it("starts at zero for pitches released from the same spot and grows toward the plate", () => {
    const c = gapCurve(FF, withAz(-30), 20);
    expect(c).toHaveLength(21);
    expect(c[0].gapIn).toBeCloseTo(0, 6);
    expect(c[0].y).toBeCloseTo(50);
    expect(c[20].y).toBeCloseTo(PLATE_Y);
    for (let i = 1; i < c.length; i++) expect(c[i].gapIn).toBeGreaterThanOrEqual(c[i - 1].gapIn - 1e-9);
    expect(c[20].gapIn).toBeCloseTo(gapInches(FF, withAz(-30), PLATE_Y)!, 9);
  });
});

describe("bestPairs", () => {
  const path = (traj: Trajectory) => ({ n: 100, traj });
  const paths = { FF: path(FF), SL: path(withAz(-30)), CU: path(withAz(-44)), FC: path(withAz(-15.5)) };
  it("ranks by separation ratio and skips pairs that barely separate", () => {
    const pairs = bestPairs(paths, 10);
    expect(pairs.every((p) => p.metrics.plateGapIn >= 6)).toBe(true);
    expect(pairs.some((p) => p.a === "FC" && p.b === "FF")).toBe(false); // 0.5 ft/s^2 apart: no separation
    for (let i = 1; i < pairs.length; i++) expect(pairs[i - 1].metrics.ratio).toBeGreaterThanOrEqual(pairs[i].metrics.ratio);
  });
  it("honours the limit and copes with fewer than two pitch types", () => {
    expect(bestPairs(paths, 2)).toHaveLength(2);
    expect(bestPairs({ FF: path(FF) })).toEqual([]);
    expect(bestPairs({})).toEqual([]);
  });
});

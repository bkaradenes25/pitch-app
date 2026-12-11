import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";
import { TunnelPlots } from "./TunnelPlots";
import { PLATE_Y } from "../trajectory";
import { TUNNEL_Y } from "../tunnel";
import type { Trajectory } from "../types";

const FF: Trajectory = { x0: -1.8, y0: 50, z0: 5.9, vx0: 5, vy0: -136, vz0: -4, ax: -8, ay: 25, az: -15 };
const SL: Trajectory = { ...FF, vy0: -125, az: -28, vx0: 6.5 };

describe("TunnelPlots", () => {
  it("draws both flights in the side and hitter's views plus one gap curve, and a ball per pitch in each view", () => {
    const { container } = render(<TunnelPlots a={{ type: "FF", traj: FF }} b={{ type: "SL", traj: SL }} y={TUNNEL_Y} />);
    expect(container.querySelectorAll("svg")).toHaveLength(3);
    expect(container.querySelectorAll("polyline")).toHaveLength(5); // 2 side + 2 hitter + 1 gap
    expect(container.querySelectorAll("circle")).toHaveLength(6); // side: 2 balls; hitter: 2 rings + 2 balls
    expect(container.querySelectorAll("line.t-link")).toHaveLength(1);
  });
  it("still renders at the two ends of the flight", () => {
    for (const y of [50, PLATE_Y]) {
      const { container } = render(<TunnelPlots a={{ type: "FF", traj: FF }} b={{ type: "SL", traj: SL }} y={y} />);
      expect(container.querySelectorAll("circle").length).toBeGreaterThanOrEqual(4);
    }
  });
});

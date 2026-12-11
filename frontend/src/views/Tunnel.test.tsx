import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import { Tunnel } from "./Tunnel";
import type { Trajectory } from "../types";

const FF: Trajectory = { x0: -1.8, y0: 50, z0: 5.9, vx0: 5, vy0: -136, vz0: -4, ax: -8, ay: 25, az: -15 };
const paths = {
  pitcher_id: 1,
  name: "Test Pitcher",
  paths: {
    FF: { n: 100, traj: FF },
    SL: { n: 80, traj: { ...FF, vy0: -125, az: -28, vx0: 6.5 } },
    CH: { n: 40, traj: { ...FF, vy0: -122, az: -24 } },
  },
};

function serve(body: unknown) {
  vi.stubGlobal(
    "fetch",
    vi.fn((url: string) =>
      Promise.resolve({
        ok: true,
        json: () => Promise.resolve(url.includes("/pitchers") ? [{ pitcher_id: 1, name: "Test Pitcher", pitches: ["FF", "SL"] }] : body),
      }),
    ),
  );
}

describe("Tunnel view", () => {
  beforeEach(() => vi.unstubAllGlobals());

  it("compares the best pair by default and shows the numbers, the plots and the honest caveat", async () => {
    serve(paths);
    const { container } = render(<Tunnel />);
    expect(await screen.findByText("Gap at the decision point")).toBeInTheDocument();
    expect(screen.getByText("Gap at the plate")).toBeInTheDocument();
    expect(screen.getByText("Separation ratio")).toBeInTheDocument();
    expect(screen.getByText(/Best tunnels for this pitcher/)).toBeInTheDocument();
    expect(screen.getByText(/debated/)).toBeInTheDocument();
    expect(container.querySelectorAll(".tplots svg")).toHaveLength(3);
  });

  it("moves the scrubber and reports the gap at that spot", async () => {
    serve(paths);
    render(<Tunnel />);
    const slider = await screen.findByLabelText("Distance travelled");
    fireEvent.change(slider, { target: { value: "100" } });
    expect(screen.getByText(/0\.0 ft from the plate/)).toBeInTheDocument();
  });

  it("explains how to build the data when a pitcher has no paths", async () => {
    serve({ pitcher_id: 1, name: "Test Pitcher", paths: {} });
    render(<Tunnel />);
    expect(await screen.findByText(/build_paths\.py/)).toBeInTheDocument();
  });

  it("says so when there is only one pitch to compare", async () => {
    serve({ pitcher_id: 1, name: "Test Pitcher", paths: { FF: { n: 50, traj: FF } } });
    render(<Tunnel />);
    expect(await screen.findByText(/only one pitch/)).toBeInTheDocument();
  });
});

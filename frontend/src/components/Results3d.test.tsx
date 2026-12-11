import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import { barWidth } from "../format";
import { Results, type ResultsData } from "./Results";

vi.mock("./Pitch3D", () => ({ default: () => <div>pitch3d-mock</div> }));

const grid = [{ plate_x: 0, plate_z: 2.5, prob: 0.7 }];
const data: ResultsData = {
  used_default_arsenal: false,
  recommendations: [
    { pitch_type: "FF", success_prob: 0.7, n_samples: 30, locations_source: "pitcher",
      best_location: { plate_x: 0, plate_z: 2.5 }, best_cell_prob: 0.7, grid },
  ],
};

describe("Results 2D/3D toggle", () => {
  it("starts in 2D, loads the 3D view only when asked, and switches back", async () => {
    const { container } = render(<Results data={data} />);
    expect(container.querySelector("svg")).toBeInTheDocument();
    expect(screen.queryByText("pitch3d-mock")).not.toBeInTheDocument();
    fireEvent.click(screen.getByText("3D"));
    expect(await screen.findByText("pitch3d-mock")).toBeInTheDocument();
    expect(container.querySelector("svg")).not.toBeInTheDocument();
    fireEvent.click(screen.getByText("2D"));
    expect(container.querySelector("svg")).toBeInTheDocument();
  });
});

describe("Results with the run-value model", () => {
  const runGrid = [
    { plate_x: -0.7, plate_z: 2.5, prob: 0.5, rv: -0.01 },
    { plate_x: 0, plate_z: 2.5, prob: 0.6, rv: 0.03 },
  ];
  const withRuns: ResultsData = {
    metric: "rv",
    used_default_arsenal: false,
    recommendations: [
      { pitch_type: "SL", success_prob: 0.55, exp_runs: 0.021, n_samples: 30, locations_source: "pitcher",
        best_location: { plate_x: 0, plate_z: 2.5 }, best_cell_prob: 0.6, grid: runGrid },
      { pitch_type: "FF", success_prob: 0.6, exp_runs: -0.004, n_samples: 30, locations_source: "pitcher",
        best_location: { plate_x: 0, plate_z: 2.5 }, best_cell_prob: 0.6, grid: runGrid },
    ],
  };

  it("shows runs saved per 100 pitches, with the success chance beside it, and heatmap cells in runs", () => {
    render(<Results data={withRuns} />);
    expect(screen.getByText("+2.1")).toBeInTheDocument();
    expect(screen.getByText("−0.4")).toBeInTheDocument();
    expect(screen.getByText("+3.0")).toBeInTheDocument(); // the best cell, in runs
  });

  it("lets the heatmap switch back to success percentages", () => {
    render(<Results data={withRuns} />);
    fireEvent.click(screen.getByText("Success %"));
    expect(screen.getByText("60.0%")).toBeInTheDocument();
    expect(screen.queryByText("+3.0")).not.toBeInTheDocument();
  });

  it("has no measure toggle and keeps percentages when the data has no runs", () => {
    render(<Results data={data} />);
    expect(screen.queryByText("Runs saved")).not.toBeInTheDocument();
    expect(screen.getAllByText("70.0%").length).toBeGreaterThan(0);
  });
});

describe("barWidth", () => {
  it("gives the best the full width, the worst a stub, and copes with ties and negatives", () => {
    expect(barWidth(0.03, [0.03, -0.02, 0.01])).toBe(100);
    expect(barWidth(-0.02, [0.03, -0.02, 0.01])).toBe(12);
    expect(barWidth(0.01, [0.01, 0.01])).toBe(100);
  });
});

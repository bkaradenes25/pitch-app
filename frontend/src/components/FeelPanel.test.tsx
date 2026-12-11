import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import { FeelPanel } from "./FeelPanel";
import type { FeelGame, FeelPoint } from "../types";

const pt = (index: number, n: number, score: number | null, velo: number | null = 0): FeelPoint => ({
  index, n, pitch_type: "FF", inning: 1, score, game_score: score,
  recent: { velo, spin: 0.1, shape: null, release: -0.4 },
});
const game = (points: FeelPoint[], has_baselines = true): FeelGame => ({
  has_baselines, window: 15, pitchers: [{ pitcher_id: 1, name: "A", points }],
});
const many = Array.from({ length: 20 }, (_, i) => pt(i, i + 1, 50 + i));

describe("FeelPanel", () => {
  it("shows the latest score, a label, the trend and the four parts", () => {
    const { container } = render(<FeelPanel game={game(many)} pitcherId={1} upTo={19} />);
    expect(screen.getByLabelText("Feel score")).toHaveTextContent("69");
    expect(screen.getByText("Sharper than his usual")).toBeInTheDocument();
    expect(container.querySelectorAll("polyline")).toHaveLength(1);
    expect(container.querySelectorAll(".feel-part")).toHaveLength(4);
    expect(screen.getByText("-0.40")).toBeInTheDocument();
    expect(screen.getByText("–")).toBeInTheDocument(); // movement shape could not be judged
    expect(screen.getByText(/not yet shown that it predicts/)).toBeInTheDocument();
  });
  it("does not peek at pitches that have not been replayed yet", () => {
    render(<FeelPanel game={game(many)} pitcherId={1} upTo={4} />);
    expect(screen.getByLabelText("Feel score")).toHaveTextContent("54");
    expect(screen.getByText("Too early to tell")).toBeInTheDocument();
  });
  it("explains how to build the baselines when there are none", () => {
    render(<FeelPanel game={game(many, false)} pitcherId={1} upTo={19} />);
    expect(screen.getByText(/build_feel_baselines\.py/)).toBeInTheDocument();
  });
  it("says there is no history for a pitcher whose pitches cannot be judged", () => {
    render(<FeelPanel game={game([pt(0, 1, null, null)])} pitcherId={1} upTo={0} />);
    expect(screen.getByText(/Not enough history/)).toBeInTheDocument();
  });
  it("renders nothing without data, or before this pitcher's first pitch", () => {
    const { container, rerender } = render(<FeelPanel game={null} pitcherId={1} upTo={5} />);
    expect(container).toBeEmptyDOMElement();
    rerender(<FeelPanel game={game(many)} pitcherId={1} upTo={-1} />);
    expect(container).toBeEmptyDOMElement();
  });
});

import { describe, expect, it } from "vitest";
import { feelLabel, signed, visiblePoints } from "./feel";
import type { FeelGame, FeelPoint } from "./types";

const pt = (index: number, n: number, score: number | null = 50): FeelPoint => ({
  index, n, pitch_type: "FF", inning: 1, score, game_score: score,
  recent: { velo: 0, spin: 0, shape: 0, release: 0 },
});

describe("feelLabel", () => {
  it("withholds a verdict early and when there is no baseline", () => {
    expect(feelLabel(80, 3)).toBe("Too early to tell");
    expect(feelLabel(null, 40)).toMatch(/Not enough history/);
  });
  it("reads the bands", () => {
    expect(feelLabel(60, 30)).toBe("Sharper than his usual");
    expect(feelLabel(59.9, 30)).toBe("About his normal");
    expect(feelLabel(40, 30)).toBe("About his normal");
    expect(feelLabel(39.9, 30)).toBe("Off his normal");
  });
});

describe("visiblePoints", () => {
  const game: FeelGame = {
    has_baselines: true, window: 15,
    pitchers: [{ pitcher_id: 1, name: "A", points: [pt(0, 1), pt(1, 2), pt(5, 3)] }, { pitcher_id: 2, name: "B", points: [pt(2, 1)] }],
  };
  it("shows only what has been replayed so far, for the right pitcher", () => {
    expect(visiblePoints(game, 1, 1).map((p) => p.index)).toEqual([0, 1]);
    expect(visiblePoints(game, 1, -1)).toEqual([]);
    expect(visiblePoints(game, 2, 9).map((p) => p.index)).toEqual([2]);
  });
  it("is empty for an unknown pitcher or no data", () => {
    expect(visiblePoints(game, 3, 9)).toEqual([]);
    expect(visiblePoints(null, 1, 9)).toEqual([]);
  });
});

describe("signed", () => {
  it("shows the sign", () => {
    expect(signed(0.234)).toBe("+0.23");
    expect(signed(-1.5)).toBe("-1.50");
    expect(signed(0)).toBe("0.00");
    expect(signed(null)).toBe("–");
  });
});

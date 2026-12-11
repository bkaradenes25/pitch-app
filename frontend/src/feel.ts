import type { FeelComponents, FeelGame, FeelPoint } from "./types";

export const MIN_PITCHES_TO_JUDGE = 8; // earlier than this the score is mostly "no evidence yet"

export const FEEL_PARTS: { key: keyof FeelComponents; label: string; hint: string }[] = [
  { key: "velo", label: "Velocity", hint: "faster than his usual for each pitch type = right" },
  { key: "spin", label: "Spin", hint: "more spin than usual = right" },
  { key: "shape", label: "Movement shape", hint: "closer to his usual break = right" },
  { key: "release", label: "Release point", hint: "closer to his usual release spot = right" },
];

/** Plain-language read of a score; no verdict until there are enough pitches. */
export function feelLabel(score: number | null, n: number): string {
  if (score === null) return "Not enough history for this pitcher";
  if (n < MIN_PITCHES_TO_JUDGE) return "Too early to tell";
  if (score >= 60) return "Sharper than his usual";
  if (score >= 40) return "About his normal";
  return "Off his normal";
}

/** The pitches a viewer has already seen: one pitcher's points up to a row of the game. */
export function visiblePoints(game: FeelGame | null, pitcherId: number, upTo: number): FeelPoint[] {
  const p = game?.pitchers.find((x) => x.pitcher_id === pitcherId);
  return p ? p.points.filter((pt) => pt.index <= upTo) : [];
}

export const signed = (v: number | null): string => (v === null ? "–" : (v > 0 ? "+" : "") + v.toFixed(2));

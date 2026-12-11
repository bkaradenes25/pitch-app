import { FEEL_PARTS, feelLabel, signed, visiblePoints } from "../feel";
import type { FeelGame } from "../types";

interface Props {
  game: FeelGame | null;
  pitcherId: number;
  upTo: number; // last row of the game the viewer has seen
}

const W = 320;
const H = 90;

/** A pitcher's feel so far: a 0-100 score against his own normal, its trend, and the four parts behind it. */
export function FeelPanel({ game, pitcherId, upTo }: Props) {
  if (!game) return null;
  const pts = visiblePoints(game, pitcherId, upTo);
  if (!game.has_baselines) {
    return (
      <div className="feel">
        <h3>Feel</h3>
        <p className="muted">
          No baselines yet. Run <code>python build_feel_baselines.py</code> in the backend folder (and rebuild Docker if you use it).
        </p>
      </div>
    );
  }
  const last = pts[pts.length - 1];
  if (!last) return null;
  const scored = pts.filter((p) => p.score !== null);
  const x = (n: number) => 6 + ((n - 1) / Math.max(1, last.n - 1)) * (W - 12);
  const y = (s: number) => H - 6 - (s / 100) * (H - 12);
  const line = scored.map((p) => `${x(p.n).toFixed(1)},${y(p.score as number).toFixed(1)}`).join(" ");
  const tip = scored[scored.length - 1];

  return (
    <div className="feel">
      <h3>
        Feel <small className="muted">(vs his own normal)</small>
      </h3>
      <div className="feel-head">
        <div className="feel-score" aria-label="Feel score">
          {last.score === null ? "–" : Math.round(last.score)}
        </div>
        <div>
          <div>{feelLabel(last.score, last.n)}</div>
          <div className="muted">
            last {Math.min(last.n, game.window)} pitches
            {last.game_score !== null && last.n > game.window ? ` · whole game ${Math.round(last.game_score)}` : ""} · pitch {last.n}
          </div>
        </div>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="feel-spark" role="img" aria-label="Feel score over the game">
        <line x1="6" x2={W - 6} y1={y(50)} y2={y(50)} className="t-axis" strokeDasharray="4 4" />
        {scored.length > 1 && <polyline points={line} fill="none" className="t-gap" strokeWidth="2" />}
        {tip && <circle cx={x(tip.n)} cy={y(tip.score as number)} r="3.5" className="feel-dot" />}
        <text x="8" y="12" className="t-label">100</text>
        <text x="8" y={H - 8} className="t-label">0</text>
      </svg>
      <div className="feel-parts">
        {FEEL_PARTS.map((p) => {
          const v = last.recent[p.key];
          const w = v === null ? 0 : Math.min(1, Math.abs(v) / 1.5) * 50;
          return (
            <div key={p.key} className="feel-part" title={p.hint}>
              <span>{p.label}</span>
              <div className="feel-bar">
                <div className={"feel-fill " + (v !== null && v < 0 ? "neg" : "pos")} style={{ width: `${w}%`, left: v !== null && v < 0 ? `${50 - w}%` : "50%" }} />
              </div>
              <span className="val">{signed(v)}</span>
            </div>
          );
        })}
      </div>
      <p className="muted">
        50 is his normal for each pitch type, built from his regular-season pitches before this game. It describes how consistent he is
        with himself, not his mental state, and we have not yet shown that it predicts results.
      </p>
    </div>
  );
}

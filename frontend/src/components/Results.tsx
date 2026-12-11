import { lazy, Suspense, useState } from "react";
import { pct, runs100, stuffLine, type Metric } from "../format";
import type { PitchRec, PlotPitch, Recommendation } from "../types";
import { BatterCard } from "./BatterCard";
import { StrikeZone } from "./StrikeZone";

const Pitch3D = lazy(() => import("./Pitch3D")); // three.js only loads when the 3D view is first opened

export type ResultsData = Pick<Recommendation, "recommendations" | "used_default_arsenal" | "batter"> &
  Partial<Pick<Recommendation, "metric">>;

interface BarsProps {
  recs: PitchRec[];
  current: string;
  onSelect: (pitchType: string) => void;
}

/** Bar length for a value among its peers: the best is full, the worst keeps a visible stub (runs can be negative). */
export function barWidth(v: number, values: number[]): number {
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  return hi > lo ? 12 + (88 * (v - lo)) / (hi - lo) : 100;
}

function Bars({ recs, current, onSelect }: BarsProps) {
  const runs = recs.every((r) => r.exp_runs != null); // the run-value model is installed: show runs saved
  const values = recs.map((r) => (runs ? (r.exp_runs as number) : r.success_prob));
  const max = Math.max(...values);
  return (
    <>
      {recs.map((r, i) => (
        <div
          key={r.pitch_type}
          onClick={() => onSelect(r.pitch_type)}
          className={"bar-row" + (r.pitch_type === current ? " sel" : "")}
        >
          <span className="pt">{r.pitch_type}</span>
          <div className="bar">
            <div style={{ width: `${runs ? barWidth(values[i], values) : (values[i] / max) * 100}%` }} />
          </div>
          <span className="val">
            {runs ? runs100(values[i]) : pct(values[i])}
            {runs && <small className="muted"> · {pct(r.success_prob)}</small>}
          </span>
        </div>
      ))}
    </>
  );
}

interface Props {
  data: ResultsData | null;
  pitches?: PlotPitch[];
}

export function Results({ data, pitches }: Props) {
  const [sel, setSel] = useState<string | null>(null);
  const [mode, setMode] = useState<"2d" | "3d">("2d");
  const [chosen, setChosen] = useState<Metric>("rv");
  if (!data) return <p className="muted">Loading…</p>;
  const recs = data.recommendations;
  const cur = recs.find((r) => r.pitch_type === sel) ?? recs[0];
  const hasRuns = recs.every((r) => r.exp_runs != null);
  const metric: Metric = hasRuns ? chosen : "prob";
  return (
    <div className="results">
      <div>
        <h3>
          Recommended: <span className="hl">{recs[0].pitch_type}</span>
        </h3>
        <Bars recs={recs} current={cur.pitch_type} onSelect={setSel} />
        {hasRuns ? (
          <p className="muted">
            Bar = expected runs saved per 100 pitches (positive = good for the pitcher) if thrown where this pitcher
            usually locates it in this kind of count; the small number is the chance of a good outcome. Estimates from
            a model, not guarantees.
          </p>
        ) : (
          <p className="muted">
            Bar = model's average success if thrown where this pitcher usually locates it in this kind of count.
            Heatmap = success if located at that exact spot.
          </p>
        )}
        {data.used_default_arsenal && (
          <p className="muted">Pitcher not in training data: using a default arsenal.</p>
        )}
        {data.batter && <BatterCard batter={data.batter} />}
      </div>
      <div>
        <h3>
          {cur.pitch_type} location heatmap <small className="muted">(catcher's view)</small>
        </h3>
        <div className="view-toggle" role="group" aria-label="Heatmap view">
          {(["2d", "3d"] as const).map((m) => (
            <button key={m} className={m === mode ? "on" : ""} aria-pressed={m === mode} onClick={() => setMode(m)}>
              {m.toUpperCase()}
            </button>
          ))}
        </div>
        {hasRuns && (
          <div className="view-toggle" role="group" aria-label="Heatmap measure">
            {(["rv", "prob"] as const).map((m) => (
              <button key={m} className={m === metric ? "on" : ""} aria-pressed={m === metric} onClick={() => setChosen(m)}>
                {m === "rv" ? "Runs saved" : "Success %"}
              </button>
            ))}
          </div>
        )}
        {cur.stuff && <p className="muted">{stuffLine(cur.stuff)}</p>}
        {mode === "2d" ? (
          <StrikeZone rec={cur} pitches={pitches} metric={metric} />
        ) : (
          <Suspense fallback={<p className="muted">Loading 3D view…</p>}>
            <Pitch3D rec={cur} pitches={pitches} metric={metric} />
          </Suspense>
        )}
      </div>
    </div>
  );
}

import { lazy, Suspense, useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { TunnelPlots } from "../components/TunnelPlots";
import { errMsg } from "../format";
import { PLATE_Y, plateCrossing } from "../trajectory";
import { bestPairs, gapInches, TUNNEL_FT, TUNNEL_Y, tunnelMetrics } from "../tunnel";
import type { PitchPath, Pitcher, PitcherPaths, PlotPitch } from "../types";

const Pitch3D = lazy(() => import("../components/Pitch3D"));
const RANGE = 50 - PLATE_Y;
const START_PCT = Math.round(((50 - TUNNEL_Y) / RANGE) * 100); // scrubber starts at the decision point
const inch = (v: number) => `${v.toFixed(1)} in`;

function Stat({ label, value, note }: { label: string; value: string; note: string }) {
  return (
    <div className="stat">
      <div className="stat-v">{value}</div>
      <div className="stat-l">{label}</div>
      <div className="muted">{note}</div>
    </div>
  );
}

function asPlot(type: string, p: PitchPath): PlotPitch {
  const c = plateCrossing(p.traj);
  return { type, traj: p.traj, plate_x: c?.plate_x ?? null, plate_z: c?.plate_z ?? null };
}

export function Tunnel() {
  const [pitchers, setPitchers] = useState<Pitcher[]>([]);
  const [pid, setPid] = useState<number | null>(null);
  const [data, setData] = useState<PitcherPaths | null>(null);
  const [a, setA] = useState("");
  const [b, setB] = useState("");
  const [pct, setPct] = useState(START_PCT);
  const [mode, setMode] = useState<"2d" | "3d">("2d");
  const [err, setErr] = useState("");

  useEffect(() => {
    api<Pitcher[]>("/pitchers")
      .then((p) => {
        setPitchers(p);
        setPid(p[0]?.pitcher_id ?? null);
      })
      .catch((e: unknown) => setErr("Backend unreachable: " + errMsg(e)));
  }, []);

  useEffect(() => {
    if (pid == null) return;
    let alive = true;
    setData(null);
    api<PitcherPaths>(`/paths/${pid}`)
      .then((d) => {
        if (!alive) return;
        setData(d);
        setErr("");
        const best = bestPairs(d.paths, 1)[0];
        const types = Object.keys(d.paths).sort((x, y) => d.paths[y].n - d.paths[x].n);
        setA(best?.a ?? types[0] ?? "");
        setB(best?.b ?? types[1] ?? "");
      })
      .catch((e: unknown) => {
        if (alive) setErr(errMsg(e));
      });
    return () => {
      alive = false;
    };
  }, [pid]);

  const paths = useMemo(() => data?.paths ?? {}, [data]);
  const types = Object.keys(paths).sort();
  const pa = paths[a];
  const pb = paths[b];
  const ready = !!pa && !!pb && a !== b;
  const metrics = useMemo(() => (ready ? tunnelMetrics(pa.traj, pb.traj) : null), [ready, pa, pb]);
  const pairs = useMemo(() => bestPairs(paths, 3), [paths]);
  const y = 50 - (pct / 100) * RANGE;
  const here = ready ? gapInches(pa.traj, pb.traj, y) : null;
  const plots = useMemo(() => (ready ? [asPlot(a, pa), asPlot(b, pb)] : []), [ready, a, b, pa, pb]);

  return (
    <>
      <div className="controls">
        <label>
          pitcher
          <select value={pid ?? ""} onChange={(e) => setPid(Number(e.target.value))}>
            {pitchers.map((p) => (
              <option key={p.pitcher_id} value={p.pitcher_id}>
                {p.name}
              </option>
            ))}
          </select>
        </label>
        <label>
          pitch A
          <select value={a} onChange={(e) => setA(e.target.value)}>
            {types.map((t) => (
              <option key={t}>{t}</option>
            ))}
          </select>
        </label>
        <label>
          pitch B
          <select value={b} onChange={(e) => setB(e.target.value)}>
            {types.map((t) => (
              <option key={t}>{t}</option>
            ))}
          </select>
        </label>
      </div>
      {err && <p className="err">{err}</p>}
      {data && types.length === 0 && (
        <p className="muted">
          No flight paths for this pitcher yet. Run <code>python get_data.py --refresh</code> and then{" "}
          <code>python build_paths.py</code> in the backend folder (and rebuild Docker if you use it).
        </p>
      )}
      {data && types.length === 1 && <p className="muted">This pitcher has only one pitch with enough tracked throws to compare.</p>}
      {data && types.length > 1 && !ready && <p className="muted">Pick two different pitches to compare.</p>}

      {ready && (
        <div className="results tunnel">
          <div>
            <h3>
              {a} vs {b}
            </h3>
            {metrics ? (
              <div className="stats">
                <Stat label="Gap at the decision point" value={inch(metrics.tunnelGapIn)} note={`${TUNNEL_FT} ft out: smaller looks more alike`} />
                <Stat label="Gap at the plate" value={inch(metrics.plateGapIn)} note="bigger is harder to cover with one swing" />
                <Stat label="Separation ratio" value={`${metrics.ratio.toFixed(1)}x`} note="plate gap / decision-point gap" />
                <Stat
                  label={`${b} arrives`}
                  value={`${Math.abs(metrics.timeGapMs).toFixed(0)} ms ${metrics.timeGapMs >= 0 ? "later" : "earlier"}`}
                  note={`${metrics.aMs.toFixed(0)} ms vs ${metrics.bMs.toFixed(0)} ms from 50 ft`}
                />
              </div>
            ) : (
              <p className="muted">These two paths could not be compared.</p>
            )}
            {pairs.length > 0 && (
              <>
                <h3>Best tunnels for this pitcher</h3>
                {pairs.map((p) => (
                  <div key={p.a + p.b} className={"bar-row" + (p.a === a && p.b === b ? " sel" : "")} onClick={() => {
                      setA(p.a);
                      setB(p.b);
                    }}>
                    <span className="pt">
                      {p.a} / {p.b}
                    </span>
                    <span className="val">{p.metrics.ratio.toFixed(1)}x</span>
                  </div>
                ))}
              </>
            )}
            <p className="muted">
              Uses this pitcher's <em>average</em> flight for each pitch, not any single throw. The decision point is a convention
              ({TUNNEL_FT} ft from the plate, about the last 0.18 s). Tunneling is a popular idea, but how much it matters for
              results is debated, and the recommendation model does not use it.
            </p>
          </div>
          <div>
            <div className="view-toggle" role="group" aria-label="Tunnel view">
              {(["2d", "3d"] as const).map((m) => (
                <button key={m} className={m === mode ? "on" : ""} aria-pressed={m === mode} onClick={() => setMode(m)}>
                  {m.toUpperCase()}
                </button>
              ))}
            </div>
            {mode === "2d" ? (
              <>
                <TunnelPlots a={{ type: a, traj: pa.traj }} b={{ type: b, traj: pb.traj }} y={y} />
                <label className="scrub">
                  <input
                    type="range"
                    min={0}
                    max={100}
                    value={pct}
                    aria-label="Distance travelled"
                    onChange={(e) => setPct(Number(e.target.value))}
                  />
                  <span className="muted">
                    {(y - PLATE_Y).toFixed(1)} ft from the plate{here !== null ? ` · gap ${inch(here)}` : ""}
                  </span>
                </label>
              </>
            ) : (
              <Suspense fallback={<p className="muted">Loading 3D view…</p>}>
                <Pitch3D pitches={plots} playAll marker={TUNNEL_Y} />
              </Suspense>
            )}
          </div>
        </div>
      )}
    </>
  );
}

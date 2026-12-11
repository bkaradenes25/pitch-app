"""
build_paths.py -- the average flight path of every pitch type each pitcher throws (for the Tunnel view).

    python build_paths.py        # needs data/ (get_data.py --refresh, so the tracking columns exist)

Writes artifacts/pitch_paths.json: {"pitchers": {pitcher_id: {pitch_type: {"n": count, "traj": {nine numbers}}}}}.
Each pitch is turned into its nine flight numbers (see trajectory.py) and the numbers are averaged.
Position is linear in those numbers, so the averaged path is the average path at every moment.
Pitch types a pitcher threw fewer than MIN_PATH_PITCHES times are left out. Uses all pitches in data/
(regular season and postseason), so it is a description of how each pitcher throws, not a model input.
"""
import json
import os

import numpy as np
import pandas as pd

from trajectory import KEYS, PLATE_Y, START_Y

MIN_PATH_PITCHES = 30
NEEDED = ["plate_x", "plate_z", "vx0", "vy0", "vz0", "ax", "ay", "az"]
ART = os.environ.get("ARTIFACT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts"))


def _arrival_time(vy0, ay):
    """Vectorised trajectory.time_to_y from y = 50 ft to the front of the plate (NaN where it never arrives)."""
    a, b, c = 0.5 * ay, vy0, START_Y - PLATE_Y
    with np.errstate(divide="ignore", invalid="ignore"):
        disc = b * b - 4 * a * c
        r = np.sqrt(np.where(disc >= 0, disc, np.nan))
        r1, r2 = (-b - r) / (2 * a), (-b + r) / (2 * a)
        lo = np.minimum(np.where(r1 > 0, r1, np.inf), np.where(r2 > 0, r2, np.inf))
        t = np.where(np.abs(a) < 1e-9, np.where(np.abs(b) < 1e-9, np.nan, -c / b), lo)
    return np.where(np.isfinite(t) & (t > 0), t, np.nan)


def flight_columns(df: pd.DataFrame) -> pd.DataFrame:
    """The nine flight numbers for every row (NaN where the tracking columns are missing or unusable)."""
    num = {c: pd.to_numeric(df[c], errors="coerce").to_numpy(float) for c in NEEDED}
    t = _arrival_time(num["vy0"], num["ay"])
    out = pd.DataFrame({k: num[k] for k in ("vx0", "vy0", "vz0", "ax", "ay", "az")}, index=df.index)
    out["x0"] = num["plate_x"] - num["vx0"] * t - 0.5 * num["ax"] * t * t
    out["z0"] = num["plate_z"] - num["vz0"] * t - 0.5 * num["az"] * t * t
    out["y0"] = START_Y
    out = out[list(KEYS)]
    out[~np.isfinite(t) | ~np.isfinite(out).all(axis=1).to_numpy()] = np.nan
    return out


def paths_from_frame(df: pd.DataFrame, min_n: int = MIN_PATH_PITCHES) -> dict:
    missing = [c for c in NEEDED + ["pitcher", "pitch_type"] if c not in df.columns]
    if missing:
        raise SystemExit(f"Data lacks {missing}. Run: python get_data.py --refresh")
    flights = flight_columns(df)
    work = pd.concat([df[["pitcher", "pitch_type"]], flights], axis=1).dropna()
    out = {}
    for (pid, pt), g in work.groupby(["pitcher", "pitch_type"]):
        if len(g) < min_n:
            continue
        mean = g[list(KEYS)].mean()
        out.setdefault(str(int(pid)), {})[str(pt)] = {
            "n": int(len(g)), "traj": {k: round(float(mean[k]), 4) for k in KEYS}}
    return {"pitchers": out}


def main():
    import train
    paths = paths_from_frame(train.load_pitches())
    os.makedirs(ART, exist_ok=True)
    out = os.path.join(ART, "pitch_paths.json")
    json.dump(paths, open(out, "w"), separators=(",", ":"))
    n_types = sum(len(v) for v in paths["pitchers"].values())
    print(f"Saved {len(paths['pitchers']):,} pitchers, {n_types:,} pitch types -> {out} "
          f"({os.path.getsize(out) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()

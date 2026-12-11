"""
feel.py -- how a pitcher's game looks next to his own normal ("feel", step 1: stuff and release).

For every pitch we measure how far it sits from this pitcher's usual version of that pitch type:
  velo     velocity (above normal = positive)
  spin     spin rate (above normal = positive)
  shape    how far the movement (pfx_x, pfx_z) is from his usual shape (closer than usual = positive)
  release  how far the 50-ft release position (x0, z0) is from his usual spot (closer than usual = positive)
Each is a z-score against his baseline for that pitch type, so a four-seam velocity and a curveball
velocity are never compared with each other. Over a window of pitches the components are shrunk toward 0
(few pitches = little evidence), averaged, and scaled so 50 means "his normal".

This is a description of how consistent he is with himself, not a measure of his mental state, and
step 2 of the plan tests whether it predicts anything. Baselines come from build_feel_baselines.py
(regular-season pitches before the held-out period), so the games shown here were never in the baseline.
"""
import json
import math
import os

import numpy as np
import pandas as pd

from build_paths import flight_columns

ART = os.environ.get("ARTIFACT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts"))

WINDOW = 15               # pitches in the "recent" score
PRIOR_PITCHES = 10        # weight of "normal" (0) against the evidence, in pitches
MIN_BASELINE_PITCHES = 50  # pitches of a type a pitcher needs before we judge him against himself
SCALE = 15.0              # points of score per 1.0 combined z
Z_CLIP = 4.0              # one wild reading (a tracking glitch) cannot dominate
EXPECTED_ABS_Z = math.sqrt(2 / math.pi)   # average |z| of a normal pitch, so "typical shape/release" scores 0
ABS_Z_SD = math.sqrt(1 - 2 / math.pi)      # spread of |z|, used to put shape/release on the same footing as velo/spin
COMPONENTS = ("velo", "spin", "shape", "release")
WEIGHTS = {c: 1.0 for c in COMPONENTS}    # equal for now; step 2 checks which components earn weight
MEASURES = {"velo": "release_speed", "spin": "release_spin_rate", "pfx_x": "pfx_x", "pfx_z": "pfx_z",
            "rel_x": "x0", "rel_z": "z0"}
MIN_SD = {"velo": 0.5, "spin": 50.0, "pfx_x": 0.03, "pfx_z": 0.03, "rel_x": 0.03, "rel_z": 0.03}


def load_baselines(path=None):
    path = path or os.path.join(ART, "feel_baselines.json")
    return json.load(open(path)) if os.path.exists(path) else {"pitchers": {}}


BASELINES = load_baselines()


def measures(df: pd.DataFrame) -> pd.DataFrame:
    """The six measured numbers for every pitch (NaN where the data lacks them)."""
    out = pd.DataFrame(index=df.index)
    flight = None
    for key, col in MEASURES.items():
        if col in df.columns:
            out[key] = pd.to_numeric(df[col], errors="coerce")
        else:
            if flight is None:        # release position is backed out of the flight numbers
                try:
                    flight = flight_columns(df)
                except KeyError:
                    flight = pd.DataFrame(np.nan, index=df.index, columns=["x0", "z0"])
            out[key] = flight[col] if col in flight.columns else np.nan
    return out


def baselines_from_frame(df: pd.DataFrame, min_n: int = MIN_BASELINE_PITCHES) -> dict:
    """{"pitchers": {pitcher_id: {pitch_type: {"n": count, measure: [mean, sd], ...}}}}"""
    work = pd.concat([df[["pitcher", "pitch_type"]], measures(df)], axis=1)
    out = {}
    for (pid, pt), g in work.groupby(["pitcher", "pitch_type"]):
        if len(g) < min_n:
            continue
        entry = {"n": int(len(g))}
        for key in MEASURES:
            v = g[key].dropna()
            if len(v) >= min_n:
                entry[key] = [round(float(v.mean()), 4), round(float(v.std(ddof=1)), 4)]
        if len(entry) > 1:
            out.setdefault(str(int(pid)), {})[str(pt)] = entry
    return {"pitchers": out}


def _z(value, stats, key):
    if stats is None or value is None or pd.isna(value):
        return None
    mean, sd = stats
    return float(np.clip((value - mean) / max(sd, MIN_SD[key]), -Z_CLIP, Z_CLIP))


def _deviation(zs):
    """How much closer to his normal than a typical pitch (positive) or farther (negative), in the same
    units as a z-score (a typical pitch has mean 0 and spread 1); None if a z is missing."""
    if any(z is None for z in zs):
        return None
    k = len(zs)
    dev = (EXPECTED_ABS_Z - sum(abs(z) for z in zs) / k) * math.sqrt(k) / ABS_Z_SD
    return float(np.clip(dev, -Z_CLIP, Z_CLIP))


def pitch_components(m: dict, base) -> dict:
    """One pitch's four components against its baseline entry (None where they cannot be judged)."""
    get = lambda k: _z(m.get(k), (base or {}).get(k), k)
    return {"velo": get("velo"), "spin": get("spin"),
            "shape": _deviation([get("pfx_x"), get("pfx_z")]),
            "release": _deviation([get("rel_x"), get("rel_z")])}


def aggregate(comps_list) -> dict:
    """Shrunk average of each component over a list of per-pitch components (None where never observed)."""
    out = {}
    for c in COMPONENTS:
        vals = [p[c] for p in comps_list if p[c] is not None]
        out[c] = sum(vals) / (len(vals) + PRIOR_PITCHES) if vals else None
    return out


def score(shrunk: dict):
    """0-100 with 50 = his normal, from whichever components have been observed; None if none have.
    Components are combined like independent z-scores (sum / sqrt of the weights' squares), so several
    components pointing the same way count for more than one alone."""
    have = {c: v for c, v in shrunk.items() if v is not None}
    if not have:
        return None
    z = sum(WEIGHTS[c] * v for c, v in have.items()) / math.sqrt(sum(WEIGHTS[c] ** 2 for c in have))
    return round(float(np.clip(50 + SCALE * z, 0, 100)), 1)


def series_for_pitcher(df: pd.DataFrame, baselines: dict, window: int = WINDOW) -> list:
    """Pitch-by-pitch feel for one pitcher's pitches in one game (df in pitch order; df.index is carried through)."""
    m = measures(df)
    seen, out = [], []
    for i, (idx, row) in enumerate(df.iterrows()):
        base = baselines.get("pitchers", {}).get(str(int(row["pitcher"])), {}).get(str(row["pitch_type"]))
        comps = pitch_components(m.loc[idx].to_dict(), base)
        seen.append(comps)
        recent = aggregate(seen[-window:])
        out.append({"index": int(idx), "n": i + 1, "pitch_type": row["pitch_type"],
                    "inning": int(row["inning"]) if "inning" in df.columns and pd.notna(row.get("inning")) else None,
                    "score": score(recent), "game_score": score(aggregate(seen)),
                    "recent": {c: None if v is None else round(v, 3) for c, v in recent.items()}})
    return out


def series_for_game(df: pd.DataFrame, baselines: dict, window: int = WINDOW) -> dict:
    """Every pitcher in a game (df = the game's pitches in order, with a 0..n-1 index)."""
    pitchers = []
    for pid, g in df.groupby("pitcher", sort=False):
        pitchers.append({"pitcher_id": int(pid), "name": str(g["player_name"].iloc[0]) if "player_name" in g else str(pid),
                         "points": series_for_pitcher(g, baselines, window)})
    return {"has_baselines": bool(baselines.get("pitchers")), "window": window, "pitchers": pitchers}

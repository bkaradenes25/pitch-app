"""
build_feel_baselines.py -- each pitcher's normal velocity, spin, movement and release point, per pitch type.

    python build_feel_baselines.py       # needs data/ (get_data.py --refresh for the flight columns) and artifacts/

Writes artifacts/feel_baselines.json for feel.py. Uses regular-season pitches dated BEFORE the held-out
period only (the date in artifacts/metrics.json), so the games the Replay tab shows were never part of
a pitcher's baseline.
"""
import json
import os

import pandas as pd

import feel
import replay


def main():
    import train
    df = train.load_pitches()
    df = df[df["game_type"] == "R"].copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    start = replay._test_start()
    if start is not None:
        df = df[df["game_date"] < start]
    out = feel.baselines_from_frame(df)
    os.makedirs(feel.ART, exist_ok=True)
    path = os.path.join(feel.ART, "feel_baselines.json")
    json.dump(out, open(path, "w"), separators=(",", ":"))
    n = sum(len(v) for v in out["pitchers"].values())
    print(f"Saved baselines for {len(out['pitchers']):,} pitchers, {n:,} pitch types "
          f"(pitches before {start.date() if start is not None else 'the end of the data'}) -> {path}")


if __name__ == "__main__":
    main()

import numpy as np
import pandas as pd
import pytest

import build_paths as bp
import trajectory as T


def pitches(pid, pt, n, seed=0, **over):
    """Synthetic Statcast rows: random flights, with plate_x / plate_z computed by flying each one forward."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        p = dict(x0=rng.normal(-1.8, .1), y0=50.0, z0=rng.normal(5.9, .1), vx0=rng.normal(5, .5), vy0=rng.normal(-135, 2),
                 vz0=rng.normal(-4, .5), ax=rng.normal(-8, .5), ay=rng.normal(25, .5), az=rng.normal(-15, .5))
        p.update(over)
        t = T.time_to_y(p["y0"], p["vy0"], p["ay"])
        x, _, z = T.position_at(p, t)
        rows.append({"pitcher": pid, "pitch_type": pt, "plate_x": x, "plate_z": z, "true": p,
                     **{k: p[k] for k in ("vx0", "vy0", "vz0", "ax", "ay", "az")}})
    return pd.DataFrame(rows)


def test_vectorised_flight_numbers_match_the_row_by_row_version():
    df = pitches(1, "FF", 25)
    got = bp.flight_columns(df)
    for i, row in df.iterrows():
        want = T.from_statcast(row)
        for k in T.KEYS:
            assert got.loc[i, k] == pytest.approx(want[k], abs=1e-3)       # from_statcast rounds to 4 dp


def test_averaged_path_recovers_the_pitchers_typical_flight():
    df = pd.concat([pitches(1, "FF", 60, seed=1), pitches(1, "SL", 40, seed=2, az=-28.0, vy0=-125.0)], ignore_index=True)
    out = bp.paths_from_frame(df)["pitchers"]["1"]
    assert out["FF"]["n"] == 60 and out["SL"]["n"] == 40
    assert out["FF"]["traj"]["z0"] == pytest.approx(5.9, abs=0.1)
    assert out["FF"]["traj"]["az"] == pytest.approx(-15, abs=0.3)
    assert out["SL"]["traj"]["az"] == pytest.approx(-28, abs=0.01)
    assert set(out["FF"]["traj"]) == set(T.KEYS)


def test_rare_pitch_types_and_unusable_rows_are_left_out():
    bad = pitches(1, "FF", 5)
    bad.loc[:, "vx0"] = np.nan                                              # no tracking numbers
    df = pd.concat([pitches(1, "FF", 40), pitches(1, "KN", 10, seed=3), bad, pitches(2, "CU", 29, seed=4)], ignore_index=True)
    out = bp.paths_from_frame(df)["pitchers"]
    assert list(out) == ["1"] and list(out["1"]) == ["FF"] and out["1"]["FF"]["n"] == 40
    assert bp.paths_from_frame(df, min_n=5)["pitchers"]["1"]["KN"]["n"] == 10


def test_a_ball_that_never_reaches_the_plate_is_dropped():
    df = pitches(1, "FF", 40)
    df.loc[df.index[:6], "vy0"] = 0.0
    df.loc[df.index[:6], "ay"] = 0.0
    assert bp.paths_from_frame(df)["pitchers"]["1"]["FF"]["n"] == 34


def test_missing_columns_point_to_the_refresh():
    with pytest.raises(SystemExit, match="get_data.py --refresh"):
        bp.paths_from_frame(pd.DataFrame({"pitcher": [1], "pitch_type": ["FF"], "plate_x": [0.0], "plate_z": [2.0]}))

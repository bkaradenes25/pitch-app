import numpy as np
import pandas as pd
import pytest

import takeaways as tk


def rec(top, top_runs, others):
    r = [{"pitch_type": top, "exp_runs": top_runs}] + [{"pitch_type": p, "exp_runs": v} for p, v in others.items()]
    return {"recommendations": r}


def make_rows(n, pitch="FF"):
    return [{"game_pk": i % 20, "balls": 0, "strikes": 2, "stand": "L", "p_throws": "R", "pitch_type": pitch}
            for i in range(n)]


def test_collect_values_thrown_pitch_and_top_pick_and_counts_skips():
    rows = make_rows(3) + [{**make_rows(1)[0], "pitch_type": "KN"}]        # a knuckleball he does not have
    score = lambda row: rec("SL", 0.03, {"FF": 0.01, "CH": 0.0})
    df = tk.collect(rows, score)
    assert len(df) == 3 and df.attrs["skipped"] == 1
    assert (df["top_pitch"] == "SL").all() and (df["actual_runs"] == 0.01).all() and (df["top_runs"] == 0.03).all()


def test_gap_is_model_share_minus_usage_in_points():
    rows = make_rows(400)                                   # pitchers throw only fastballs ...
    df = tk.collect(rows, lambda r: rec("SL", 0.04, {"FF": 0.0}))   # ... the model wants a slider every time
    (c,) = tk.by_count(df, min_cell=100, n_boot=50)
    assert c["count"] == "0-2" and c["n"] == 400
    assert c["usage"]["fastballs"] == 1.0 and c["model"]["breaking_balls"] == 1.0
    assert c["gap_pp"]["breaking_balls"] == 100.0 and c["gap_pp"]["fastballs"] == -100.0
    assert c["agree"] == 0.0
    # 0.04 - 0.0 = 4 runs per 100 pitches, and the interval is positive and contains it
    lp = c["left_per100"]
    assert lp["mean"] == pytest.approx(4.0) and lp["lo"] - 1e-9 <= lp["mean"] <= lp["hi"] + 1e-9


def test_no_gap_when_pitchers_already_throw_the_models_pick():
    df = tk.collect(make_rows(300), lambda r: rec("FF", 0.02, {"SL": 0.0}))
    (c,) = tk.by_count(df, min_cell=100, n_boot=50)
    assert c["agree"] == 1.0 and all(v == 0 for v in c["gap_pp"].values())
    assert c["left_per100"]["mean"] == pytest.approx(0.0)


def test_small_counts_are_left_out_and_matchups_pooled():
    df = tk.collect(make_rows(60), lambda r: rec("SL", 0.04, {"FF": 0.0}))
    assert tk.by_count(df, min_cell=100) == [] and tk.by_matchup(df, min_cell=100) == []
    (m,) = tk.by_matchup(tk.collect(make_rows(200), lambda r: rec("SL", 0.04, {"FF": 0.0})), min_cell=100)
    assert m["matchup"] == "LHB vs RHP" and m["n"] == 200


def test_headlines_name_the_biggest_gap_first_and_skip_small_ones():
    rows = [{"count": "0-2", "gap_pp": {"fastballs": -8.0, "breaking_balls": 9.0, "offspeed": 0.0},
             "usage": {"fastballs": 0.6, "breaking_balls": 0.3, "offspeed": 0.1},
             "model": {"fastballs": 0.51, "breaking_balls": 0.39, "offspeed": 0.1}},
            {"count": "3-0", "gap_pp": {"fastballs": 1.0, "breaking_balls": -1.0, "offspeed": 0.0},
             "usage": {"fastballs": 0.9, "breaking_balls": 0.05, "offspeed": 0.05},
             "model": {"fastballs": 0.91, "breaking_balls": 0.04, "offspeed": 0.05}}]
    lines = tk.headlines(rows, top=5, min_gap_pp=3.0)
    assert len(lines) == 2 and all("0-2" in l for l in lines)           # the 1-point gaps in 3-0 are not worth a line
    assert "breaking ball" in lines[0] and "more" in lines[0]


def test_end_to_end_on_the_fixture_model(modules_rv):
    """The real recommender path: collect() on the synthetic run-value model returns usable numbers."""
    rp = modules_rv.replay
    base = {"pitcher": 1, "batter": 7, "pitch_type": "FF", "success": 1, "at_bat_number": 1, "pitch_number": 1,
            "game_date": "2025-09-01", "player_name": "Pitcher, Test", "stand": "L", "p_throws": "R",
            "on_base": 1, "balls": 1, "strikes": 2, "outs_when_up": 1, "inning": 4}
    rows = [{**base, "game_pk": i % 5, "pitch_type": ["FF", "SL", "CH"][i % 3]} for i in range(60)]
    df = tk.collect(rows, lambda r: rp.score_row(r, detail=False, rank_by="rv")[0])
    assert len(df) == 60 and (df["top_runs"] >= df["actual_runs"] - 1e-9).all()

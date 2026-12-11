import numpy as np
import pandas as pd
import pytest

import feel
import trajectory as T


def frame(pid, pt, n, seed=0, velo=(94.0, 1.0), spin=(2300, 80), pfx=(-0.6, 1.2, 0.1), rel=(-1.8, 5.9, 0.1), inning=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "pitcher": pid, "pitch_type": pt, "player_name": "Arm, Test", "inning": inning,
        "release_speed": rng.normal(*velo, n), "release_spin_rate": rng.normal(*spin, n),
        "pfx_x": rng.normal(pfx[0], pfx[2], n), "pfx_z": rng.normal(pfx[1], pfx[2], n),
        "x0": rng.normal(rel[0], rel[2], n), "z0": rng.normal(rel[1], rel[2], n)})


@pytest.fixture(scope="module")
def base():
    history = pd.concat([frame(1, "FF", 400, seed=1), frame(1, "SL", 200, seed=2, velo=(86, 1.2)),
                         frame(1, "CU", 20, seed=3)], ignore_index=True)       # 20 curveballs: too few
    return feel.baselines_from_frame(history)


def test_baselines_hold_each_pitch_types_mean_and_spread(base):
    ff = base["pitchers"]["1"]["FF"]
    assert ff["n"] == 400
    assert ff["velo"][0] == pytest.approx(94.0, abs=0.2) and ff["velo"][1] == pytest.approx(1.0, abs=0.1)
    assert base["pitchers"]["1"]["SL"]["velo"][0] == pytest.approx(86, abs=0.3)
    assert "CU" not in base["pitchers"]["1"]


def test_a_measure_the_data_lacks_is_left_out_of_the_baseline():
    df = frame(1, "FF", 80).drop(columns=["release_spin_rate"])
    assert "spin" not in feel.baselines_from_frame(df)["pitchers"]["1"]["FF"]


def test_release_position_is_backed_out_of_the_flight_when_there_is_no_x0_column():
    p = dict(x0=-1.7, y0=50.0, z0=5.8, vx0=4.0, vy0=-135.0, vz0=-4.0, ax=-10.0, ay=27.0, az=-17.0)
    t = T.time_to_y(p["y0"], p["vy0"], p["ay"])
    x, _, z = T.position_at(p, t)
    df = pd.DataFrame([{"plate_x": x, "plate_z": z, **{k: p[k] for k in ("vx0", "vy0", "vz0", "ax", "ay", "az")}}])
    m = feel.measures(df)
    assert m.loc[0, "rel_x"] == pytest.approx(-1.7, abs=1e-3) and m.loc[0, "rel_z"] == pytest.approx(5.8, abs=1e-3)
    assert m.loc[0, "velo"] != m.loc[0, "velo"]            # no release_speed column: NaN, not a crash


def test_components_are_zero_at_his_normal_and_signed(base):
    b = base["pitchers"]["1"]["FF"]
    mean = {k: v[0] for k, v in b.items() if k != "n"}
    at = feel.pitch_components(mean, b)
    assert at["velo"] == 0 and at["spin"] == 0
    up = feel.pitch_components({**mean, "velo": mean["velo"] + 2 * b["velo"][1]}, b)
    assert up["velo"] == pytest.approx(2.0)
    assert feel.pitch_components({**mean, "velo": mean["velo"] - 3 * b["velo"][1]}, b)["velo"] == pytest.approx(-3.0)


def test_wild_readings_are_clipped_and_missing_ones_are_skipped(base):
    b = base["pitchers"]["1"]["FF"]
    assert feel.pitch_components({"velo": 200.0}, b)["velo"] == feel.Z_CLIP
    c = feel.pitch_components({"velo": float("nan"), "spin": None}, b)
    assert c == {"velo": None, "spin": None, "shape": None, "release": None}
    assert feel.pitch_components({"velo": 94.0}, None) == {"velo": None, "spin": None, "shape": None, "release": None}


def test_shape_and_release_average_zero_for_ordinary_pitches_and_go_negative_when_scattered(base):
    g = frame(1, "FF", 20000, seed=9)
    b = feel.baselines_from_frame(g)["pitchers"]["1"]["FF"]      # a precise baseline, so only the maths is under test
    m = feel.measures(g)
    comps = [feel.pitch_components(r, b) for r in m.head(5000).to_dict("records")]
    assert np.mean([c["shape"] for c in comps]) == pytest.approx(0, abs=0.05)
    assert np.mean([c["release"] for c in comps]) == pytest.approx(0, abs=0.05)
    off = {k: v[0] for k, v in b.items() if k != "n"}
    off.update(rel_x=b["rel_x"][0] + 1.2 * b["rel_x"][1], rel_z=b["rel_z"][0] - 1.2 * b["rel_z"][1])
    expected = (feel.EXPECTED_ABS_Z - 1.2) * np.sqrt(2) / feel.ABS_Z_SD
    assert feel.pitch_components(off, b)["release"] == pytest.approx(expected)
    off.update(rel_x=b["rel_x"][0] + 9 * b["rel_x"][1], rel_z=b["rel_z"][0] - 9 * b["rel_z"][1])
    assert feel.pitch_components(off, b)["release"] == -feel.Z_CLIP                      # clipped, not unbounded
    assert np.std([c["release"] for c in comps]) == pytest.approx(1.0, abs=0.1)         # unit spread, like velo and spin


def test_score_is_50_at_normal_and_moves_with_the_evidence():
    assert feel.score({"velo": 0.0, "spin": 0.0, "shape": 0.0, "release": 0.0}) == 50
    assert feel.score({"velo": None, "spin": None, "shape": None, "release": None}) is None
    assert feel.score({"velo": 1.0, "spin": None, "shape": None, "release": None}) == 65
    assert feel.score({"velo": 1.0, "spin": 1.0, "shape": None, "release": None}) == pytest.approx(50 + 15 * 2 / 2 ** 0.5, abs=0.1)
    assert feel.score({"velo": 1.0, "spin": -1.0, "shape": None, "release": None}) == 50          # they cancel
    assert feel.score({"velo": 100.0, "spin": 0, "shape": 0, "release": 0}) == 100        # clamped
    assert feel.score({"velo": -100.0, "spin": 0, "shape": 0, "release": 0}) == 0


def test_few_pitches_barely_move_the_score_and_many_pitches_move_it_fully():
    one = [{"velo": 3.0, "spin": None, "shape": None, "release": None}]
    many = one * 100
    assert feel.aggregate(one)["velo"] == pytest.approx(3.0 / 11)
    assert feel.aggregate(many)["velo"] == pytest.approx(3.0 * 100 / 110)
    assert feel.score(feel.aggregate(one)) < feel.score(feel.aggregate(many))


def test_a_pitcher_throwing_like_himself_scores_about_50(base):
    game = frame(1, "FF", 60, seed=21)
    pts = feel.series_for_pitcher(game, base)
    assert len(pts) == 60 and pts[-1]["n"] == 60
    assert abs(pts[-1]["score"] - 50) < 4 and abs(pts[-1]["game_score"] - 50) < 4


def test_losing_velocity_and_release_lowers_the_score_and_tracks_the_decline(base):
    steady = frame(1, "FF", 30, seed=31, inning=1)
    tired = frame(1, "FF", 30, seed=32, velo=(92.0, 1.0), rel=(-1.8, 5.9, 0.4), inning=6)
    pts = feel.series_for_pitcher(pd.concat([steady, tired], ignore_index=True), base)
    assert pts[29]["score"] > 45 and pts[-1]["score"] < 35
    assert pts[-1]["recent"]["velo"] < -1 and pts[-1]["recent"]["release"] < 0
    assert pts[-1]["game_score"] > pts[-1]["score"]        # the whole game hides a late slump better than the last 15 pitches
    assert (pts[0]["inning"], pts[-1]["inning"]) == (1, 6)


def test_a_hotter_than_usual_arm_scores_above_50(base):
    pts = feel.series_for_pitcher(frame(1, "FF", 40, seed=41, velo=(95.5, 1.0)), base)
    assert pts[-1]["score"] > 58


def test_window_limits_how_far_back_the_recent_score_looks(base):
    bad = frame(1, "FF", 20, seed=51, velo=(90.0, 1.0))
    good = frame(1, "FF", 15, seed=52)
    pts = feel.series_for_pitcher(pd.concat([bad, good], ignore_index=True), base, window=15)
    assert pts[-1]["score"] > 45                            # only the last 15 (all normal) count
    assert feel.series_for_pitcher(pd.concat([bad, good], ignore_index=True), base, window=35)[-1]["score"] < pts[-1]["score"]


def test_pitches_we_cannot_judge_give_no_score_instead_of_a_wrong_one(base):
    assert all(p["score"] is None for p in feel.series_for_pitcher(frame(1, "CU", 10), base))      # type below the minimum
    assert all(p["score"] is None for p in feel.series_for_pitcher(frame(99, "FF", 10), base))     # pitcher with no baseline
    mixed = pd.concat([frame(99, "FF", 5), frame(1, "FF", 5, seed=2)], ignore_index=True)
    mixed["pitcher"] = 1
    mixed.loc[:4, "pitch_type"] = "CU"
    pts = feel.series_for_pitcher(mixed, base)
    assert pts[4]["score"] is None and pts[9]["score"] is not None


def test_game_series_separates_pitchers_and_keeps_the_row_index():
    hist = pd.concat([frame(1, "FF", 100, seed=1), frame(2, "FF", 100, seed=2, velo=(97, 1.0))], ignore_index=True)
    b = feel.baselines_from_frame(hist)
    game = pd.concat([frame(1, "FF", 6, seed=3), frame(2, "FF", 4, seed=4, velo=(97, 1.0))], ignore_index=True)
    out = feel.series_for_game(game, b)
    assert out["has_baselines"] and [p["pitcher_id"] for p in out["pitchers"]] == [1, 2]
    assert [pt["index"] for pt in out["pitchers"][1]["points"]] == [6, 7, 8, 9]      # positions in the game
    assert not feel.series_for_game(game, {"pitchers": {}})["has_baselines"]


def test_replay_feel_wraps_the_game_series(modules, monkeypatch):
    game = frame(1, "FF", 5, seed=3)
    monkeypatch.setattr(modules.replay, "game_pitches", lambda gk: game if gk == 7 else game.iloc[0:0])
    out = modules.replay.game_feel(7)
    assert len(out["pitchers"][0]["points"]) == 5
    with pytest.raises(IndexError):
        modules.replay.game_feel(8)

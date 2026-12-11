import numpy as np
import pandas as pd
import pytest

import run_value as rv


def pitches(rows):
    base = dict(description="ball", estimated_woba_using_speedangle=np.nan, delta_run_exp=0.0, balls=0, strikes=0, on_base=0)
    return pd.DataFrame([{**base, **r} for r in rows])


def test_every_description_lands_in_the_right_class():
    df = pitches([dict(description=d) for d in ["ball", "blocked_ball", "called_strike", "swinging_strike", "swinging_strike_blocked",
                                                "foul_tip", "foul", "foul_bunt", "hit_by_pitch", "pitchout", "intent_ball"]])
    assert list(rv.outcome_class(df)[:9]) == ["ball", "ball", "called_strike", "swinging_strike", "swinging_strike",
                                              "swinging_strike", "foul", "foul", "hbp"]
    assert rv.outcome_class(df)[9:].isna().all()                      # pitchouts and intentional balls are not modelled


def test_balls_in_play_are_split_by_contact_quality_and_unlabeled_ones_are_left_out():
    df = pitches([dict(description="hit_into_play", estimated_woba_using_speedangle=x) for x in (0.05, 0.2, 0.21, 0.5, 0.51, 1.8)]
                 + [dict(description="hit_into_play")])
    assert rv.outcome_class(df).iloc[:6].tolist() == ["bip_weak", "bip_weak", "bip_medium", "bip_medium", "bip_hard", "bip_hard"]
    assert pd.isna(rv.outcome_class(df).iloc[6])


def test_the_sign_of_delta_run_exp_is_detected_from_the_data():
    batter_side = pitches([dict(description="called_strike", delta_run_exp=-0.04), dict(description="ball", delta_run_exp=0.05)])
    pitcher_side = pitches([dict(description="called_strike", delta_run_exp=0.04), dict(description="ball", delta_run_exp=-0.05)])
    assert rv.rv_sign(batter_side) == -1 and rv.rv_sign(pitcher_side) == 1
    with pytest.raises(ValueError):
        rv.rv_sign(pitches([dict(description="foul")]))
    out, rep = rv.add_targets(batter_side)
    assert out["pitcher_rv"].tolist() == [0.04, -0.05] and rep["sign"] == -1                  # flipped to "runs saved"


def test_add_targets_drops_unmodelled_and_valueless_pitches_and_reports_them():
    df = pitches([dict(description="called_strike", delta_run_exp=-0.04), dict(description="ball", delta_run_exp=0.05),
                  dict(description="pitchout", delta_run_exp=0.01), dict(description="ball", delta_run_exp=np.nan)])
    out, rep = rv.add_targets(df)
    assert len(out) == 2 and rep["rows_in"] == 4 and rep["rows_kept"] == 2 and rep["rows_without_run_value"] == 1
    assert rep["unmodelled_descriptions"] == {"pitchout": 1}
    assert set(out["outcome"]) == {"called_strike", "ball"} and out["y"].tolist() == [1, 0]
    assert sum(rep["class_share"].values()) == pytest.approx(1.0)
    with pytest.raises(SystemExit, match="--refresh"):
        rv.add_targets(df.drop(columns="delta_run_exp"))


def frame(n_per=300):
    rng = np.random.default_rng(0)
    rows = []
    for cls, mean in (("ball", -0.05), ("called_strike", 0.06), ("bip_hard", -0.2)):
        for b in range(4):
            for s in range(3):
                for o in (0, 1):
                    k = n_per if (b, s, o) != (3, 2, 1) else 5                    # one cell with very little data
                    rows += [dict(y=rv.CLASS_INDEX[cls], balls=b, strikes=s, on_base=o,
                                  pitcher_rv=mean + 0.01 * b - 0.01 * s + rng.normal(0, 0.02)) for _ in range(k)]
    return pd.DataFrame(rows)


def test_table_averages_each_cell_and_pulls_sparse_cells_toward_the_broader_average():
    df = frame()
    t = rv.build_rv_table(df)
    assert t.shape == (len(rv.CLASSES), 4, 3, 2)
    assert t[rv.CLASS_INDEX["ball"], 1, 1, 0] == pytest.approx(-0.05 + 0.01 - 0.01, abs=0.01)
    assert t[rv.CLASS_INDEX["called_strike"], 0, 0, 0] == pytest.approx(0.06, abs=0.01)
    sparse = t[rv.CLASS_INDEX["ball"], 3, 2, 1]                    # only 5 pitches: close to the count average, not its own 5
    count_level = df[(df["y"] == 0) & (df["balls"] == 3) & (df["strikes"] == 2)]["pitcher_rv"].mean()
    assert abs(sparse - count_level) < 0.01
    assert (t[rv.CLASS_INDEX["hbp"]] == 0).all()                  # a class that never occurred is neutral, not NaN


def test_lookup_and_expected_rv_are_a_probability_weighted_sum():
    table = np.zeros((len(rv.CLASSES), 4, 3, 2))
    table[rv.CLASS_INDEX["ball"]] = -0.1
    table[rv.CLASS_INDEX["called_strike"]] = 0.1
    table[rv.CLASS_INDEX["called_strike"], 0, 2, 0] = 0.5          # a strike three is worth more
    rows = pd.DataFrame({"balls": [1, 0], "strikes": [1, 2], "on_base": [0, 0]})
    values = rv.lookup(table, rows)
    assert values.shape == (2, len(rv.CLASSES))
    proba = np.zeros((2, len(rv.CLASSES)))
    proba[:, rv.CLASS_INDEX["ball"]] = 0.5
    proba[:, rv.CLASS_INDEX["called_strike"]] = 0.5
    assert rv.expected_rv(proba, values) == pytest.approx([0.0, 0.2])


def test_metrics_calibration_and_baseline():
    rng = np.random.default_rng(1)
    pred = rng.normal(0, 0.05, 5000)
    actual = pred + rng.normal(0, 0.2, 5000)
    m = rv.rv_metrics(actual, pred)
    assert m["slope"] == pytest.approx(1.0, abs=0.2) and m["corr"] > 0.1
    over = rv.rv_metrics(actual, 3 * pred)
    assert over["slope"] == pytest.approx(1 / 3, abs=0.1)         # overconfident predictions show a slope below 1
    cal = rv.calibration_table(actual, pred)
    assert len(cal) == 10 and cal["n"].sum() == 5000 and np.corrcoef(cal["pred"], cal["actual"])[0, 1] > 0.95 and cal["actual"].iloc[-1] > cal["actual"].iloc[0]
    train_df = pd.DataFrame({"balls": [0, 0, 1], "strikes": [0, 0, 0], "on_base": [0, 0, 0], "pitcher_rv": [0.1, 0.3, -0.2]})
    test_df = pd.DataFrame({"balls": [0, 2], "strikes": [0, 0], "on_base": [0, 0]})
    assert list(rv.baseline_by_state(train_df, test_df)) == pytest.approx([0.2, 0.2 / 3])      # unseen state -> overall mean


def test_classes_missing_from_training_are_skipped_and_restored_as_zero_probability():
    present = [0, 1, 5, 7]
    assert list(rv.compact_labels([7, 0, 5, 1], present)) == [3, 0, 2, 1]
    proba = np.array([[0.1, 0.2, 0.3, 0.4]])
    full = rv.expand_proba(proba, present)
    assert full.shape == (1, len(rv.CLASSES)) and full.sum() == pytest.approx(1.0)
    assert list(full[0]) == [0.1, 0.2, 0, 0, 0, 0.3, 0, 0.4]


@pytest.mark.parametrize("dtype", ["float64", "Float64", "object"])
def test_expected_woba_stored_as_a_nullable_or_object_column_still_classifies(dtype):
    df = pitches([dict(description="hit_into_play", estimated_woba_using_speedangle=x) for x in (0.1, 0.4, 0.9, np.nan)])
    df["estimated_woba_using_speedangle"] = df["estimated_woba_using_speedangle"].astype(dtype)
    out = rv.outcome_class(df)
    assert out.iloc[:3].tolist() == ["bip_weak", "bip_medium", "bip_hard"] and pd.isna(out.iloc[3])

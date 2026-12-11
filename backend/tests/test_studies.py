"""The study scripts (benchmarks.py, cluster_study.py, stats_utils.py): the maths, on small synthetic data."""
import numpy as np
import pandas as pd
import pytest

import benchmarks as bm
import cluster_study as cs
import stats_utils as su


# ---- stats_utils ----
def test_row_logloss_is_the_usual_formula_and_survives_certainty():
    ll = su.row_logloss([1, 0], [0.8, 0.8])
    assert ll[0] == pytest.approx(-np.log(0.8)) and ll[1] == pytest.approx(-np.log(0.2))
    assert np.isfinite(su.row_logloss([1], [0.0])[0])


def test_paired_bootstrap_sees_a_real_difference_and_a_non_difference():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(200), 10)
    base = rng.uniform(0.3, 0.9, 2000)
    same = su.paired_bootstrap(base, base, groups)
    assert same == {"diff": 0.0, "lo": 0.0, "hi": 0.0}
    better = su.paired_bootstrap(base - 0.05, base, groups)
    assert better["diff"] == pytest.approx(-0.05) and better["hi"] < 0
    noise = su.paired_bootstrap(base + rng.normal(0, 0.05, 2000), base, groups)
    assert noise["lo"] < 0 < noise["hi"]


def test_paired_bootstrap_resamples_games_not_pitches():
    """Pitches in a game share a common shift, so the honest interval is wider than if every pitch were independent."""
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(100), 20)
    d = np.repeat(rng.normal(0, 0.05, 100), 20) + rng.normal(0, 0.01, 2000)
    by_game = su.paired_bootstrap(d, np.zeros(2000), groups)
    by_row = su.paired_bootstrap(d, np.zeros(2000), np.arange(2000))
    assert (by_game["hi"] - by_game["lo"]) > 2 * (by_row["hi"] - by_row["lo"])


# ---- benchmarks ----
def data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"balls": rng.integers(0, 4, n), "strikes": rng.integers(0, 3, n),
                      "signal": rng.normal(size=n), "noise": rng.normal(size=n)})
    p = 1 / (1 + np.exp(-(0.2 * (X["strikes"] - X["balls"]) + 1.5 * X["signal"])))
    y = pd.Series((rng.uniform(size=n) < p).astype(int))
    split = int(n * 0.7)
    return X, y, pd.Series(np.arange(n) < split), pd.Series(np.arange(n) >= split), pd.Series(np.arange(n) // 10)


def test_count_baseline_predicts_each_counts_rate_and_a_default_for_unseen_counts():
    X = pd.DataFrame({"balls": [0, 0, 1, 1], "strikes": [0, 0, 2, 2]})
    m = bm.CountBaseline().fit(X, np.array([1, 0, 1, 1]))
    p = m.predict_proba(pd.DataFrame({"balls": [0, 1, 3], "strikes": [0, 2, 0]}))[:, 1]
    assert list(p) == [0.5, 1.0, 0.75]


def test_models_are_ordered_by_how_much_they_can_learn_and_vs_reference_is_filled_in():
    X, y, tr, te, g = data()
    models = bm.make_models(include_xgb=False)
    assert set(models) == {"Count only (balls-strikes)", "Logistic regression", "Random forest",
                           "HistGradientBoosting (sklearn)"}
    res = bm.run(models, X, y, tr, te, g, reference="Logistic regression", n_boot=50)
    assert res["Count only (balls-strikes)"]["auc"] < 0.6 < res["Logistic regression"]["auc"]
    assert res["HistGradientBoosting (sklearn)"]["auc"] > 0.7
    d = res["Count only (balls-strikes)"]["vs_reference"]
    assert d["diff"] > 0 and d["lo"] > 0                       # clearly worse than the reference
    assert "vs_reference" not in res["Logistic regression"]


def test_the_table_lists_every_model_and_the_reference():
    res = {"A": {"auc": .6, "logloss": .65, "brier": .23, "seconds": 1, "vs_reference": {"diff": .01, "lo": .005, "hi": .015}},
           bm.REFERENCE: {"auc": .7, "logloss": .6, "brier": .2, "seconds": 2}}
    text = bm.format_table(res)
    assert "A" in text and "+0.0100 [+0.0050, +0.0150]" in text and "reference" in text


# ---- cluster_study ----
def blobs(k=3, per=200, seed=0, spread=0.4):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 6, size=(k, 4))
    return np.vstack([c + rng.normal(0, spread, size=(per, 4)) for c in centers])


def test_diagnostics_find_the_true_number_of_clusters():
    rows = {r["k"]: r for r in cs.diagnostics(blobs(), ks=range(2, 7), n_boot=6)}
    assert max(rows, key=lambda k: rows[k]["silhouette"]) == 3
    assert rows[3]["stability"] > 0.95
    assert rows[3]["stability"] > rows[6]["stability"]
    assert rows[3]["smallest_cluster_share"] == pytest.approx(1 / 3, abs=0.02)


def test_structureless_data_has_no_clear_k():
    rng = np.random.default_rng(3)
    rows = cs.diagnostics(rng.normal(size=(600, 4)), ks=[2, 5], n_boot=6)
    assert all(r["silhouette"] < 0.35 for r in rows)
    assert rows[1]["stability"] < 0.9


def test_profile_and_table():
    frame = pd.DataFrame({"a": [1.0, 3.0, 10.0, 12.0], "b": [0.0, 0.0, 1.0, 1.0]})
    p = cs.profile(frame, [0, 0, 1, 1])
    assert p.loc[0, "n"] == 2 and p.loc[0, "a"] == 2.0 and p.loc[1, "a"] == 11.0
    text = cs.format_diagnostics([{"k": 3, "silhouette": .5, "stability": .9, "stability_sd": .02, "smallest_cluster_share": .25}], "T")
    assert text.splitlines()[0] == "T" and "25.0%" in text

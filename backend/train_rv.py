"""
train_rv.py -- the run-value model: predict the outcome of a pitch, then roll up to expected runs saved.

    python train_rv.py        # needs data from `get_data.py --refresh` (delta_run_exp) and artifacts/metrics.json; ~10 minutes

Compares, on the same chronological split as train.py (the last 15% of the regular season is the test set):
  * ROLL-UP:     multiclass outcome model -> expected run value (the app's planned model)
  * DIRECT:      a regression fitted straight to the run value of each pitch
  * BASELINE:    average run value in each count and base state (no pitch information at all)
Reports RMSE, correlation and calibration of each, and whether the roll-up differs from the others beyond chance
(95% interval from resampling whole games). Cluster features are NOT used: the cluster study found they add nothing.
Saves rv_model.pkl, rv_table.json, x_columns_rv.json and rv_metrics.json in artifacts/. Does not touch the app's current model.
"""
import json

import joblib
import numpy as np
import pandas as pd

import run_value as rv
import train
from stats_utils import paired_bootstrap

RV_FEATURES = train.BASE_FEATURES + train.BATTER_FEATURES + train.QUALITY_FEATURES


def main():
    from xgboost import XGBClassifier, XGBRegressor
    df = train.prepare(train.load_pitches())
    df, report = rv.add_targets(df)
    print(f"{report['rows_kept']:,} of {report['rows_in']:,} pitches kept "
          f"({report['rows_without_run_value']:,} had no run value). delta_run_exp was "
          f"{'already from the pitcher side' if report['sign'] == 1 else 'from the batting side, so it is flipped'}.")
    print("Pitches not modelled (top descriptions):", report["unmodelled_descriptions"])
    print("Outcome shares:", report["class_share"])

    train_m, _, test_m, _, _ = train.chrono_split(df)
    df, _ = train.add_features(df, train_m)
    X = pd.get_dummies(df[RV_FEATURES], columns=[c for c in RV_FEATURES if c in train.CATEGORICAL]).astype(float)
    params = json.load(open(f"{train.ART}/metrics.json"))["best_params"]
    tr, te = df[train_m], df[test_m]

    table = rv.build_rv_table(tr)
    present = sorted(int(c) for c in tr["y"].unique())        # a class missing from training (e.g. no hit-by-pitch) is skipped
    clf = XGBClassifier(**params, objective="multi:softprob", tree_method="hist", eval_metric="mlogloss",
                        random_state=42, n_jobs=-1).fit(X[train_m], rv.compact_labels(tr["y"], present))
    proba = rv.expand_proba(clf.predict_proba(X[test_m]), present)
    roll = rv.expected_rv(proba, rv.lookup(table, te))

    reg = XGBRegressor(**params, tree_method="hist", random_state=42, n_jobs=-1).fit(X[train_m], tr["pitcher_rv"])
    direct = reg.predict(X[test_m])
    base = rv.baseline_by_state(tr, te)

    actual = te["pitcher_rv"].to_numpy()
    groups = te["game_pk"].to_numpy()
    preds = {"Roll-up (outcome model)": roll, "Direct regression": direct, "Count + bases average": base}
    prior = tr["y"].value_counts(normalize=True).reindex(range(len(rv.CLASSES)), fill_value=1e-6).to_numpy()
    mlogloss = float(-np.mean(np.log(np.clip(proba[np.arange(len(te)), te["y"].to_numpy()], 1e-15, 1))))
    base_mlogloss = float(-np.mean(np.log(prior[te["y"].to_numpy()])))
    res = {name: rv.rv_metrics(actual, p) for name, p in preds.items()}
    sq = {name: (actual - p) ** 2 for name, p in preds.items()}
    for name in ("Direct regression", "Count + bases average"):
        res[name]["mse_vs_rollup"] = paired_bootstrap(sq[name], sq["Roll-up (outcome model)"], groups)
    out = {"report": report, "outcome_model": {"mlogloss": mlogloss, "mlogloss_class_prior": base_mlogloss},
           "run_value": res, "n_test": int(len(te)),
           "calibration_rollup": rv.calibration_table(actual, roll).round(4).reset_index().to_dict("records")}

    print(f"\nOutcome model: multiclass log loss {mlogloss:.4f} (class frequencies alone: {base_mlogloss:.4f})")
    print(f"\nRuns saved per pitch on {len(te):,} test pitches (positive = good for the pitcher; mean actual {actual.mean():+.4f}):")
    print(f"{'model':28s} {'RMSE':>8s} {'corr':>7s} {'slope':>7s}   squared error vs roll-up (95% CI; + = roll-up better)")
    for name, r in res.items():
        d = r.get("mse_vs_rollup")
        extra = f"{d['diff']:+.6f} [{d['lo']:+.6f}, {d['hi']:+.6f}]" if d else ("" if "Roll" not in name else "reference")
        print(f"{name:28s} {r['rmse']:8.4f} {r['corr']:7.3f} {r['slope']:7.2f}   {extra}")
    print("\nCalibration of the roll-up (equal-sized bins, lowest predicted value to highest):")
    print(rv.calibration_table(actual, roll).round(4).to_string())

    joblib.dump(clf, f"{train.ART}/rv_model.pkl")
    json.dump({"classes": rv.CLASSES, "bip_bins": rv.BIP_BINS, "sign": report["sign"], "prior_pitches": rv.PRIOR_PITCHES, "present_classes": present,
               "table": table.tolist(), "features": RV_FEATURES}, open(f"{train.ART}/rv_table.json", "w"))
    json.dump(list(X.columns), open(f"{train.ART}/x_columns_rv.json", "w"))
    json.dump(out, open(f"{train.ART}/rv_metrics.json", "w"), indent=2)
    print(f"\nSaved rv_model.pkl, rv_table.json, x_columns_rv.json, rv_metrics.json to {train.ART}/")


if __name__ == "__main__":
    main()

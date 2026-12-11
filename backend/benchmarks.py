"""
benchmarks.py -- is XGBoost actually a good fit here? Compare it with simpler and different models.

    python benchmarks.py        # a few minutes; saves artifacts/benchmarks.json

Every model sees the same features and the same chronological split as train.py (trained on the first 70% of
the regular season, scored on the last 15%). "vs XGBoost" is the difference in log loss with a 95% interval
from resampling whole games: negative means the model is better than XGBoost, and an interval that includes 0
means we cannot tell them apart.
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stats_utils import paired_bootstrap, row_logloss

REFERENCE = "XGBoost (the app's model)"


class CountBaseline:
    """The no-skill reference: success rate for each balls-strikes count, nothing else."""

    def fit(self, X, y):
        key = X["balls"].astype(int) * 10 + X["strikes"].astype(int)
        self.rate_ = pd.Series(np.asarray(y, dtype=float), index=key.to_numpy()).groupby(level=0).mean()
        self.default_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        key = X["balls"].astype(int) * 10 + X["strikes"].astype(int)
        p = key.map(self.rate_).fillna(self.default_).to_numpy(dtype=float)
        return np.column_stack([1 - p, p])


def make_models(xgb_params=None, seed=42, include_xgb=True):
    models = {
        "Count only (balls-strikes)": CountBaseline(),
        "Logistic regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                             LogisticRegression(max_iter=1000)),
        "Random forest": make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(
            n_estimators=200, min_samples_leaf=50, max_samples=0.3, n_jobs=-1, random_state=seed)),
        "HistGradientBoosting (sklearn)": HistGradientBoostingClassifier(max_iter=300, random_state=seed),
    }
    if include_xgb:
        from xgboost import XGBClassifier
        models[REFERENCE] = XGBClassifier(**(xgb_params or {}), tree_method="hist", eval_metric="logloss",
                                          random_state=seed, n_jobs=-1)
    return models


def run(models, X, y, train_m, test_m, groups, reference=REFERENCE, n_boot=500):
    """Fit each model on the training rows and score it on the test rows."""
    res, losses = {}, {}
    for name, model in models.items():
        t0 = time.time()
        model.fit(X[train_m], y[train_m])
        p = model.predict_proba(X[test_m])[:, 1]
        losses[name] = row_logloss(y[test_m], p)
        res[name] = {"auc": float(roc_auc_score(y[test_m], p)), "logloss": float(losses[name].mean()),
                     "brier": float(brier_score_loss(y[test_m], p)), "seconds": round(time.time() - t0, 1)}
        print(f"{name:34s} AUC {res[name]['auc']:.4f}  logloss {res[name]['logloss']:.4f}  "
              f"Brier {res[name]['brier']:.4f}  ({res[name]['seconds']}s)", flush=True)
    if reference in losses:
        g = np.asarray(groups)[np.asarray(test_m)]
        for name in models:
            if name != reference:
                res[name]["vs_reference"] = paired_bootstrap(losses[name], losses[reference], g, n_boot)
    return res


def format_table(res, reference=REFERENCE):
    lines = [f"{'model':34s} {'AUC':>7s} {'logloss':>8s} {'Brier':>7s}  vs {reference.split(' (')[0]} (logloss, 95% CI)"]
    for name, r in res.items():
        d = r.get("vs_reference")
        extra = f"{d['diff']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]" if d else ("reference" if name == reference else "")
        lines.append(f"{name:34s} {r['auc']:7.4f} {r['logloss']:8.4f} {r['brier']:7.4f}  {extra}")
    return "\n".join(lines)


def main():
    import train
    df = train.prepare(train.load_pitches())
    train_m, _, test_m, _, _ = train.chrono_split(df)
    df, _ = train.add_features(df, train_m)
    X = pd.get_dummies(df[train.FEATURES], columns=train.CATEGORICAL).astype(float)
    y = df["success"]
    params = json.load(open(f"{train.ART}/metrics.json"))["best_params"]
    res = run(make_models(params), X, y, train_m, test_m, df["game_pk"])
    print("\n" + format_table(res))
    json.dump(res, open(f"{train.ART}/benchmarks.json", "w"), indent=2)
    print(f"\nSaved {train.ART}/benchmarks.json")


if __name__ == "__main__":
    main()

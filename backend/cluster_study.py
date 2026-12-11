"""
cluster_study.py -- are 4 pitcher clusters and 5 hitter clusters justified?

    python cluster_study.py     # about 10-20 minutes (it retrains the model for each variant); saves artifacts/cluster_study.json

Two kinds of evidence:
  1. Do the clusters exist? For k = 2..10: silhouette (how well separated), and stability (refit on random
     80% samples of the players: do the same players end up together? adjusted Rand index, 1 = identical).
  2. Do they help the model? Retrain with each k, and with no cluster features at all, and compare test log
     loss with a 95% interval from resampling whole games (negative = better than the current setting).
Cluster profiles are printed too, so each cluster can be described in words.
"""
import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from stats_utils import paired_bootstrap, row_logloss


def diagnostics(X, ks=range(2, 11), n_boot=20, frac=0.8, seed=0, sil_sample=5000):
    """Separation and stability of k-means for each k on the rows of X."""
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)
    rows = []
    for k in ks:
        ref = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
        sizes = np.bincount(ref.labels_, minlength=k) / len(X)
        aris = []
        for _ in range(n_boot):
            idx = rng.choice(len(X), size=int(frac * len(X)), replace=False)
            sub = KMeans(n_clusters=k, random_state=int(rng.integers(1e6)), n_init=5).fit(X[idx])
            aris.append(adjusted_rand_score(ref.labels_, sub.predict(X)))
        rows.append({"k": int(k), "inertia": float(ref.inertia_),
                     "silhouette": float(silhouette_score(X, ref.labels_, sample_size=min(sil_sample, len(X)), random_state=0)),
                     "stability": float(np.mean(aris)), "stability_sd": float(np.std(aris)),
                     "smallest_cluster_share": float(sizes.min())})
    return rows


def profile(frame, labels):
    """Size and average of each column for every cluster, so a cluster can be described in words."""
    g = frame.assign(cluster=np.asarray(labels)).groupby("cluster")
    out = g.mean(numeric_only=True)
    out.insert(0, "n", g.size())
    return out


def format_diagnostics(rows, title):
    lines = [title, f"{'k':>3s} {'silhouette':>11s} {'stability (ARI)':>16s} {'smallest cluster':>17s}"]
    for r in rows:
        lines.append(f"{r['k']:3d} {r['silhouette']:11.3f} {r['stability']:9.3f} +/-{r['stability_sd']:.3f} {r['smallest_cluster_share']:16.1%}")
    return "\n".join(lines)


def fit_variant(df, train_m, test_m, cols, params, seed=42):
    """Test-set predictions of an XGBoost model trained on `cols`."""
    from xgboost import XGBClassifier
    import train
    cats = [c for c in cols if c in train.CATEGORICAL]
    X = pd.get_dummies(df[cols], columns=cats or None).astype(float)
    m = XGBClassifier(**params, tree_method="hist", eval_metric="logloss", random_state=seed, n_jobs=-1)
    m.fit(X[train_m], df["success"][train_m])
    return m.predict_proba(X[test_m])[:, 1]


def main():
    import train
    from sklearn.metrics import roc_auc_score
    df = train.prepare(train.load_pitches())
    train_m, _, test_m, _, _ = train.chrono_split(df)
    df, _ = train.add_features(df, train_m)
    train_df = df[train_m]
    params = json.load(open(f"{train.ART}/metrics.json"))["best_params"]
    out = {}

    # 1. do the clusters exist?
    mix = train.pitcher_mix(train_df)
    out["pitcher_diagnostics"] = diagnostics(mix.values)
    print(format_diagnostics(out["pitcher_diagnostics"], f"\nPITCHERS ({len(mix)} pitchers, clustered on pitch mix)"))
    prof, feats, Xh = train.hitter_matrix(train_df)
    out["hitter_diagnostics"] = diagnostics(StandardScaler().fit_transform(Xh))
    print(format_diagnostics(out["hitter_diagnostics"], f"\nHITTERS ({len(Xh)} hitters, clustered on {len(feats)} profile stats)"))
    _, pmap = train.cluster_pitchers(train_df)
    _, _, _, hmap = train.cluster_hitters(train_df)
    pp = profile(mix, [pmap[int(p)] for p in mix.index]).round(3)
    hp = profile(Xh, [hmap[int(b)] for b in Xh.index]).round(3)
    print(f"\nPitcher clusters at k={train.PITCHER_K} (average pitch mix):\n{pp}")
    print(f"\nHitter clusters at k={train.HITTER_K} (average profile):\n{hp}")
    out["pitcher_profile"], out["hitter_profile"] = pp.reset_index().to_dict("records"), hp.reset_index().to_dict("records")

    # 2. do they help the model?
    y = df["success"][test_m]
    groups = df["game_pk"][test_m].to_numpy()
    no_cluster = [f for f in train.FEATURES if f not in train.CLUSTER_FEATURES]
    variants = {"current": (train.PITCHER_K, train.HITTER_K, train.FEATURES), "no cluster features": (None, None, no_cluster)}
    for k in (2, 3, 6, 8):
        variants[f"pitcher k={k}"] = (k, train.HITTER_K, train.FEATURES)
        variants[f"hitter k={k}"] = (train.PITCHER_K, k, train.FEATURES)
    losses, results = {}, {}
    for name, (pk, hk, cols) in variants.items():
        d = df.copy()
        if pk is not None:
            d["cluster"] = d["pitcher"].map(train.cluster_pitchers(train_df, pk)[1]).fillna(-1)
            d["hitter_cluster"] = d["batter"].map(train.cluster_hitters(train_df, hk)[3]).fillna(-1)
        p = fit_variant(d, train_m, test_m, cols, params)
        losses[name] = row_logloss(y, p)
        results[name] = {"auc": float(roc_auc_score(y, p)), "logloss": float(losses[name].mean())}
        print(f"{name:22s} AUC {results[name]['auc']:.4f}  logloss {results[name]['logloss']:.4f}", flush=True)
    print(f"\n{'variant':22s} {'AUC':>7s} {'logloss':>8s}  vs current (logloss, 95% CI)")
    for name, r in results.items():
        if name != "current":
            r["vs_current"] = paired_bootstrap(losses[name], losses["current"], groups)
            d = r["vs_current"]
            print(f"{name:22s} {r['auc']:7.4f} {r['logloss']:8.4f}  {d['diff']:+.5f} [{d['lo']:+.5f}, {d['hi']:+.5f}]")
        else:
            print(f"{name:22s} {r['auc']:7.4f} {r['logloss']:8.4f}  reference")
    out["downstream"] = results
    json.dump(out, open(f"{train.ART}/cluster_study.json", "w"), indent=2)
    print(f"\nSaved {train.ART}/cluster_study.json")


if __name__ == "__main__":
    main()

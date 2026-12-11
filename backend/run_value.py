"""
run_value.py -- turning pitch outcomes into runs.

Plan: predict WHAT HAPPENS to a pitch (ball, called strike, swinging strike, foul, hit by pitch, or a ball in play of weak,
medium or hard contact), then roll those probabilities up to an expected run value (runs saved by the pitcher, positive
is good) using the average run value of each outcome in that situation (balls-strikes count and whether anyone is on
base), measured on the training period only.

Why outcomes first, then runs: the expected run value of a pitch is dominated by luck on any one pitch, so a model
fitted straight to it learns slowly, while the outcome probabilities are well-defined and explain WHY a pitch is
good (more swings and misses, fewer walks, weaker contact). train_rv.py compares the roll-up with a direct regression.
"""
import numpy as np
import pandas as pd

CLASSES = ["ball", "called_strike", "swinging_strike", "foul", "hbp", "bip_weak", "bip_medium", "bip_hard"]
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}
BIP_BINS = (0.200, 0.500)      # expected wOBA of a ball in play: weak <= 0.200 < medium <= 0.500 < hard
PRIOR_PITCHES = 100            # weight of the broader average when a (class, count, bases) cell has few pitches
DESC_CLASS = {
    "ball": "ball", "blocked_ball": "ball", "automatic_ball": "ball",
    "called_strike": "called_strike", "automatic_strike": "called_strike",
    "swinging_strike": "swinging_strike", "swinging_strike_blocked": "swinging_strike",
    "foul_tip": "swinging_strike", "missed_bunt": "swinging_strike",
    "foul": "foul", "foul_bunt": "foul", "hit_by_pitch": "hbp",
}
IN_PLAY = ["hit_into_play", "hit_into_play_no_out", "hit_into_play_score"]


def outcome_class(df: pd.DataFrame) -> pd.Series:
    """The outcome class of every pitch (NaN where the pitch is not modelled: pitchouts, intentional balls, unlabeled contact)."""
    cls = df["description"].map(DESC_CLASS).astype(object)
    bip = df["description"].isin(IN_PLAY)
    xw = pd.to_numeric(df["estimated_woba_using_speedangle"], errors="coerce").to_numpy(dtype=float)   # plain floats: newer
    # pandas can hand back nullable (Float64) columns, whose comparisons contain <NA> and break np.select
    contact = pd.Series(np.select([xw <= BIP_BINS[0], xw <= BIP_BINS[1]], ["bip_weak", "bip_medium"], "bip_hard"),
                        index=df.index, dtype=object).where(~np.isnan(xw))
    return cls.where(~bip, contact)


def rv_sign(df: pd.DataFrame) -> int:
    """+1 if delta_run_exp is already from the pitcher's side (a strike is positive), -1 if it is from the batting side.
    Checked from the data itself, so a flipped convention cannot silently flip every recommendation."""
    d = pd.to_numeric(df["delta_run_exp"], errors="coerce")
    strike = d[df["description"] == "called_strike"].mean()
    ball = d[df["description"] == "ball"].mean()
    if not np.isfinite(strike) or not np.isfinite(ball) or strike == ball:
        raise ValueError("Cannot tell which side delta_run_exp is measured from (no balls and called strikes with values)")
    return 1 if strike > ball else -1


def add_targets(df: pd.DataFrame):
    """Adds `outcome` (class name), `y` (class index) and `pitcher_rv` (runs saved by the pitcher). Returns (df, report)."""
    if "delta_run_exp" not in df.columns:
        raise SystemExit("The data has no delta_run_exp. Run: python get_data.py --refresh")
    df = df.copy()
    sign = rv_sign(df)
    df["outcome"] = outcome_class(df)
    df["pitcher_rv"] = sign * pd.to_numeric(df["delta_run_exp"], errors="coerce")
    unmapped = df.loc[df["outcome"].isna(), "description"].value_counts()
    no_rv = int(df["pitcher_rv"].isna().sum())
    keep = df["outcome"].notna() & df["pitcher_rv"].notna()
    report = {"sign": sign, "rows_in": int(len(df)), "rows_kept": int(keep.sum()), "rows_without_run_value": no_rv,
              "unmodelled_descriptions": {str(k): int(v) for k, v in unmapped.head(10).items()}}
    df = df[keep].copy()
    df["y"] = df["outcome"].map(CLASS_INDEX).astype(int)
    report["class_share"] = {c: round(float((df["outcome"] == c).mean()), 4) for c in CLASSES}
    return df.reset_index(drop=True), report


def build_rv_table(df: pd.DataFrame, prior: float = PRIOR_PITCHES) -> np.ndarray:
    """Average runs saved for each [outcome class, balls (0-3), strikes (0-2), on_base (0/1)], from `df` (training rows).
    Sparse cells are pulled toward the same class and count with any bases, which is pulled toward the class overall."""
    n_c = len(CLASSES)
    y, b, s, o = (df[c].to_numpy(dtype=int) for c in ("y", "balls", "strikes", "on_base"))
    rv = df["pitcher_rv"].to_numpy(dtype=float)
    tot = np.zeros((n_c, 4, 3, 2))
    cnt = np.zeros((n_c, 4, 3, 2))
    np.add.at(tot, (y, b, s, o), rv)
    np.add.at(cnt, (y, b, s, o), 1.0)
    class_mean = np.where(cnt.sum(axis=(1, 2, 3)) > 0, tot.sum(axis=(1, 2, 3)) / np.maximum(cnt.sum(axis=(1, 2, 3)), 1), 0.0)
    by_count_tot, by_count_cnt = tot.sum(axis=3), cnt.sum(axis=3)
    count_mean = (by_count_tot + prior * class_mean[:, None, None]) / (by_count_cnt + prior)
    return (tot + prior * count_mean[..., None]) / (cnt + prior)


def lookup(table: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    """(rows, classes) matrix of run values for each row's situation."""
    b, s, o = (df[c].to_numpy(dtype=int) for c in ("balls", "strikes", "on_base"))
    return table[:, b, s, o].T


def expected_rv(proba: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Expected runs saved: sum over outcomes of probability x run value."""
    return (np.asarray(proba) * np.asarray(values)).sum(axis=1)


def compact_labels(y, present):
    """Class indices renumbered 0..k-1 over the classes that occur in training (XGBoost needs consecutive labels)."""
    return pd.Series(np.asarray(y)).map({c: i for i, c in enumerate(present)}).to_numpy()


def expand_proba(proba, present, n_classes=len(CLASSES)):
    """Probabilities over the classes the model saw, spread back onto all classes (zero for any it never saw)."""
    out = np.zeros((len(proba), n_classes))
    out[:, list(present)] = proba
    return out


def baseline_by_state(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """The no-skill reference: average runs saved in each count and base state, fitted on training rows."""
    key = lambda d: d["balls"].astype(int) * 100 + d["strikes"].astype(int) * 10 + d["on_base"].astype(int)
    means = train_df.groupby(key(train_df))["pitcher_rv"].mean()
    return key(test_df).map(means).fillna(train_df["pitcher_rv"].mean()).to_numpy(dtype=float)


def rv_metrics(actual, pred) -> dict:
    """RMSE, correlation, and the calibration line actual = a + b * pred (b near 1 is well calibrated)."""
    a, p = np.asarray(actual, dtype=float), np.asarray(pred, dtype=float)
    slope, intercept = np.polyfit(p, a, 1) if np.ptp(p) > 0 else (float("nan"), float(a.mean()))
    return {"rmse": float(np.sqrt(np.mean((a - p) ** 2))),
            "corr": float(np.corrcoef(a, p)[0, 1]) if np.ptp(p) > 0 else float("nan"),
            "slope": float(slope), "intercept": float(intercept)}


def calibration_table(actual, pred, bins: int = 10) -> pd.DataFrame:
    """Average predicted and actual runs saved in equal-sized bins of the prediction (lowest to highest)."""
    d = pd.DataFrame({"pred": np.asarray(pred, dtype=float), "actual": np.asarray(actual, dtype=float)})
    d["bin"] = pd.qcut(d["pred"].rank(method="first"), bins, labels=False)
    out = d.groupby("bin").agg(pred=("pred", "mean"), actual=("actual", "mean"), n=("pred", "size"))
    return out

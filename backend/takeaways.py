"""
takeaways.py -- where does the run-value model disagree with what pitchers actually throw, count by count?

    python takeaways.py              # every 20th held-out pitch (a few minutes)
    python takeaways.py --every 5    # more pitches, tighter intervals, slower

For each sampled held-out pitch the recommender is asked, in that exact situation (count, bases, handedness, batter),
which of the pitcher's OWN pitches saves the most runs when thrown where he usually locates it, and how many runs
the pitch he really threw is worth. Because both sides use the same pitchers in the same situations, a difference in
pitch-type shares is not a difference in who was pitching.

Reported per count:
  * usage    : share of pitches thrown that were fastballs / breaking balls / offspeed
  * model    : share of situations where the model's top pick was each category
  * gap      : model - usage, in percentage points (+ = the model would use that category more)
  * left on the table: runs per 100 pitches between the model's top pick and the pitch thrown, with a 95% interval
                 from resampling whole games.

READ THIS BEFORE QUOTING IT. These are model estimates, not measured results, and three things push them up:
  1. Taking the maximum over several noisy estimates is biased upward (the model's top pick looks better than it is).
  2. Pitchers pick for reasons the model cannot see: sequencing, scouting reports, the catcher's call, the pitch they
     feel good about today, and the pitch they threw last time.
  3. Run values are measured on what happened, so luck is inside them.
So the right reading is "the model and pitchers disagree here, and the model thinks the gap is worth about this much",
not "teams lose this many runs". Saves artifacts/takeaways.json.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from shared import PITCH_CATS, pitch_category
from stats_utils import paired_bootstrap

ART = os.environ.get("ARTIFACT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts"))
MIN_CELL = 150          # fewest sampled situations a count needs before its numbers are shown
CATS = ["fastballs", "breaking_balls", "offspeed"]     # "other" is too rare to say anything about


def collect(rows, score):
    """rows: iterable of held-out pitch dicts. score(row) -> recommendation dict (as recommender.recommend returns
    with top_n=20, detail=False). Returns a DataFrame with one line per situation where both the model's top pick and
    the pitch actually thrown could be valued (the thrown pitch must be one the pitcher has an arsenal entry for)."""
    out, skipped = [], 0
    for row in rows:
        rec = score(row)
        runs = {r["pitch_type"]: r["exp_runs"] for r in rec["recommendations"]}
        actual = row["pitch_type"]
        if actual not in runs:
            skipped += 1
            continue
        top = rec["recommendations"][0]
        out.append({"game_pk": row["game_pk"], "balls": int(row["balls"]), "strikes": int(row["strikes"]),
                    "stand": row["stand"], "p_throws": row["p_throws"],
                    "top_pitch": top["pitch_type"], "top_runs": top["exp_runs"],
                    "actual_pitch": actual, "actual_runs": runs[actual],
                    "n_options": len(runs)})
    df = pd.DataFrame(out)
    df.attrs["skipped"] = skipped
    return df


def _shares(pitch_types):
    cats = pd.Series([pitch_category(p) for p in pitch_types])
    return {c: float((cats == c).mean()) for c in PITCH_CATS}


def by_count(df, min_cell=MIN_CELL, n_boot=500):
    """One entry per count with enough situations. Shares are fractions; `left_per100` is runs per 100 pitches."""
    out = []
    for (b, s), g in df.groupby(["balls", "strikes"]):
        if len(g) < min_cell:
            continue
        use, mod = _shares(g["actual_pitch"]), _shares(g["top_pitch"])
        # top_runs >= actual_runs always (the top pick is the maximum), so the "gap" is never negative
        d = paired_bootstrap(g["actual_runs"].to_numpy(), g["top_runs"].to_numpy(), g["game_pk"].to_numpy(), n_boot=n_boot)
        out.append({"count": f"{b}-{s}", "balls": int(b), "strikes": int(s), "n": int(len(g)),
                    "usage": use, "model": mod,
                    "gap_pp": {c: round(100 * (mod[c] - use[c]), 1) for c in PITCH_CATS},
                    "left_per100": {"mean": -100 * d["diff"], "lo": -100 * d["hi"], "hi": -100 * d["lo"]},
                    "agree": float((g["actual_pitch"] == g["top_pitch"]).mean())})
    return out


def by_matchup(df, min_cell=MIN_CELL):
    """The same shares split by batter side vs pitcher hand (e.g. 'L vs R'), pooled over counts."""
    out = []
    for (stand, thr), g in df.groupby(["stand", "p_throws"]):
        if len(g) < min_cell:
            continue
        use, mod = _shares(g["actual_pitch"]), _shares(g["top_pitch"])
        out.append({"matchup": f"{stand}HB vs {thr}HP", "n": int(len(g)), "usage": use, "model": mod,
                    "gap_pp": {c: round(100 * (mod[c] - use[c]), 1) for c in PITCH_CATS}})
    return out


def headlines(count_rows, top=5, min_gap_pp=3.0):
    """Plain-English lines for the largest category gaps, biggest first."""
    cells = [(abs(r["gap_pp"][c]), r, c) for r in count_rows for c in CATS if abs(r["gap_pp"][c]) >= min_gap_pp]
    lines = []
    for _, r, c in sorted(cells, key=lambda t: -t[0])[:top]:
        name = c.replace("_", " ")
        more = r["gap_pp"][c] > 0
        lines.append(f"In {r['count']} counts the model's top pick is a {name[:-1] if name.endswith('s') else name} "
                     f"{100 * r['model'][c]:.0f}% of the time; pitchers threw one {100 * r['usage'][c]:.0f}% "
                     f"({'+' if more else ''}{r['gap_pp'][c]:.0f} points: the model would use it {'more' if more else 'less'}).")
    return lines


def main():
    import replay
    import recommender
    if recommender.RV is None:
        raise SystemExit("The run-value model is not installed. Run train_rv.py first.")
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=20, help="sample every Nth held-out pitch (default 20)")
    args = ap.parse_args()
    print("Loading held-out data ...", flush=True)
    rows = replay.heldout().to_dict("records")[::max(1, args.every)]
    print(f"Valuing {len(rows):,} situations ...", flush=True)
    score = lambda row: replay.score_row(row, detail=False, rank_by="rv")[0]
    df = collect(rows, score)
    print(f"{len(df):,} situations valued ({df.attrs['skipped']:,} skipped: the pitch thrown is not in that pitcher's arsenal).")
    counts, matchups = by_count(df), by_matchup(df)
    print(f"\n{'count':>5} {'n':>6} | usage F/B/O % | model top-pick F/B/O % | gap (points) F/B/O | left per 100 pitches [95% CI]")
    for r in counts:
        f = lambda d: "/".join(f"{100 * d[c]:2.0f}" for c in CATS)
        g = "/".join(f"{r['gap_pp'][c]:+.0f}" for c in CATS)
        lp = r["left_per100"]
        print(f"{r['count']:>5} {r['n']:6d} | {f(r['usage']):>13} | {f(r['model']):>22} | {g:>18} | "
              f"{lp['mean']:.1f} [{lp['lo']:.1f}, {lp['hi']:.1f}]")
    print("\nBy matchup:")
    for r in matchups:
        print(f"  {r['matchup']:>12} n={r['n']:,}  gap F/B/O: " + "/".join(f"{r['gap_pp'][c]:+.0f}" for c in CATS))
    lines = headlines(counts)
    print("\nLargest gaps:")
    for l in lines:
        print(" -", l)
    json.dump({"every": args.every, "n": int(len(df)), "skipped": int(df.attrs["skipped"]), "by_count": counts,
               "by_matchup": matchups, "headlines": lines}, open(os.path.join(ART, "takeaways.json"), "w"), indent=2)
    print(f"\nSaved {ART}/takeaways.json. Estimates from the model, not measured results: see the note at the top of takeaways.py.")


if __name__ == "__main__":
    main()

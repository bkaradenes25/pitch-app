"""
backtest.py -- score the model on held-out pitches and store the result as one 'backtest' run.

    python -u backtest.py              # every held-out pitch (slow: can take an hour+)
    python -u backtest.py --every 10   # every 10th pitch (a few minutes, same statistics)

Use `python -u` (unbuffered) in Git Bash so progress lines show up immediately.
Check progress from another terminal with:  python check_progress.py
"""
import argparse
import time

import db
import replay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=1, help="score every Nth pitch (default 1 = all)")
    ap.add_argument("--rank-by", choices=("prob", "rv"), default="prob",
                    help="prob = rank pitches by success probability (default, comparable with earlier backtests); "
                         "rv = by expected runs saved (needs train_rv.py)")
    args = ap.parse_args()

    db.init_db()
    print("Loading held-out data (this can take a minute) ...", flush=True)
    rows = replay.heldout().to_dict("records")[::max(1, args.every)]
    run_id = db.start_run("backtest", f"{len(rows)} held-out pitches, ranked by {args.rank_by}")
    print(f"Scoring {len(rows):,} pitches (run {run_id}) ...", flush=True)

    t0, batch = time.time(), []
    for i, row in enumerate(rows, 1):
        batch.append(replay.score_row(row, rank_by=args.rank_by)[1])
        if len(batch) >= 500:
            db.log_events(run_id, batch)
            batch = []
        if i % 500 == 0:
            el = time.time() - t0
            eta = el / i * (len(rows) - i)
            print(f"  {i:,}/{len(rows):,}  elapsed {el / 60:.1f} min, ~{eta / 60:.1f} min left", flush=True)
    if batch:
        db.log_events(run_id, batch)
    sb = db.scoreboard(run_id=run_id)
    print("Done.", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in sb.items()}, flush=True)


if __name__ == "__main__":
    main()

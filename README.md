# ⚾ Pitch Recommender

![CI](https://github.com/YOUR-USERNAME/YOUR-REPO/actions/workflows/ci.yml/badge.svg)
<!-- Add a screenshot or GIF at docs/demo.gif, then uncomment: ![Demo](docs/demo.gif) -->

A full-stack app that recommends the next pitch from the game situation **and checks honestly whether those
recommendations hold up** on pitches the model has never seen.

- **Sandbox:** pick a pitcher, count, outs, inning, handedness and runners; see ranked pitch types and a strike-zone
  heatmap (including out-of-zone cells).
- **Replay & Scoreboard:** replay a held-out game pitch by pitch and compare the model's call with the pitch actually
  thrown and how it turned out, with a running scoreboard.
- **Live games:** stream today's MLB games (MLB Stats API) with a recommendation for every at-bat.

## Results at a glance
_All rows are for model v2 (adds batter-vs-pitch-type and pitch-quality features)._

| | |
|---|---|
| Outcome model, held-out test AUC / Brier | 0.783 / 0.181 (baseline Brier 0.234) |
| What drives accuracy | Location (AUC 0.78 → 0.58 without it); pitch quality adds about +0.002 and makes pitch type redundant; batter-vs-pitch-type adds nothing |
| Backtest | 118,503 unseen pitches |
| Pitchers who threw the model's top pick vs not | **+2.4 points** better good-outcome rate (95% CI +1.6 to +3.0; positive in 10 of 12 counts), +2.2 to +2.5 when comparing each pitcher with himself |
| Caveat | An association, not proof of cause; the model still favors sinkers and sliders over fastballs more than pitchers do (label effect) |

Full details, ablation and limitations: **[MODEL_CARD.md](MODEL_CARD.md)**.

## Architecture
```
Statcast (pybaseball) -> monthly Parquet -> train.py (XGBoost + k-means clusters) -> artifacts/
                                                                                      |
MLB Stats API (live feed) -> live.py ----------------------------> FastAPI  <---------+
                                                                    |   \-> SQLite (runs, pitch events, scoreboard)
                                                                    +-> React + TypeScript UI (served by the same app)
```
Python 3.12 · FastAPI · Pydantic · XGBoost · scikit-learn · pandas · SQLite · React 18 · TypeScript · Vite ·
pytest · Vitest · ESLint · Docker · GitHub Actions.

## Quick start
**Docker (one command)**
```bash
docker compose up --build        # http://localhost:8000
```
**Without Docker**
```bash
cd frontend && npm install && npm run build && cp -r dist ../backend/static
cd ../backend && pip install -r requirements-serve.txt && python -m uvicorn app:app    # http://localhost:8000
```
**Development (hot reload)**
```bash
cd backend && pip install -r requirements.txt -r requirements-dev.txt && python -m uvicorn app:app --reload
cd frontend && npm install && npm run dev                                            # http://localhost:5173
```
The repo ships the trained model (`backend/artifacts/`) and a few held-out demo games (`backend/demo_data/`), so
Sandbox and Replay work out of the box. The Live tab needs internet access and a game in progress.

## Rebuilding the model from scratch
```bash
cd backend
python get_data.py          # download the Statcast season by month (cached, resumable; re-fetches old files that lack velocity/spin columns)
python train.py             # train on the regular season; postseason stays held out
python fetch_names.py       # batter names for the Sandbox batter picker (MLB Stats API)
python build_locations.py   # real pitch locations per pitcher/pitch type/count (training period only)
python -u backtest.py       # score every held-out pitch into SQLite (add --every 10 for a quick run)
python analyze.py           # baselines, count-adjusted and within-pitcher comparison, bootstrap intervals
python ablation.py          # which feature groups drive the accuracy (incl. the two v2 groups)
python summary.py && python make_demo_data.py   # bundle results and demo games for deployment
```

## How pitches are scored
- **Ranking score:** the model's average success probability over locations sampled from where *that pitcher* really
  throws the pitch in this kind of count (ahead / even / behind). Comparable across pitch types and not inflated by
  picking the best cell.
- **Heatmap:** success probability if the pitch is located at an exact spot (5x5 grid incl. out-of-zone cells).

## 3D view
Every results panel has a **2D / 3D** toggle (2D is the default). The 3D view (three.js, loaded only when opened) shows the
heatmap as bars at the front of the plate: taller and greener means a higher success probability, the best spot is outlined,
and hovering a bar shows its number. Pitches are drawn as real flight paths from the release point (50 ft) to the plate,
computed from the tracked position, velocity and acceleration of each pitch; **Play flight** replays the last pitch in slow
motion. Camera presets: catcher, pitcher, side. It needs WebGL and falls back to a message without it, and it respects
`prefers-reduced-motion`.
- **Live games** show flight paths with no extra setup. **Replay** needs the extra tracking columns:
  run `python get_data.py --refresh` once (re-downloads the season), otherwise Replay shows only the plate location.
- The flight maths is in `backend/trajectory.py` and `frontend/src/trajectory.ts` (both tested; the 3D path ends exactly at the recorded plate location).

## Feel (Replay tab)
While a held-out game replays, a **Feel** panel scores the current pitcher against *his own* normal: a 0-100 score (50 = his usual)
over his last 15 pitches, a trend line, and the four parts behind it: velocity, spin, movement shape and release point, each judged
per pitch type. Early in a game it says "too early to tell" instead of guessing.
- Baselines (`python build_feel_baselines.py`, needs `get_data.py --refresh` first) use only the pitcher's regular-season pitches
  before the held-out period, so the replayed games were never part of his baseline. Release point is the ball's position at 50 ft,
  recovered from the flight numbers.
- It describes how consistent a pitcher is with himself, not his mental state. Whether it predicts results is tested separately
  (planned next step), and the panel says it has not been shown yet.

## Run-value model (what the app ranks by)
The original label ("good outcome") treats a weak ground ball and a strikeout the same and ignores the count. So the app now predicts
what happens to each pitch (ball, called strike, swinging strike, foul, hit by pitch, or weak / medium / hard contact) and rolls the
probabilities up to expected **runs saved** per pitch, using the average run value of each outcome in that count and base state
(`run_value.py`, `train_rv.py`). Pitches are ranked by it, the bars show runs saved per 100 pitches, and the heatmap can show runs or
success %. If the run-value files are not installed, the app falls back to the original success-probability ranking.

On 109,347 held-out pitches (positive = good for the pitcher; a single pitch is a noisy event, so the model explains only a few percent of
its variance, which still adds up over a hundred pitches):

| model | RMSE | correlation | calibration slope |
|---|---|---|---|
| Outcome model, rolled up to runs (used by the app) | 0.2217 | 0.194 | 1.03 |
| Regression fitted straight to run value | 0.2218 | 0.193 | 1.11 |
| Average by count and bases (no pitch information) | 0.2260 | 0.013 | 0.72 |

The roll-up is slightly better than the direct regression (squared-error difference +0.000052, 95% interval [+0.000008, +0.000097]) and far
better than the baseline. It is well calibrated: in ten equal bins from lowest to highest prediction, predicted and actual runs saved
agree throughout (from -0.087 vs -0.091 to +0.059 vs +0.060). Cluster features are not used.
`python backtest.py --rank-by rv` runs the replay backtest with the new ranking; the default keeps the original ranking so earlier results stay comparable.

## Baseball takeaways
`python takeaways.py` asks the run-value model, for a sample of held-out pitches, which of the pitcher's own pitches would save the most runs in that
exact situation, and compares it with what he threw. Same pitchers, same situations, so a gap in pitch-type shares is not a difference in who was
pitching. Results are written to `artifacts/takeaways.json`.

**What it found** (5,940 situations, every 20th held-out pitch; F/B/O = fastballs / breaking balls / offspeed; gap = model's top-pick share minus share thrown):

| count | n | thrown F/B/O % | model's top pick F/B/O % | gap (points) | runs per 100 pitches the model sees between its top pick and the pitch thrown |
|---|---|---|---|---|---|
| 0-0 | 1,553 | 60/31/10 | 54/38/8 | -6/+7/-2 | 0.4 |
| 0-1 | 722 | 51/31/19 | 57/32/10 | +7/+2/-8 | 0.5 |
| 0-2 | 439 | 46/37/17 | 35/43/22 | -11/+6/+5 | 0.7 |
| 1-0 | 567 | 64/24/12 | 63/30/7 | -1/+6/-5 | 0.7 |
| 1-1 | 608 | 52/33/15 | 50/38/12 | -2/+5/-3 | 0.6 |
| 1-2 | 563 | 43/36/21 | 30/47/23 | -13/+11/+2 | 0.8 |
| 2-0 | 185 | 66/24/10 | 70/23/6 | +4/0/-4 | 0.9 |
| 2-1 | 303 | 57/29/14 | 53/37/10 | -4/+8/-4 | 0.8 |
| 2-2 | 473 | 49/36/16 | 30/52/18 | -19/+16/+2 | 1.0 |
| 3-2 | 309 | 63/27/10 | 47/41/12 | -16/+15/+2 | 1.9 |

- **Two-strike counts are where pitchers and the model disagree most.** In 1-2, 2-2 and 3-2 counts the model would throw a breaking ball 11 to 16 points
  more often and a fastball 13 to 19 points less often. In 2-2 counts pitchers threw a fastball 49% of the time; the model's top pick is one 30% of the time.
- **Early counts are close.** In 0-0 and 1-0 the gaps are within 7 points, so pitchers' first-pitch habits look reasonable to the model.
- **Behind in the count, the model leans fastball.** In 2-0 it picks a fastball 4 points more than pitchers threw it. In 0-1 it picks one 7 points more and an offspeed pitch
  8 points less (pitchers threw offspeed 19% of the time after a first-pitch strike; the model's top pick is offspeed 10%).
- **Matchups:** pooled over counts, the model wants breaking balls most against left-handed pitchers from right-handed batters (+12 points) and fastballs
  least in left-on-left (-13 points). These cells are smaller (680 to 2,218 situations), so treat them as leads.
- **Size of the gap:** the model sees 0.4 to 1.0 runs per 100 pitches between its top pick and the pitch thrown in most counts, and 1.9 in 3-2 counts.

**How far to trust it.** These are model estimates, not measured outcomes, and the runs figures are best read as an upper bound: taking the best of several noisy
estimates is biased upward, and the 95% intervals (which resample games) do not cover that bias. Pitchers choose for reasons the model cannot see (sequencing, scouting,
the catcher's call, the pitch they feel best about), and a pitcher's own location sample for a pitch type does not change with how often he throws it. Sampling every 20th pitch leaves
small counts such as 2-0 (185 situations) noisy. Read a gap as "the model and pitchers disagree here", not "teams lose this many runs"; the two-strike pattern is the
one worth testing further (for example by checking whether pitchers who already throw more breaking balls in those counts really save runs).

## Why these modeling choices
See **Design decisions and the evidence for them** in [MODEL_CARD.md](MODEL_CARD.md): model comparison (boosted trees beat a linear model and
a random forest; XGBoost is statistically close to scikit-learn's boosting) and a cluster study (the k-means pitcher and hitter clusters add no
predictive value once the batter and pitch-quality features are in, so the run-value model does not use them).

## Pitch tunneling
The **Tunneling** tab compares two of a pitcher's pitches: a side view, the hitter's view and a gap chart, with a slider to move
both balls along their flight and a 2D/3D toggle. It reports the gap at a decision point (23.8 ft from the plate, about the last
0.18 s; one convention of several), the gap at the plate, their ratio, and how much later or earlier the second pitch arrives.
"Best tunnels" lists the pitch pairs that separate most for that pitcher.
- Each pitch type is that pitcher's **average** flight (`python build_paths.py` writes `backend/artifacts/pitch_paths.json` from the
  tracking data; needs `get_data.py --refresh` first). It describes how he throws, not any single pitch.
- Tunneling is a popular idea, but how much it matters for results is debated. The recommendation model does not use it.

## Look and feel
- **Pitch-trail background:** faint, slowly drifting pitch flights (fastballs, sliders, curves, changeups...) behind the page. They are real
  flight paths from the same physics as the 3D view, drawn from the side with the height exaggerated so the break is visible.
  Decorative only: it never captures the mouse, is hidden from screen readers, draws one frozen frame under `prefers-reduced-motion`, and
  caps at about 30 fps.
- **Night game / Day game theme:** a toggle in the header (night is the default, the choice is remembered in the browser).

## Engineering notes
- Live-feed parsing is covered by contract tests against saved feed files (`backend/tests/fixtures`); add real ones with `python capture_fixture.py <gamePk>`.
- Chronological train/validation/test split; clusters and location samples built from training-period data only.
- Missing model inputs raise an error instead of being silently zero-filled; unknown players map to cluster -1.
- Input validation with Pydantic; typed API responses on the frontend (`frontend/src/types.ts`).
- Backend tests (pytest) cover the database, scoring logic, label rules, feed parsing and API; frontend tests (Vitest)
  cover the components. CI runs ESLint, the TypeScript check, both test suites, a production build, and a smoke test of
  the Docker container on every push and pull request.

## Project structure
```
backend/   app.py (API) · trajectory.py · build_paths.py · feel.py · build_feel_baselines.py · recommender.py · replay.py · db.py · live.py · shared.py
           train.py · get_data.py · build_locations.py · backtest.py · analyze.py · ablation.py
           artifacts/ (trained model + lookups) · demo_data/ · tests/
frontend/  src/{components,views}/ · types.ts · api.ts · tests next to the code
Dockerfile · docker-compose.yml · .github/workflows/ci.yml · MODEL_CARD.md
```

## Data and disclaimer
Pitch data: MLB Statcast via Baseball Savant, retrieved with `pybaseball`. The repo includes only a small sample
(`backend/demo_data`); the full dataset is not redistributed, so check Baseball Savant / MLB terms before reusing it.
This is an educational project, not affiliated with MLB or any team, and not intended for in-game decisions or betting.

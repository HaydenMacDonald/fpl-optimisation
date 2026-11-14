# Modified Average FPL Forecast and Optimisation

A forecast-based Fantasy Premier League squad optimiser implementing the
best-performing method from Kristiansen, Gupta and Eilertsen,
*Developing a Forecast-Based Optimization Model for Fantasy Premier League*
(NTNU Master's thesis, 2018): the **Modified Average** forecast (thesis
Section 5.2.1) feeding a **rolling-horizon mixed-integer program** (thesis
Chapters 4 and 5), built as an improvement pass over
[HaydenMacDonald/fpl-linear-optimization](https://github.com/HaydenMacDonald/fpl-linear-optimization).

Everything is open source: pandas + PuLP with the bundled CBC solver.
No proprietary solver, no paid data.

## Backtest result (2023-24 season, no chips, fully automated)

| Configuration | Total | Mean/GW | Std/GW | Transfers | Point hits |
|---|---|---|---|---|---|
| horizon 1, planning penalty 8 (default) | **2,260** | **59.5** | 21.4 | 45 | 8 |
| horizon 3, planning penalty 8 | 2,243 | 59.0 | 22.3 | 60 | 23 |
| horizon 2, planning penalty 8 | 2,166 | 57.0 | 18.2 | 60 | 23 |
| horizon 2, planning penalty 12 | 2,133 | 56.1 | 19.9 | 41 | 4 |
| horizon 1, planning penalty 4 | 2,081 | 54.8 | 21.6 | 85 | 48 |
| horizon 2, planning penalty 4 | 2,047 | 53.9 | 22.2 | 93 | 56 |

For context, the 2023-24 overall FPL winner (with chips, out of ~10.9m
managers) scored 2,799; the community's usual "good season" yardstick is
about 50 points per gameweek. The thesis's own best configuration scored a
mean of 54.74 on its (different) test season. Two thesis findings replicate
cleanly here: sub-horizon 1 with track length 5 is the best combination, and
raising the *internal* transfer penalty above the real 4-point rule improves
results because it stops noisy forecasts from churning transfers (the model
still pays the real 4 points per hit in scoring; the higher value only
shapes decisions).

The full run takes about 12 seconds for 38 gameweeks on CBC, so weekly live
use is trivially fast.

Treat single-season numbers with the same caution the thesis urges: one
season is one sample. The harness makes testing more seasons a one-line
change.

## Layout

```
Pipfile / Pipfile.lock pipenv environment (requirements.txt kept as fallback)
run_backtest.py        backtest entry point (see --help)
fetch_data.sh          downloads historical seasons from vaastav/Fantasy-Premier-League
src/data.py            per-player-per-fixture panel (schema shared by backtest and live use)
src/elo.py             self-contained Elo ratings computed from fixture results
src/forecast.py        Modified Average forecaster (thesis Eq 5.1-5.3)
src/optimiser.py       initial-squad MIP + rolling-horizon transfer MIP
src/backtest.py        season replay with auto-subs, captain/vice, sell-price tracking
results/               backtest logs
```

## Getting up and running

### 0. Prerequisites

* Python 3.10 or newer (`python3 --version` to check)
* pipenv (`pip install pipenv` if you don't have it)
* `curl` for the data download script (preinstalled on macOS and Linux;
  on Windows, use WSL or download the four CSVs per season manually from
  github.com/vaastav/Fantasy-Premier-League into `data/<season>/`)
* No solver installation needed: PuLP bundles CBC

### 1. Install

From inside this folder:

```bash
pipenv install
```

This creates the project's virtual environment and installs the four
dependencies (pandas, numpy, pulp, requests) at the exact versions pinned
in `Pipfile.lock`. Run commands either by prefixing them with
`pipenv run`, as the examples below do, or by entering the environment
once with `pipenv shell` and dropping the prefix. Three script shortcuts
are defined in the Pipfile: `pipenv run backtest`, `pipenv run live`, and
`pipenv run test` (arguments pass through, e.g.
`pipenv run live --entry 1234567`).

If you prefer not to use pipenv, `requirements.txt` is kept in sync:
`python3 -m venv .venv && source .venv/bin/activate && pip install -r
requirements.txt`, then drop the `pipenv run` prefix from every command
below.

### 2. Download historical data

```bash
chmod +x fetch_data.sh           # only needed once, if not already executable
./fetch_data.sh                  # pulls 2022-23 and 2023-24 (~11 MB)
```

This is needed for backtesting, and recommended for live use early in a
season (the forecaster seeds from the previous season until players have
five matches of history). Other seasons: `./fetch_data.sh 2021-22 2024-25`.

### 3. Run the backtest (verifies your install)

```bash
pipenv run backtest
```

You should see one line per gameweek and, after roughly 10 to 30 seconds, a
summary ending near 2,260 total points (small variations are possible if
CBC picks a different optimum among ties). Results land in
`results/backtest_log.csv`. Common variations:

```bash
pipenv run backtest --horizon 3            # plan 3 gameweeks ahead
pipenv run backtest --penalty 12           # more conservative transfers
pipenv run backtest --prior 2021-22 --target 2022-23   # other season (fetch first)
pipenv run backtest --help                 # everything else
```

### 4. Run it live for your own team

Find your entry id: log into fantasy.premierleague.com, open the Points
page, and copy the number from the URL (`.../entry/1234567/event/5` means
your id is 1234567). Then:

```bash
pipenv run live --entry 1234567
```

First run of the day fetches ~800 player histories and takes a couple of
minutes; everything is cached under `cache/` so re-runs are instant. Early
in a season, add last season as a seed:

```bash
./fetch_data.sh 2024-25
pipenv run live --entry 1234567 --prior-season 2024-25
```

If you prefer not to use your entry id, copy `my_team.example.json`, edit
it to match your squad (player names, bank, free transfers, and optionally
what you paid for each player), then:

```bash
pipenv run live --squad-file my_team.json
```

For gameweek 1 or a wildcard week:

```bash
pipenv run live --wildcard
```

The output is the recommended transfers, starting XI with captain and
vice, bench order, and your bank and free transfers afterward. Check the
printed free-transfer count: it is estimated from public data, and
`--free-transfers N` corrects it if wrong.

### 5. Verify the pipeline without touching the network (optional)

```bash
pipenv run test
```

Runs the entire live path against mocked API payloads built from the
historical data, including the ClubElo name mapping.

### Troubleshooting

* `could not uniquely resolve player 'X'`: several players share that
  name fragment; the error lists candidates, use a fuller name.
* `[clubelo] no rating found for '<club>'`: ClubElo spells that club
  differently; add one line to `CLUBELO_ALIASES` in `src/live.py`, or run
  with `--elo internal` to sidestep ClubElo entirely.
* Live fetch fails or hangs: the FPL API occasionally rejects
  scripted requests or rate-limits; wait a minute and re-run (the cache
  means completed downloads are not repeated). The live HTTP calls are the
  one part not exercised in this package's tests, so transport-level
  quirks are the most likely first-run issue.
* Solver errors or `Optimal` assertion failures usually mean an infeasible
  input: a squad file that breaks FPL rules (not 15 players, more than 3
  from one club, wrong position mix) or a bank inconsistent with it.

## What was fixed or added relative to the original repo

1. **A real forecast.** The original used last season's total points or
   ownership percentage as "expected points". This implements the thesis's
   Modified Average: an Elo-weighted rolling average of each player's last
   five match scores, scaled by opponent strength (team Elo over opponent
   Elo), a home/away field factor (1.13 / 0.87), and a form streak factor,
   with per-fixture forecasts so double gameweeks add up and blanks are zero.
2. **Working multi-gameweek transfer planning.** The original repo's
   multi-week optimiser was disabled and broken (wrong constructor call, no
   budget carry-over, inconsistent penalties of 12 vs 4). This package
   implements the thesis rolling horizon correctly: budget flows between
   weeks, squad continuity is enforced, free transfers bank up to a cap
   (2 in the 2023-24 rules; `--bank-cap 5` for the current rules), and the
   penalty is 4 everywhere in scoring.
3. **Missing squad mechanics.** Vice-captain (epsilon-weighted), three
   ordered bench priorities (replacing a flat 0.2 bench weight), and the FPL
   sell-price rule (you keep only half of a price rise, rounded down),
   tracked via per-player purchase prices.
4. **Honest backtesting.** Realized scoring applies auto-substitutions with
   formation legality, the captain's double (vice if the captain plays 0
   minutes), and transfer hits. Forecasts for gameweek t use only
   information available before gameweek t; results are ingested into the
   forecaster's history strictly after each week is solved. Elo snapshots
   are taken before each gameweek is played.
5. **Data layer fixes.** The dead FiveThirtyEight SPI fetcher is gone (that
   feed no longer exists), the hardcoded '2020/21' season string is gone,
   and players are identified across seasons by their stable FPL `code`.

## Design decisions and their trade-offs

**Elo is computed internally, not fetched from ClubElo.** The backtest must
be reproducible offline, so `src/elo.py` runs a standard football Elo
(K=20, 65-point home advantage, damped goal-difference multiplier) over the
warm-up and test seasons, snapshotting ratings before each gameweek. In
live use you can swap in the free ClubElo CSV API
(`api.clubelo.com/YYYY-MM-DD`); the forecaster only needs a
`{team_name: rating}` dict per gameweek.

**Availability is a proxy in backtests.** The thesis zeroes forecasts for
injured or suspended players using the FPL injury feed, but that feed is
not archived per gameweek. The backtest instead treats a player as
unavailable if he played 0 minutes in his team's last two matches. This is
the largest source of unrealism: the model occasionally captains someone a
human would have known was injured, and it cannot know about summer
departures in gameweek 1 (it started 2023-24 by captaining Harry Kane, who
had just left for Bayern, exactly the early-season weakness the thesis
documents). In live use, pass `chance_of_playing_next_round` from the FPL
API into `availability_override`, which multiplies forecasts directly.

**A candidate pool keeps the MIP small.** Each window optimises over the
top 28 players per position by forecast plus the incumbent squad
(roughly 120-130 players), not all ~800. This is what makes CBC solve each
week in well under a second. The pool size is a parameter; doubling it
changed nothing in testing because Modified Average forecasts are dense at
the top.

**Players need a minimum history before they are forecastable.** A player
with fewer than `min_records` match records (default 3) gets a forecast of
zero, per the thesis rule of excluding players until sufficient data
exists. Without this, a promoted-club player with one huge opening-day
score becomes the model's captain, since one match is his entire tracking
average. The threshold costs a little in backtests (2,159 vs 2,260 total
on 2023-24 at thresholds 3 vs 1, with 2 and 4 in between), because the
unfiltered model sometimes profits from chasing one-game wonders, but the
filtered behaviour is the defensible one. Side effect worth knowing: for
the first few gameweeks of a season, players at promoted clubs and other
players new to the league are valued at zero, which makes the model too
eager to sell them; treat early-season sales of such players with
scepticism.

**Chips are deliberately excluded.** The thesis's own results show its
chip-gating heuristics often *reduced* performance (Modified Average fell
from top 8% to top 12% with chips). A safer design, noted by the thesis
itself, is to run chip-free and layer chips on afterwards, where they can
only add points (Bench Boost/Triple Captain after the squad and captain are
chosen, Wildcard/Free Hit to pay for already-planned transfer bursts). That
overlay is the natural next feature.

## Live use

`run_live.py` produces a weekly recommendation for your actual team from
the official FPL API, with Elo from the free ClubElo API. Commands are in
"Getting up and running" above; specifics worth knowing:

* **ClubElo team names differ from FPL's** (Spurs vs Tottenham, Man Utd vs
  Man United, Nott'm Forest vs Forest). `src/live.py` maps them via an
  alias table plus normalised, substring, and shared-prefix fallbacks, and
  prints a warning naming any club it could not match (which then gets the
  default rating). If you see that warning, add one line to
  `CLUBELO_ALIASES`. `--elo internal` switches to Elo computed from this
  season's results instead.
* **Availability is real in live mode.** The official
  `chance_of_playing_next_round` and status flags scale or zero forecasts,
  closing the backtest's injury blind spot.
* **Two things the public API does not expose.** Purchase prices (needed
  for exact sell values) require login, so the runner assumes sell =
  current price unless you supply a `purchases` map in your squad file.
  Free transfers are reconstructed from your public transfer and chip
  history; the printout marks the number as estimated, and
  `--free-transfers N` overrides it.
* Defaults: horizon 1, track 5, planning penalty 8 (the backtest winners),
  bank cap 5 (current rules).

`tests/test_live_pipeline.py` exercises the whole live path against mocked
API payloads built from real historical data, including the ClubElo name
mapping and its fallbacks. Note: the live HTTP endpoints themselves were
not reachable from the environment this was built in, so first-run issues,
if any, will be in the transport layer (timeouts, rate limiting), not the
pipeline logic.

## Roadmap (mirrors the assessment that preceded this build)

* Chip overlay (see above), then thesis-style gated chip constraints for
  comparison.
* Regression forecaster (lasso variable selection, then per-position OLS)
  as a second method; the panel already carries every variable it needs.
* Odds-based team components: ClubElo publishes free scoreline
  probabilities for upcoming fixtures, and Football-Data.co.uk provides
  free historical match odds, which together cover clean-sheet probability
  and expected goals without paid player-prop feeds.
* Risk handling (player variance + correlation cap) on the candidate pool,
  last, since it is the only piece that threatens solve times.

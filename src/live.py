"""Live mode: current-season data from the official FPL API and Elo from the
free ClubElo CSV API.

Endpoints used (all public, no login):
    https://fantasy.premierleague.com/api/bootstrap-static/
        players (ids, codes, positions, prices, availability flags), teams,
        events (gameweeks with deadlines and status)
    https://fantasy.premierleague.com/api/fixtures/
        full fixture list with results so far
    https://fantasy.premierleague.com/api/element-summary/{id}/
        one player's per-gameweek history this season
    https://fantasy.premierleague.com/api/entry/{id}/            (optional)
    https://fantasy.premierleague.com/api/entry/{id}/event/{gw}/picks/
    https://fantasy.premierleague.com/api/entry/{id}/history/
    https://fantasy.premierleague.com/api/entry/{id}/transfers/
        your public team, bank, chips and transfer history
    http://api.clubelo.com/{YYYY-MM-DD}
        full Elo ranking for that date, as CSV (Rank,Club,Country,Level,
        Elo,From,To)

Everything is cached to disk under `cache/` keyed by date, so repeated runs
on the same day cost one download. Element summaries are fetched with a
small thread pool and a polite delay.

What the public API cannot tell us, and how the runner handles it:
  * purchase prices (needed for the exact sell-price rule) require login.
    Default: sell price = current price. Override with a purchases JSON.
  * free transfers are not exposed. The runner reconstructs them from your
    public transfer + chip history (estimate, printed as such). Override
    with --free-transfers.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from .data import SeasonData, POSITIONS
from .elo import EloTracker, DEFAULT_RATING

FPL_BASE = "https://fantasy.premierleague.com/api"
CLUBELO_BASE = "http://api.clubelo.com"
UA = {"User-Agent": "modified-average-fpl/1.0 (research; polite)"}


# --------------------------------------------------------------------- cache
def _cached_get(url: str, cache_dir: str, key: str, is_json: bool = True):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, key)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f) if is_json else f.read()
    r = requests.get(url, headers=UA, timeout=30)
    r.raise_for_status()
    payload = r.json() if is_json else r.text
    with open(path, "w") as f:
        json.dump(payload, f) if is_json else f.write(payload)
    return payload


def _today() -> str:
    return dt.date.today().isoformat()


# ----------------------------------------------------------------- FPL fetch
class FPLClient:
    def __init__(self, cache_dir: str = "cache"):
        self.cache = os.path.join(cache_dir, _today())

    def bootstrap(self) -> dict:
        return _cached_get(f"{FPL_BASE}/bootstrap-static/", self.cache, "bootstrap.json")

    def fixtures(self) -> list:
        return _cached_get(f"{FPL_BASE}/fixtures/", self.cache, "fixtures.json")

    def element_summary(self, element_id: int) -> dict:
        return _cached_get(f"{FPL_BASE}/element-summary/{element_id}/",
                           self.cache, f"element_{element_id}.json")

    def element_summaries(self, ids: list[int], workers: int = 8,
                          delay: float = 0.05) -> dict[int, dict]:
        out = {}

        def one(i):
            time.sleep(delay)
            out[i] = self.element_summary(i)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(one, ids))
        return out

    def entry(self, entry_id: int) -> dict:
        return _cached_get(f"{FPL_BASE}/entry/{entry_id}/", self.cache,
                           f"entry_{entry_id}.json")

    def entry_picks(self, entry_id: int, gw: int) -> dict:
        return _cached_get(f"{FPL_BASE}/entry/{entry_id}/event/{gw}/picks/",
                           self.cache, f"picks_{entry_id}_{gw}.json")

    def entry_history(self, entry_id: int) -> dict:
        return _cached_get(f"{FPL_BASE}/entry/{entry_id}/history/", self.cache,
                           f"hist_{entry_id}.json")

    def entry_transfers(self, entry_id: int) -> list:
        return _cached_get(f"{FPL_BASE}/entry/{entry_id}/transfers/", self.cache,
                           f"transfers_{entry_id}.json")


# -------------------------------------------------------- FPL -> SeasonData
def build_live_season(bootstrap: dict, fixtures: list,
                      summaries: dict[int, dict], season_label: str) -> SeasonData:
    """Assemble the same SeasonData the backtest uses, from live API payloads."""
    teams = pd.DataFrame(bootstrap["teams"])[["id", "name"]]
    id_to_name = teams.set_index("id")["name"].to_dict()

    els = pd.DataFrame(bootstrap["elements"])
    players = pd.DataFrame(dict(
        element=els["id"], code=els["code"],
        name=els["first_name"] + " " + els["second_name"],
        position=els["element_type"].map(POSITIONS),
        team_id=els["team"],
    ))
    meta = players.set_index("element")

    rows = []
    for eid, summ in summaries.items():
        if eid not in meta.index:
            continue
        m = meta.loc[eid]
        for h in summ.get("history", []):
            rows.append(dict(
                season=season_label, gw=int(h["round"]), element=eid,
                code=int(m.code), name=m["name"], position=m.position,
                team_id=int(m.team_id), team_name=id_to_name[int(m.team_id)],
                opponent_id=int(h["opponent_team"]), was_home=bool(h["was_home"]),
                kickoff_time=h["kickoff_time"], minutes=int(h["minutes"]),
                total_points=int(h["total_points"]), value=int(h["value"]),
            ))
    panel = pd.DataFrame(rows)
    if not panel.empty:
        panel = panel.sort_values(["gw", "kickoff_time", "element"]).reset_index(drop=True)

    fx = pd.DataFrame(fixtures)
    fx = fx.rename(columns={"event": "gw"})[
        ["gw", "kickoff_time", "team_h", "team_a",
         "team_h_score", "team_a_score", "finished"]
    ].dropna(subset=["gw"])
    fx["gw"] = fx["gw"].astype(int)

    # price today, replicated across gameweek columns so forecast lookups work
    now_cost = els.set_index("id")["now_cost"]
    gws = sorted({int(e["id"]) for e in bootstrap["events"]})
    prices = pd.DataFrame({g: now_cost for g in gws})
    prices.index.name = "element"

    return SeasonData(season=season_label, panel=panel, fixtures=fx,
                      teams=teams, players=players, prices=prices)


def availability_from_bootstrap(bootstrap: dict) -> dict[int, float]:
    """code -> multiplier from the official availability feed.
    status: a=available, d=doubtful, i=injured, s=suspended,
    u=unavailable/left, n=not eligible."""
    out = {}
    for e in bootstrap["elements"]:
        chance = e.get("chance_of_playing_next_round")
        status = e.get("status", "a")
        if status in ("i", "s", "u", "n"):
            out[e["code"]] = 0.0
        elif chance is not None:
            out[e["code"]] = max(0.0, min(1.0, chance / 100.0))
    return out


def next_gameweek(bootstrap: dict) -> int:
    for ev in bootstrap["events"]:
        if ev.get("is_next"):
            return int(ev["id"])
    for ev in bootstrap["events"]:
        if not ev.get("finished"):
            return int(ev["id"])
    raise RuntimeError("season appears to be over")


# ------------------------------------------------------------------ ClubElo
# FPL team name -> ClubElo club name where they differ. Anything not listed
# is matched by normalisation, then substring. Unmatched clubs fall back to
# a default rating with a printed warning.
CLUBELO_ALIASES = {
    "Spurs": "Tottenham",
    "Man Utd": "Man United",
    "Nott'm Forest": "Forest",
    "Sheffield Utd": "Sheffield United",
    "Wolves": "Wolves",
}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower())


class ClubEloProvider:
    """Elo snapshots from api.clubelo.com, one fetch per needed date, cached.

    Implements the same `.before(season, gw)` interface as EloTracker. The
    gameweek is mapped to its FPL deadline date, and the ClubElo ranking for
    that date is used, so the snapshot is 'before the gameweek' by
    construction. For historical records outside the deadline map (e.g. the
    prior season used to seed early gameweeks), an optional fallback tracker
    is consulted instead.
    """

    def __init__(self, gw_deadline_dates: dict[int, str], team_names: list[str],
                 season_label: str, cache_dir: str = "cache",
                 fallback: EloTracker | None = None):
        self.dates = gw_deadline_dates
        self.team_names = team_names
        self.season_label = season_label
        self.cache = os.path.join(cache_dir, "clubelo")
        self.fallback = fallback
        self._snaps: dict[str, dict[str, float]] = {}
        self._warned: set[str] = set()

    def _match(self, name: str, elo_by_norm: dict[str, float]) -> float | None:
        candidates = [CLUBELO_ALIASES.get(name, name), name]
        for cand in candidates:
            v = elo_by_norm.get(_norm(cand))
            if v is not None:
                return v
        for cand in candidates:  # substring either way
            nc = _norm(cand)
            for k, v in elo_by_norm.items():
                if nc in k or k in nc:
                    return v
        for cand in candidates:  # shared prefix (handles Utd/United etc.)
            nc = _norm(cand)
            best, best_len = None, 0
            for k, v in elo_by_norm.items():
                n = 0
                for a, b in zip(nc, k):
                    if a != b:
                        break
                    n += 1
                if n > best_len:
                    best, best_len = v, n
            if best is not None and best_len >= 6:
                return best
        return None

    def _fetch_date(self, date: str) -> dict[str, float]:
        if date in self._snaps:
            return self._snaps[date]
        text = _cached_get(f"{CLUBELO_BASE}/{date}", self.cache,
                           f"{date}.csv", is_json=False)
        df = pd.read_csv(io.StringIO(text))
        df = df[df["Country"] == "ENG"]
        elo_by_norm = {_norm(c): float(e) for c, e in zip(df["Club"], df["Elo"])}
        snap = {}
        for name in self.team_names:
            val = self._match(name, elo_by_norm)
            if val is None:
                if name not in self._warned:
                    print(f"  [clubelo] no rating found for '{name}', "
                          f"using default {DEFAULT_RATING}; add an alias in "
                          f"live.CLUBELO_ALIASES if this is wrong")
                    self._warned.add(name)
                val = DEFAULT_RATING
            snap[name] = val
        self._snaps[date] = snap
        return snap

    def before(self, season: str, gw: int) -> dict[str, float]:
        if season == self.season_label and gw in self.dates:
            return self._fetch_date(self.dates[gw])
        if self.fallback is not None:
            return self.fallback.before(season, gw)
        # last resort: earliest known date this season
        first = min(self.dates)
        return self._fetch_date(self.dates[first])


def gw_deadline_dates(bootstrap: dict) -> dict[int, str]:
    out = {}
    for ev in bootstrap["events"]:
        out[int(ev["id"])] = ev["deadline_time"][:10]
    return out


# -------------------------------------------------- your team from entry id
def free_transfer_estimate(history: dict, transfers: list, upto_gw: int,
                           bank_cap: int = 5) -> int:
    """Reconstruct free transfers from public history. Rules: +1 per
    gameweek, capped; extra transfers beyond the balance are hits and do not
    take it below the floor; Wildcard/Free Hit weeks leave the balance
    untouched. This is an ESTIMATE; override with --free-transfers if you
    know your true number."""
    chips_by_gw = {c["event"]: c["name"] for c in history.get("chips", [])}
    used_by_gw: dict[int, int] = {}
    for t in transfers:
        used_by_gw[t["event"]] = used_by_gw.get(t["event"], 0) + 1
    ft = 1
    for gw in range(2, upto_gw + 1):
        prev = gw - 1
        if chips_by_gw.get(prev) in ("wildcard", "freehit"):
            used = 0
        else:
            used = used_by_gw.get(prev, 0)
        ft = max(1, min(bank_cap, ft - min(used, ft) + 1))
    return ft


def load_entry_state(client: FPLClient, entry_id: int, bootstrap: dict,
                     bank_cap: int = 5) -> dict:
    """Squad, bank and estimated free transfers from a public entry id."""
    current = None
    for ev in bootstrap["events"]:
        if ev.get("is_current"):
            current = int(ev["id"])
    if current is None:  # pre-season
        raise RuntimeError("no current gameweek; pass --squad-file instead")
    picks = client.entry_picks(entry_id, current)
    squad = [p["element"] for p in picks["picks"]]
    bank = picks["entry_history"]["bank"]  # tenths of a million
    hist = client.entry_history(entry_id)
    trans = client.entry_transfers(entry_id)
    ft = free_transfer_estimate(hist, trans, current + 1, bank_cap)
    return dict(squad=squad, bank=float(bank), free_transfers=ft,
                as_of_gw=current)

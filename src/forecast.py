"""Modified Average forecaster (thesis Section 5.2.1, Equations 5.1-5.3).

Expected points for player p in an upcoming fixture:

    rho_hat = tracking_average * opponent_strength * field_factor
              * streak_factor * availability

tracking_average  = (1/m) * sum over last m match records of
                    points_i * OppElo_i / TeamElo_i          (Eq 5.2)
opponent_strength = TeamElo_now / OppElo_now                 (Eq 5.3)
field_factor      = 1.13 home, 0.87 away (thesis Table 6.1)
streak_factor     = 0.95..1.05: starts at 1.01 after 2 consecutive
                    matches above X=5 points, +0.01 per further match,
                    capped after 6; mirrored below Y=2 points; reset
                    to 1.0 when the streak breaks (thesis Sec 5.2.1)

Availability: the thesis zeroes forecasts for injured/suspended players
using the FPL injury feed. That feed is not archived per-gameweek, so in
backtests we use a documented proxy: a player is treated as unavailable
if he played 0 minutes in each of his team's last `absence_window`
matches. In live use, wire `chance_of_playing_next_round` from the FPL
API into `availability_override` instead.

Double gameweeks: one forecast per fixture, summed. Blank gameweeks: no
fixture, so 0. The optimal thesis configuration (track length 5,
sub-horizon 1) is the default.
"""

from __future__ import annotations

from collections import defaultdict

import pandas as pd

from .data import SeasonData, upcoming_fixtures

FIELD_HOME = 1.13
FIELD_AWAY = 0.87
STREAK_HIGH_X = 5
STREAK_LOW_Y = 2


def _streak_factor(points_seq: list[float]) -> float:
    """points_seq: most recent LAST. Thesis rule with X=5, Y=2."""
    if len(points_seq) < 2:
        return 1.0
    up = down = 0
    for p in reversed(points_seq):
        if p > STREAK_HIGH_X:
            up += 1
        else:
            break
    for p in reversed(points_seq):
        if p < STREAK_LOW_Y:
            down += 1
        else:
            break
    if up >= 2:
        return min(1.0 + 0.01 * (up - 1), 1.05)
    if down >= 2:
        return max(1.0 - 0.01 * (down - 1), 0.95)
    return 1.0


class ModifiedAverageForecaster:
    def __init__(self, elo_snapshots, track_length: int = 5,
                 absence_window: int = 2, min_records: int = 3,
                 field_home: float = FIELD_HOME, field_away: float = FIELD_AWAY):
        """elo_snapshots: EloTracker instance (already run over the
        warm-up season and kept running through the target season).

        min_records: a player is not forecastable until he has at least
        this many match records (thesis rule: players are excluded until
        sufficient data exists). This stops one-match wonders, typically
        promoted-club players with no prior PL history, from dominating
        early-season forecasts off a single big score."""
        self.elo = elo_snapshots
        self.m = track_length
        self.absence_window = absence_window
        self.min_records = min_records
        self.field_home = field_home
        self.field_away = field_away
        # per player code: list of dicts (season, gw, points, minutes,
        # team_name, opp_name) in chronological order
        self.history: dict[int, list[dict]] = defaultdict(list)
        # per team name: count of matches recorded (to align absence proxy)
        self.team_matches: dict[str, int] = defaultdict(int)

    # ---------------------------------------------------------------- history
    def ingest_gameweek(self, sd: SeasonData, gw: int):
        """Record realized results for a played gameweek (call AFTER
        forecasting/solving that gameweek, never before)."""
        id_to_name = sd.teams.set_index("id")["name"].to_dict()
        rows = sd.panel[sd.panel["gw"] == gw]
        for _, r in rows.iterrows():
            self.history[r.code].append(dict(
                season=sd.season, gw=int(gw),
                points=float(r.total_points), minutes=int(r.minutes),
                team_name=r.team_name,
                opp_name=id_to_name.get(r.opponent_id, None),
            ))
        for t in rows["team_name"].unique():
            n = (rows["team_name"] == t).any()
            if n:
                # count distinct fixtures for the team this gw
                k = rows[rows["team_name"] == t].groupby("opponent_id").ngroups
                self.team_matches[t] += k

    def ingest_prior_season(self, sd: SeasonData):
        for gw in sorted(sd.panel["gw"].unique()):
            self.ingest_gameweek(sd, gw)

    # ---------------------------------------------------------------- forecast
    def _tracking_average(self, code: int) -> float | None:
        recs = self.history.get(code, [])
        if not recs:
            return None
        recs = recs[-self.m:]
        total, n = 0.0, 0
        for r in recs:
            snap = self.elo.before(r["season"], r["gw"])
            te = snap.get(r["team_name"])
            oe = snap.get(r["opp_name"])
            if te is None or oe is None or te == 0:
                w = 1.0
            else:
                w = oe / te
            total += r["points"] * w
            n += 1
        return total / n if n else None

    def _available(self, code: int) -> bool:
        recs = self.history.get(code, [])
        if len(recs) < self.min_records:
            return False  # excluded until sufficient data (thesis rule)
        recent = recs[-self.absence_window:]
        return any(r["minutes"] > 0 for r in recent)

    def forecast_gameweek(self, sd: SeasonData, gw: int,
                          availability_override: dict[int, float] | None = None
                          ) -> pd.DataFrame:
        """Expected points per player (element) for one gameweek, using only
        information available before it. Returns element, code, name,
        position, team_id, price, xpts."""
        snap = self.elo.before(sd.season, gw)
        id_to_name = sd.teams.set_index("id")["name"].to_dict()
        fx = upcoming_fixtures(sd, gw)
        fixtures_by_team: dict[int, list] = defaultdict(list)
        for _, r in fx.iterrows():
            fixtures_by_team[r.team_id].append((r.opponent_id, r.was_home))

        out = []
        for _, pl in sd.players.iterrows():
            price = sd.prices.loc[pl.element].get(gw)
            if pd.isna(price):
                price = sd.prices.loc[pl.element].dropna().iloc[-1]
            fixtures = fixtures_by_team.get(pl.team_id, [])
            xp = 0.0
            if fixtures:
                ta = self._tracking_average(pl.code)
                if ta is not None and self._available(pl.code):
                    recs = self.history.get(pl.code, [])
                    streak = _streak_factor([r["points"] for r in recs])
                    te = snap.get(id_to_name.get(pl.team_id))
                    for opp_id, home in fixtures:
                        oe = snap.get(id_to_name.get(opp_id))
                        osf = (te / oe) if (te and oe) else 1.0
                        ff = self.field_home if home else self.field_away
                        xp += ta * osf * ff * streak
            if availability_override and pl.code in availability_override:
                xp *= availability_override[pl.code]
            out.append(dict(element=pl.element, code=pl.code, name=pl["name"],
                            position=pl.position, team_id=pl.team_id,
                            price=float(price), xpts=xp))
        return pd.DataFrame(out)

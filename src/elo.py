"""Elo ratings computed directly from fixture results.

The thesis sources Elo from ClubElo. For a self-contained, reproducible
backtest we compute our own ratings from match results instead, using a
standard football Elo update (Elo with a home-advantage offset and a
goal-difference multiplier, the same family of system ClubElo uses).
In live use you can swap this for the free ClubElo CSV API
(api.clubelo.com/YYYY-MM-DD); the forecaster only needs a
{team_name: rating} snapshot per gameweek.

Ratings are keyed by team NAME so they survive the season-to-season
re-numbering of team ids in the FPL API.
"""

from __future__ import annotations

import math

import pandas as pd

K = 20.0            # update speed
HOME_ADV = 65.0     # Elo points of home advantage
DEFAULT_RATING = 1500.0
PROMOTED_RATING = 1450.0  # entry rating for teams with no history


def _expected(home_r: float, away_r: float) -> float:
    return 1.0 / (1.0 + 10 ** (-(home_r + HOME_ADV - away_r) / 400.0))


def _gd_multiplier(gd: int) -> float:
    # standard damped goal-difference weighting
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11.0 + gd) / 8.0


class EloTracker:
    """Runs Elo through one or more seasons of fixtures in kickoff order and
    records a pre-gameweek snapshot of ratings for every (season, gw)."""

    def __init__(self):
        self.ratings: dict[str, float] = {}
        # (season, gw) -> {team_name: rating BEFORE that gw is played}
        self.snapshots: dict[tuple[str, int], dict[str, float]] = {}

    def _get(self, team: str) -> float:
        if team not in self.ratings:
            self.ratings[team] = PROMOTED_RATING if self.ratings else DEFAULT_RATING
        return self.ratings[team]

    def run_season(self, season: str, fixtures: pd.DataFrame, teams: pd.DataFrame):
        id_to_name = teams.set_index("id")["name"].to_dict()
        fx = fixtures.dropna(subset=["team_h_score"]).copy()
        fx = fx.sort_values(["gw", "kickoff_time"])

        # make sure every club this season has an entry before snapshotting
        for name in id_to_name.values():
            self._get(name)

        for gw in sorted(fx["gw"].unique()):
            self.snapshots[(season, int(gw))] = dict(self.ratings)
            for _, m in fx[fx["gw"] == gw].iterrows():
                h, a = id_to_name[m.team_h], id_to_name[m.team_a]
                hs, as_ = int(m.team_h_score), int(m.team_a_score)
                res = 1.0 if hs > as_ else (0.5 if hs == as_ else 0.0)
                exp = _expected(self._get(h), self._get(a))
                delta = K * _gd_multiplier(abs(hs - as_)) * (res - exp)
                self.ratings[h] += delta
                self.ratings[a] -= delta

        # snapshot after the final gw too (used as "before next season")
        last = int(fx["gw"].max())
        self.snapshots[(season, last + 1)] = dict(self.ratings)

    def before(self, season: str, gw: int) -> dict[str, float]:
        """Ratings snapshot before the given gameweek. Falls back to the most
        recent earlier snapshot (handles blank gameweeks)."""
        if (season, gw) in self.snapshots:
            return self.snapshots[(season, gw)]
        candidates = [g for (s, g) in self.snapshots if s == season and g < gw]
        if candidates:
            return self.snapshots[(season, max(candidates))]
        return dict(self.ratings)

"""Data layer.

Builds the per-player-per-match panel that every other module consumes.

Backtest mode reads the community-maintained historical FPL dataset
(vaastav/Fantasy-Premier-League), which is a faithful archive of the
official FPL API. Live mode would swap `load_season` for a call to the
FPL API bootstrap + element-summary endpoints; the panel schema is the
same, which is the point of this module.

Panel schema (one row per player per fixture actually scheduled):
    season, gw, element (season-local id), code (cross-season id),
    name, position (GK/DEF/MID/FWD), team_id, team_name,
    opponent_id, was_home, kickoff_time, minutes, total_points, value

This replaces the original repo's ad-hoc JSON snapshots and removes its
hardcoded '2020/21' season string.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import pandas as pd

POSITIONS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}

# FPL squad rules (2023-24 era; free-transfer bank cap rose to 5 from 2024-25,
# configurable in the optimiser).
SQUAD_RULES = dict(
    budget=1000,          # tenths of a million, as the FPL API stores prices
    squad={"GK": 2, "DEF": 5, "MID": 5, "FWD": 3},
    start_min={"GK": 1, "DEF": 3, "MID": 2, "FWD": 1},
    start_max={"GK": 1, "DEF": 5, "MID": 5, "FWD": 3},
    starters=11,
    max_per_club=3,
    transfer_penalty=4,
)


@dataclass
class SeasonData:
    season: str
    panel: pd.DataFrame          # per player per played/scheduled fixture
    fixtures: pd.DataFrame       # one row per fixture: gw, team_h, team_a, scores, kickoff
    teams: pd.DataFrame          # id, name
    players: pd.DataFrame        # element, code, name, position, team_id
    prices: pd.DataFrame = field(default=None)  # element x gw -> value (tenths of £m)


def load_season(data_dir: str, season: str) -> SeasonData:
    gw = pd.read_csv(os.path.join(data_dir, season, "merged_gw.csv"))
    fixtures = pd.read_csv(os.path.join(data_dir, season, "fixtures.csv"))
    teams = pd.read_csv(os.path.join(data_dir, season, "teams.csv"))[["id", "name"]]
    raw = pd.read_csv(os.path.join(data_dir, season, "players_raw.csv"))

    # element (season-local id) -> code (stable across seasons)
    code_map = raw.set_index("id")["code"]

    team_name = teams.set_index("id")["name"]

    panel = gw.rename(columns={"round": "gw_round"}).copy()
    panel["season"] = season
    panel["code"] = panel["element"].map(code_map)
    # 'team' in merged_gw is already the team NAME; recover the id for joins
    name_to_id = {v: k for k, v in team_name.items()}
    panel["team_id"] = panel["team"].map(name_to_id)
    panel = panel.rename(
        columns={
            "team": "team_name",
            "opponent_team": "opponent_id",
            "GW": "gw",
        }
    )
    keep = [
        "season", "gw", "element", "code", "name", "position",
        "team_id", "team_name", "opponent_id", "was_home",
        "kickoff_time", "minutes", "total_points", "value",
    ]
    panel = panel[keep].sort_values(["gw", "kickoff_time", "element"]).reset_index(drop=True)

    fixtures = fixtures.rename(columns={"event": "gw"})[
        ["gw", "kickoff_time", "team_h", "team_a", "team_h_score", "team_a_score", "finished"]
    ].dropna(subset=["gw"])
    fixtures["gw"] = fixtures["gw"].astype(int)

    players = (
        panel.sort_values("gw")
        .groupby("element")
        .agg(code=("code", "last"), name=("name", "last"),
             position=("position", "last"), team_id=("team_id", "last"))
        .reset_index()
    )

    # price known at each GW; forward-fill through blanks so a player always
    # has a price even when his team does not play
    prices = (
        panel.pivot_table(index="element", columns="gw", values="value", aggfunc="last")
        .ffill(axis=1)
        .bfill(axis=1)
    )

    return SeasonData(season=season, panel=panel, fixtures=fixtures,
                      teams=teams, players=players, prices=prices)


def upcoming_fixtures(sd: SeasonData, gw: int) -> pd.DataFrame:
    """Fixtures scheduled for a given gameweek (team ids, home/away)."""
    fx = sd.fixtures[sd.fixtures["gw"] == gw]
    rows = []
    for _, r in fx.iterrows():
        rows.append(dict(team_id=r.team_h, opponent_id=r.team_a, was_home=True))
        rows.append(dict(team_id=r.team_a, opponent_id=r.team_h, was_home=False))
    return pd.DataFrame(rows)

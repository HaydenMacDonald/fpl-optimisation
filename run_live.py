"""Live weekly recommendation for your actual FPL team.

Examples
--------
# your public entry id (the number in your FPL points-page URL):
pipenv run live --entry 1234567

# or describe your team yourself:
pipenv run live --squad-file my_team.json

# from scratch before GW1 (prints a full initial squad):
pipenv run live --wildcard

my_team.json format (names are matched case-insensitively against FPL
web names and full names; purchases are optional, in millions):
{
  "squad": ["Salah", "Haaland", "..."],        # 15 names or element ids
  "bank": 2.5,
  "free_transfers": 2,
  "purchases": {"Salah": 12.5}
}

Elo comes from the free ClubElo API by default (--elo internal falls back
to Elo computed from this season's results, seeded by the prior season in
data/ if you have run fetch_data.sh for it).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

from src.data import load_season, SQUAD_RULES
from src.elo import EloTracker
from src.forecast import ModifiedAverageForecaster
from src.optimiser import RollingHorizonOptimiser
from src.live import (FPLClient, build_live_season, availability_from_bootstrap,
                      next_gameweek, gw_deadline_dates, ClubEloProvider,
                      load_entry_state)


def resolve_squad(entries: list, players: pd.DataFrame) -> list[int]:
    """Names or ids -> element ids."""
    by_id = set(players["element"])
    lname = {n.lower(): e for n, e in zip(players["name"], players["element"])}
    lsurname = {}
    for n, e in zip(players["name"], players["element"]):
        lsurname.setdefault(n.split()[-1].lower(), []).append(e)
    out = []
    for item in entries:
        if isinstance(item, int) or (isinstance(item, str) and item.isdigit()):
            e = int(item)
            if e not in by_id:
                sys.exit(f"unknown element id {e}")
            out.append(e)
            continue
        key = str(item).lower()
        if key in lname:
            out.append(lname[key])
        elif key in lsurname and len(lsurname[key]) == 1:
            out.append(lsurname[key][0])
        else:
            matches = [n for n in lname if key in n]
            if len(matches) == 1:
                out.append(lname[matches[0]])
            else:
                sys.exit(f"could not uniquely resolve player '{item}' "
                         f"(candidates: {matches[:5]})")
    if len(out) != 15:
        sys.exit(f"squad must have 15 players, got {len(out)}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entry", type=int, help="your public FPL entry id")
    ap.add_argument("--squad-file", help="JSON file describing your team")
    ap.add_argument("--wildcard", action="store_true",
                    help="ignore current squad; pick a full squad from scratch "
                         "(also what you want for GW1 or a wildcard week)")
    ap.add_argument("--gw", type=int, help="gameweek to plan for (default: next)")
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--track", type=int, default=5)
    ap.add_argument("--penalty", type=float, default=8.0)
    ap.add_argument("--bank-cap", type=int, default=5,
                    help="free-transfer bank cap (5 under current rules)")
    ap.add_argument("--free-transfers", type=int,
                    help="override the estimated free transfer count")
    ap.add_argument("--elo", choices=["clubelo", "internal"], default="clubelo")
    ap.add_argument("--prior-season", default=None,
                    help="season folder under data/ to seed early-season "
                         "forecasts, e.g. 2024-25 (run fetch_data.sh first)")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--season-label", default="live")
    a = ap.parse_args()

    if not (a.entry or a.squad_file or a.wildcard):
        ap.error("provide --entry, --squad-file, or --wildcard")

    client = FPLClient(a.cache_dir)
    print("fetching bootstrap + fixtures ...")
    bootstrap = client.bootstrap()
    fixtures = client.fixtures()
    gw = a.gw or next_gameweek(bootstrap)
    print(f"planning for GW{gw}")

    ids = [e["id"] for e in bootstrap["elements"]]
    print(f"fetching {len(ids)} player histories (cached per day) ...")
    summaries = client.element_summaries(ids)
    sd = build_live_season(bootstrap, fixtures, summaries, a.season_label)

    # ---- prior season seed (recommended before ~GW6) ----------------------
    prior = None
    if a.prior_season and os.path.isdir(os.path.join("data", a.prior_season)):
        prior = load_season("data", a.prior_season)
    elif gw <= 6:
        print("note: early season and no --prior-season given; forecasts for "
              "players with fewer than --track matches will be thin")

    # ---- Elo ---------------------------------------------------------------
    fallback = EloTracker()
    if prior is not None:
        fallback.run_season(prior.season, prior.fixtures, prior.teams)
    fallback.run_season(a.season_label, sd.fixtures, sd.teams)
    if a.elo == "clubelo":
        elo = ClubEloProvider(gw_deadline_dates(bootstrap),
                              sd.teams["name"].tolist(), a.season_label,
                              cache_dir=a.cache_dir, fallback=fallback)
    else:
        elo = fallback

    # ---- forecaster --------------------------------------------------------
    fc = ModifiedAverageForecaster(elo, track_length=a.track)
    if prior is not None:
        fc.ingest_prior_season(prior)
    played = sorted(sd.panel["gw"].unique()) if not sd.panel.empty else []
    for g in played:
        if g < gw:
            fc.ingest_gameweek(sd, g)

    avail = availability_from_bootstrap(bootstrap)
    horizon_gws = list(range(gw, gw + a.horizon))
    xp_by_week = [fc.forecast_gameweek(sd, g, availability_override=avail)
                  for g in horizon_gws]

    opt = RollingHorizonOptimiser(bank_cap=a.bank_cap, planning_penalty=a.penalty)
    names = sd.players.set_index("element")["name"].to_dict()
    price0 = xp_by_week[0].set_index("element")["price"].to_dict()

    def show_xi(d):
        xp0 = xp_by_week[0].set_index("element")["xpts"]
        print("\nStarting XI (C = captain, V = vice):")
        starters = sorted(d["starters"],
                          key=lambda e: -xp0.get(e, 0))
        for e in starters:
            tag = " (C)" if e == d["captain"] else (" (V)" if e == d["vice"] else "")
            print(f"  {names[e]:<28} {xp0.get(e, 0):5.2f} xPts{tag}")
        print("Bench (in priority order):")
        bench_gk = [e for e in d["squad"] if e not in d["starters"]
                    and e not in [b for b in d["bench_order"] if b]]
        for e in [b for b in d["bench_order"] if b] + bench_gk:
            print(f"  {names[e]:<28} {xp0.get(e, 0):5.2f} xPts")

    # ---- from scratch ------------------------------------------------------
    if a.wildcard or (not a.entry and not a.squad_file):
        d = opt.select_initial_squad(xp_by_week[0])
        print(f"\n== Recommended squad from scratch (GW{gw}) ==")
        show_xi(d)
        print(f"\nBank remaining: {d['bank'] / 10:.1f}m")
        return

    # ---- your current team -------------------------------------------------
    purchases: dict[int, int] = {}
    if a.entry:
        state = load_entry_state(client, a.entry, bootstrap, a.bank_cap)
        squad, bank = state["squad"], state["bank"]
        ft = a.free_transfers or state["free_transfers"]
        print(f"entry {a.entry}: squad loaded as of GW{state['as_of_gw']}, "
              f"bank {bank / 10:.1f}m, free transfers ~{ft}"
              + ("" if a.free_transfers else " (estimated; override with --free-transfers)"))
        print("note: purchase prices are not public, assuming sell = current "
              "price; add a purchases file via --squad-file for exact sells")
    else:
        with open(a.squad_file) as f:
            spec = json.load(f)
        squad = resolve_squad(spec["squad"], sd.players)
        bank = float(spec.get("bank", 0)) * 10
        ft = a.free_transfers or int(spec.get("free_transfers", 1))
        purchases = {}
        if spec.get("purchases"):
            lookup = {names[e].lower(): e for e in squad}
            for nm, paid in spec["purchases"].items():
                cand = [e for n, e in lookup.items() if nm.lower() in n]
                if len(cand) == 1:
                    purchases[cand[0]] = int(round(float(paid) * 10))
                else:
                    print(f"  warning: purchase price for '{nm}' not matched "
                          f"to a unique squad member, ignoring")

    # make sure every squad member appears in every week's forecast frame
    for wk in xp_by_week:
        missing = set(squad) - set(wk["element"])
        if missing:
            sys.exit(f"squad members missing from forecast frame: {missing}")

    if not purchases:
        purchases = {e: int(price0[e]) for e in squad}

    d = opt.solve_window(xp_by_week, squad, purchases, bank, ft)

    print(f"\n== Recommendation for GW{gw} "
          f"(horizon {a.horizon}, planning penalty {a.penalty:g}) ==")
    if d["transfers_in"]:
        print("Transfers:")
        for e_out, e_in in zip(d["transfers_out"], d["transfers_in"]):
            print(f"  OUT {names[e_out]:<26} ->  IN {names[e_in]}")
        if d["penalised"]:
            print(f"  ({d['penalised']} transfer(s) beyond your free ones: "
                  f"-{4 * d['penalised']} points)")
    else:
        print("Transfers: none (hold)")
    show_xi(d)
    print(f"\nBank after transfers: {d['bank'] / 10:.1f}m | "
          f"free transfers next week: ~{d['free_transfers_next']}")


if __name__ == "__main__":
    main()

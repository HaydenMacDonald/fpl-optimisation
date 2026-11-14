"""Season replay backtest.

For each gameweek: forecast with only pre-gameweek information, solve the
rolling-horizon window, lock in week-one decisions, then score them against
realized points with FPL's auto-substitution and captaincy rules:

  * captain doubled; if the captain plays 0 minutes the vice is doubled
  * starters with 0 minutes are replaced by bench players in priority
    order where the resulting formation stays legal (GK only by bench GK)
  * transfer penalties subtracted (4 per transfer beyond the free ones)

Purchase prices are tracked per player so the FPL sell-price rule applies
when players are later sold.
"""

from __future__ import annotations

import pandas as pd

from .data import SeasonData, SQUAD_RULES
from .forecast import ModifiedAverageForecaster
from .optimiser import RollingHorizonOptimiser


def _realized(sd: SeasonData, gw: int) -> pd.DataFrame:
    rows = sd.panel[sd.panel["gw"] == gw]
    return rows.groupby("element").agg(points=("total_points", "sum"),
                                       minutes=("minutes", "sum"))


def _autosub_score(decision: dict, realized: pd.DataFrame,
                   positions: dict[int, str], rules=SQUAD_RULES) -> tuple[int, dict]:
    def pts(e):  # players with no row (blank) score 0
        return int(realized["points"].get(e, 0))

    def mins(e):
        return int(realized["minutes"].get(e, 0))

    starters = list(decision["starters"])
    bench_outfield = [e for e in decision["bench_order"] if e is not None]
    bench_gk = [e for e in decision["squad"]
                if e not in starters and e not in bench_outfield
                and positions[e] == "GK"]

    # auto-subs
    final = list(starters)
    for out_e in [e for e in starters if mins(e) == 0]:
        if positions[out_e] == "GK":
            cands = [b for b in bench_gk if mins(b) > 0]
        else:
            cands = [b for b in bench_outfield if b not in final and mins(b) > 0]
        for cand in cands:
            trial = [e for e in final if e != out_e] + [cand]
            counts = {p: sum(1 for e in trial if positions[e] == p)
                      for p in ("GK", "DEF", "MID", "FWD")}
            ok = all(counts[p] >= rules["start_min"][p] for p in counts) and \
                 all(counts[p] <= rules["start_max"][p] for p in counts)
            if ok:
                final = trial
                break

    total = sum(pts(e) for e in final)
    cap, vice = decision["captain"], decision["vice"]
    if mins(cap) > 0:
        total += pts(cap)
        armband = cap
    elif mins(vice) > 0 and vice in final:
        total += pts(vice)
        armband = vice
    else:
        armband = None
    total -= rules["transfer_penalty"] * decision.get("penalised", 0)
    return total, dict(final_xi=final, armband=armband)


def run_backtest(prior: SeasonData, target: SeasonData, elo_tracker,
                 track_length: int = 5, horizon: int = 2,
                 bank_cap: int = 2, pool_per_position: int = 28,
                 planning_penalty: float | None = None,
                 verbose: bool = True) -> pd.DataFrame:
    fc = ModifiedAverageForecaster(elo_tracker, track_length=track_length)
    fc.ingest_prior_season(prior)
    opt = RollingHorizonOptimiser(bank_cap=bank_cap,
                                  pool_per_position=pool_per_position,
                                  planning_penalty=planning_penalty)

    gws = sorted(target.panel["gw"].unique())
    positions = target.players.set_index("element")["position"].to_dict()
    log = []
    squad_state = None
    purchase: dict[int, int] = {}

    for gw in gws:
        window = list(range(gw, min(gw + horizon, gws[-1] + 1)))
        xp_by_week = [fc.forecast_gameweek(target, w) for w in window]

        if squad_state is None:
            d = opt.select_initial_squad(xp_by_week[0])
            d["penalised"] = 0
            for e in d["squad"]:
                purchase[e] = int(xp_by_week[0].set_index("element")["price"][e])
            bank, free = d["bank"], 1
        else:
            d = opt.solve_window(xp_by_week, squad_state["squad"], purchase,
                                 squad_state["bank"], squad_state["free"])
            price0 = xp_by_week[0].set_index("element")["price"]
            for e in d["transfers_in"]:
                purchase[e] = int(price0[e])
            for e in d["transfers_out"]:
                purchase.pop(e, None)
            bank, free = d["bank"], d["free_transfers_next"]

        realized = _realized(target, gw)
        score, meta = _autosub_score(d, realized, positions)
        squad_state = dict(squad=d["squad"], bank=bank, free=free)
        n_tr = len(d.get("transfers_in", []))
        log.append(dict(gw=gw, points=score, transfers=n_tr,
                        penalised=d.get("penalised", 0),
                        captain=d["captain"], bank=round(bank / 10, 1)))
        if verbose:
            cap_name = target.players.set_index("element")["name"].get(d["captain"], "?")
            print(f"GW{gw:>2}: {score:>3} pts | transfers {n_tr} "
                  f"(hits {d.get('penalised', 0)}) | C: {cap_name} | bank {bank/10:.1f}")

        fc.ingest_gameweek(target, gw)  # results become history only afterwards

    return pd.DataFrame(log)

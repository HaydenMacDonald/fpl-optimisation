"""Squad selection and rolling-horizon transfer optimisation (thesis Ch. 4-5,
chips excluded by design; see README).

Fixes relative to the original repo:
  * multi-week planning actually works (window of H gameweeks, week 1 locked,
    window rolled forward: the thesis rolling-horizon heuristic)
  * budget flows between weeks (thesis constraints 4.33-4.36)
  * free-transfer banking with a cap (thesis 4.40-4.44, no-chip case),
    penalty per extra transfer = 4 points everywhere (repo used 12 in one
    path and 4 in another)
  * vice-captain (epsilon weight) and ordered bench priorities
    (sigma_1 > sigma_2 > sigma_3 weights) instead of a flat 0.2 bench factor
  * FPL sell-price rule: sell = purchase + floor((now - purchase)/2),
    in 0.1m units

Solver: PuLP + CBC (open source). A candidate pool keeps the MIP small:
top-N by forecast per position over the window, plus the incumbent squad.
"""

from __future__ import annotations

import pulp
import pandas as pd

from .data import SQUAD_RULES

EPS_VICE = 0.1
SIGMA_BENCH = [0.01, 0.001, 0.0001]  # ordered outfield bench weights
POS_ORDER = ["GK", "DEF", "MID", "FWD"]


def sell_price(purchase: int, now: int) -> int:
    """FPL rule, prices in tenths of a million."""
    if now <= purchase:
        return now
    return purchase + (now - purchase) // 2


def _candidate_pool(xp_by_week: list[pd.DataFrame], incumbent: set[int],
                    per_position: int = 28) -> list[int]:
    total = xp_by_week[0][["element", "position"]].copy()
    total["xp"] = sum(df.set_index("element")["xpts"].reindex(total["element"]).values
                      for df in xp_by_week)
    pool: set[int] = set(incumbent)
    for pos in POS_ORDER:
        top = total[total["position"] == pos].nlargest(per_position, "xp")["element"]
        pool.update(top.tolist())
    return sorted(pool)


class RollingHorizonOptimiser:
    def __init__(self, rules: dict = SQUAD_RULES, bank_cap: int = 2,
                 pool_per_position: int = 28, planning_penalty: float | None = None,
                 msg: bool = False):
        self.rules = rules
        self.bank_cap = bank_cap
        self.pool_per_position = pool_per_position
        # Internal penalty used while OPTIMISING. The thesis (Sec 6.2) found
        # that raising this above the real 4-point rule suppresses transfer
        # churn caused by forecast noise. Realized scoring always charges the
        # real 4 points; this only shapes decisions.
        self.planning_penalty = planning_penalty if planning_penalty is not None \
            else rules["transfer_penalty"]
        self.msg = msg

    # ------------------------------------------------------------ initial squad
    def select_initial_squad(self, xp: pd.DataFrame) -> dict:
        """GW1 squad from scratch. Returns dict with squad elements,
        starters, captain, vice, bench order, leftover budget."""
        r = self.rules
        df = xp.reset_index(drop=True)
        n = len(df)
        prob = pulp.LpProblem("initial_squad", pulp.LpMaximize)
        x = [pulp.LpVariable(f"x{i}", cat="Binary") for i in range(n)]
        y = [pulp.LpVariable(f"y{i}", cat="Binary") for i in range(n)]
        f = [pulp.LpVariable(f"f{i}", cat="Binary") for i in range(n)]
        h = [pulp.LpVariable(f"h{i}", cat="Binary") for i in range(n)]
        g = [[pulp.LpVariable(f"g{i}_{l}", cat="Binary") for l in range(3)]
             for i in range(n)]

        pts = df["xpts"].tolist()
        prob += pulp.lpSum(
            pts[i] * (y[i] + f[i] + EPS_VICE * h[i]
                      + pulp.lpSum(SIGMA_BENCH[l] * g[i][l] for l in range(3)))
            for i in range(n))

        prob += pulp.lpSum(df["price"][i] * x[i] for i in range(n)) <= r["budget"]
        for pos, k in r["squad"].items():
            prob += pulp.lpSum(x[i] for i in range(n) if df["position"][i] == pos) == k
        for club in df["team_id"].unique():
            prob += pulp.lpSum(x[i] for i in range(n) if df["team_id"][i] == club) <= r["max_per_club"]
        prob += pulp.lpSum(y) == r["starters"]
        for pos in POS_ORDER:
            idx = [i for i in range(n) if df["position"][i] == pos]
            prob += pulp.lpSum(y[i] for i in idx) >= r["start_min"][pos]
            prob += pulp.lpSum(y[i] for i in idx) <= r["start_max"][pos]
        prob += pulp.lpSum(f) == 1
        prob += pulp.lpSum(h) == 1
        for i in range(n):
            prob += y[i] <= x[i]
            prob += f[i] + h[i] <= y[i]
            # bench priorities: outfield non-starters only
            if df["position"][i] != "GK":
                prob += y[i] + pulp.lpSum(g[i]) <= x[i]
            else:
                for l in range(3):
                    prob += g[i][l] == 0
        for l in range(3):
            prob += pulp.lpSum(g[i][l] for i in range(n)) <= 1

        prob.solve(pulp.PULP_CBC_CMD(msg=self.msg))
        assert pulp.LpStatus[prob.status] == "Optimal", pulp.LpStatus[prob.status]

        squad = [df["element"][i] for i in range(n) if x[i].value() > 0.5]
        starters = [df["element"][i] for i in range(n) if y[i].value() > 0.5]
        captain = next(df["element"][i] for i in range(n) if f[i].value() > 0.5)
        vice = next(df["element"][i] for i in range(n) if h[i].value() > 0.5)
        bench_order = []
        for l in range(3):
            for i in range(n):
                if g[i][l].value() and g[i][l].value() > 0.5:
                    bench_order.append(df["element"][i])
        spend = sum(df.set_index("element")["price"][e] for e in squad)
        return dict(squad=squad, starters=starters, captain=captain, vice=vice,
                    bench_order=bench_order, bank=r["budget"] - spend)

    # --------------------------------------------------------- rolling window
    def solve_window(self, xp_by_week: list[pd.DataFrame],
                     current_squad: list[int],
                     purchase_prices: dict[int, int],
                     bank: float, free_transfers: int) -> dict:
        """Optimise a window of H gameweeks; only week 1 decisions are meant
        to be implemented. xp_by_week[w] must contain every current squad
        member (price = current price)."""
        r = self.rules
        H = len(xp_by_week)
        pool = _candidate_pool(xp_by_week, set(current_squad), self.pool_per_position)
        base = xp_by_week[0].set_index("element")
        pos = base["position"].to_dict()
        club = base["team_id"].to_dict()
        buy = base["price"].to_dict()
        sell = {e: sell_price(purchase_prices.get(e, int(buy[e])), int(buy[e]))
                for e in pool}
        xps = [wk.set_index("element")["xpts"].to_dict() for wk in xp_by_week]

        P = pool
        prob = pulp.LpProblem("window", pulp.LpMaximize)
        V = lambda nm: pulp.LpVariable(nm, cat="Binary")
        x = {(e, w): V(f"x_{e}_{w}") for e in P for w in range(H)}
        y = {(e, w): V(f"y_{e}_{w}") for e in P for w in range(H)}
        f = {(e, w): V(f"f_{e}_{w}") for e in P for w in range(H)}
        h = {(e, w): V(f"h_{e}_{w}") for e in P for w in range(H)}
        g = {(e, w, l): V(f"g_{e}_{w}_{l}") for e in P for w in range(H) for l in range(3)}
        tin = {(e, w): V(f"in_{e}_{w}") for e in P for w in range(H)}
        tout = {(e, w): V(f"out_{e}_{w}") for e in P for w in range(H)}
        q = {w: pulp.LpVariable(f"q_{w}", lowBound=1, upBound=self.bank_cap,
                                cat="Integer") for w in range(H + 1)}
        alpha = {w: pulp.LpVariable(f"a_{w}", lowBound=0, cat="Integer")
                 for w in range(H)}
        v = {w: pulp.LpVariable(f"v_{w}", lowBound=0) for w in range(H)}

        prob += pulp.lpSum(
            xps[w].get(e, 0.0) * (y[e, w] + f[e, w] + EPS_VICE * h[e, w]
                                  + pulp.lpSum(SIGMA_BENCH[l] * g[e, w, l] for l in range(3)))
            for e in P for w in range(H)
        ) - self.planning_penalty * pulp.lpSum(alpha[w] for w in range(H))

        incumbent = {e: (1 if e in current_squad else 0) for e in P}
        for w in range(H):
            # continuity: squad_w = squad_{w-1} + in - out  (thesis 4.35)
            for e in P:
                prev = incumbent[e] if w == 0 else x[e, w - 1]
                prob += prev + tin[e, w] - tout[e, w] == x[e, w]
                prob += tin[e, w] + tout[e, w] <= 1        # thesis 4.36
                prob += y[e, w] <= x[e, w]
                prob += f[e, w] + h[e, w] <= y[e, w]
                if pos[e] != "GK":
                    prob += y[e, w] + pulp.lpSum(g[e, w, l] for l in range(3)) <= x[e, w]
                else:
                    for l in range(3):
                        prob += g[e, w, l] == 0
            # composition
            for p_, k in r["squad"].items():
                prob += pulp.lpSum(x[e, w] for e in P if pos[e] == p_) == k
            for c in set(club.values()):
                prob += pulp.lpSum(x[e, w] for e in P if club[e] == c) <= r["max_per_club"]
            prob += pulp.lpSum(y[e, w] for e in P) == r["starters"]
            for p_ in POS_ORDER:
                idx = [e for e in P if pos[e] == p_]
                prob += pulp.lpSum(y[e, w] for e in idx) >= r["start_min"][p_]
                prob += pulp.lpSum(y[e, w] for e in idx) <= r["start_max"][p_]
            prob += pulp.lpSum(f[e, w] for e in P) == 1
            prob += pulp.lpSum(h[e, w] for e in P) == 1
            for l in range(3):
                prob += pulp.lpSum(g[e, w, l] for e in P) <= 1
            # budget flow (thesis 4.33-4.34); prices held at window start
            inflow = pulp.lpSum(sell[e] * tout[e, w] for e in P)
            outflow = pulp.lpSum(buy[e] * tin[e, w] for e in P)
            prev_v = bank if w == 0 else v[w - 1]
            prob += v[w] == prev_v + inflow - outflow
            # free-transfer banking (thesis 4.40-4.44, chips off)
            transfers = pulp.lpSum(tin[e, w] for e in P)
            qw = free_transfers if w == 0 else q[w]
            prob += alpha[w] >= transfers - qw
            prob += q[w + 1] <= qw - transfers + alpha[w] + 1
            prob += q[w + 1] <= self.bank_cap

        prob.solve(pulp.PULP_CBC_CMD(msg=self.msg))
        status = pulp.LpStatus[prob.status]
        assert status == "Optimal", status

        w = 0  # implement only the first week
        def on(var):
            return var.value() is not None and var.value() > 0.5
        squad = [e for e in P if on(x[e, w])]
        res = dict(
            squad=squad,
            starters=[e for e in P if on(y[e, w])],
            captain=next(e for e in P if on(f[e, w])),
            vice=next(e for e in P if on(h[e, w])),
            bench_order=[next((e for e in P if on(g[e, w, l])), None) for l in range(3)],
            transfers_in=[e for e in P if on(tin[e, w])],
            transfers_out=[e for e in P if on(tout[e, w])],
            penalised=int(round(alpha[w].value() or 0)),
            bank=v[w].value(),
        )
        used = len(res["transfers_in"])
        res["free_transfers_next"] = max(1, min(self.bank_cap,
                                                free_transfers - used + res["penalised"] + 1))
        return res

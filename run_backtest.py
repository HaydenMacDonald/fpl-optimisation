"""Backtest the Modified Average forecast + rolling-horizon optimiser.

Usage: python run_backtest.py [--horizon 2] [--track 5] [--pool 28]
"""
import argparse, time
import pandas as pd
from src.data import load_season
from src.elo import EloTracker
from src.backtest import run_backtest

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--prior", default="2022-23")
    ap.add_argument("--target", default="2023-24")
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--track", type=int, default=5)
    ap.add_argument("--pool", type=int, default=28)
    ap.add_argument("--bank-cap", type=int, default=2)
    ap.add_argument("--penalty", type=float, default=8.0,
                    help="internal planning penalty per extra transfer; real scoring always charges 4")
    a = ap.parse_args()

    prior = load_season(a.data, a.prior)
    target = load_season(a.data, a.target)

    elo = EloTracker()
    elo.run_season(a.prior, prior.fixtures, prior.teams)
    elo.run_season(a.target, target.fixtures, target.teams)  # snapshots are pre-GW, so no leakage

    t0 = time.time()
    log = run_backtest(prior, target, elo, track_length=a.track,
                       horizon=a.horizon, bank_cap=a.bank_cap,
                       pool_per_position=a.pool, planning_penalty=a.penalty)
    dt = time.time() - t0
    print("\n==== Summary ====")
    print(f"Total points : {log['points'].sum()}")
    print(f"Mean per GW  : {log['points'].mean():.2f}")
    print(f"Std per GW   : {log['points'].std():.2f}")
    print(f"Transfers    : {log['transfers'].sum()} (hits: {log['penalised'].sum()})")
    print(f"Wall time    : {dt:.0f}s for {len(log)} gameweeks")
    log.to_csv("results/backtest_log.csv", index=False)

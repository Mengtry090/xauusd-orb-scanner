"""Multi-Session Opening Range Breakout (ORB) Backtest for XAUUSD (5-Minute).

Tests a unified non-repainting 3-session ORB strategy (Mon-Fri) with
$0.25/oz ($25/standard lot) round-trip spread + commission, 1% equity risk
per trade, SL = 1.25x ATR(14), TP = 2.50x ATR(14), and 20:55 UTC daily close:
1. Asian Session  : ORB 00:00-00:30 UTC -> Trade 00:30-06:30 UTC (max 2/day)
2. London Session : ORB 07:00-07:30 UTC -> Trade 07:30-13:00 UTC (max 2/day)
3. NY Session     : ORB 13:30-14:00 UTC -> Trade 14:00-20:30 UTC (max 2/day)
4. Hard Flat      : Force-close any open trade at 20:55 UTC before rollover.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from backtest_xauusd import (
    COMMISSION_RT_PER_OZ,
    CONTRACT_SIZE,
    HALF_SPREAD,
    INITIAL_EQUITY,
    IN_SAMPLE_RATIO,
    MIN_LOT_STEP,
    RISK_PER_TRADE,
    SPREAD_PER_OZ,
    compute_indicators,
    load_market_data,
)

SL_ATR_MULT = 1.25
TP_ATR_MULT = 2.50
MAX_TRADES_PER_SESSION = 2
HARD_FLAT_MINUTES = 20 * 60 + 55  # 20:55 UTC

SESSIONS = (
    ("Asian", 0 * 60, 0 * 60 + 30, 0 * 60 + 30, 6 * 60 + 30),
    ("London", 7 * 60, 7 * 60 + 30, 7 * 60 + 30, 13 * 60),
    ("NY", 13 * 60 + 30, 14 * 60, 14 * 60, 20 * 60 + 30),
)


@dataclass
class ORBTrade:
    """Completed Multi-Session ORB trade record."""

    session: str
    direction: int
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    lots: float
    net_pnl: float
    exit_reason: str


def _calc_lots(equity: float, sl_dist: float) -> float:
    """Compute position size in 0.01-lot increments risking 1% equity."""
    if sl_dist <= 0.0 or equity <= 0.0:
        return 0.0
    raw = (equity * RISK_PER_TRADE) / (sl_dist * CONTRACT_SIZE)
    lots = math.floor(raw / MIN_LOT_STEP) * MIN_LOT_STEP
    return round(lots, 2)


def _net_pnl(direction: int, entry_px: float, exit_px: float, lots: float) -> float:
    """Compute net USD PnL after $0.10/oz RT commission (spread embedded in prices)."""
    oz = lots * CONTRACT_SIZE
    return direction * (exit_px - entry_px) * oz - COMMISSION_RT_PER_OZ * oz


def build_session_ranges(df: pd.DataFrame) -> pd.DataFrame:
    """Attach per-date ORB high/low for Asian, London, and NY sessions."""
    out = df.copy()
    mins = out.index.hour * 60 + out.index.minute
    dates = out.index.date
    out["mins"] = mins
    out["is_weekday"] = out.index.day_of_week < 5

    date_series = pd.Series(dates, index=out.index)
    for name, or_start, or_end, _, _ in SESSIONS:
        mask = (mins >= or_start) & (mins < or_end)
        grouped = out[mask].groupby(out.index[mask].date).agg(
            or_high=("High", "max"),
            or_low=("Low", "min"),
            or_cnt=("Close", "count"),
        )
        grouped = grouped[grouped["or_cnt"] >= 4]
        out[f"{name}_or_high"] = date_series.map(grouped["or_high"]).to_numpy()
        out[f"{name}_or_low"] = date_series.map(grouped["or_low"]).to_numpy()

    return out


def run_multisession_orb(
    df_slice: pd.DataFrame,
    initial_equity: float = INITIAL_EQUITY,
) -> tuple[list[ORBTrade], np.ndarray]:
    """Run non-repainting Multi-Session ORB backtest on an M5 slice."""
    n = len(df_slice)
    if n < 2:
        return [], np.array([initial_equity], dtype=float)

    times = df_slice.index
    dates = times.date
    mins = df_slice["mins"].to_numpy()
    is_wk = df_slice["is_weekday"].to_numpy()
    opens = df_slice["Open"].to_numpy()
    highs = df_slice["High"].to_numpy()
    lows = df_slice["Low"].to_numpy()
    closes = df_slice["Close"].to_numpy()
    atr14 = df_slice["atr14"].to_numpy()

    or_highs = {name: df_slice[f"{name}_or_high"].to_numpy() for name, *_ in SESSIONS}
    or_lows = {name: df_slice[f"{name}_or_low"].to_numpy() for name, *_ in SESSIONS}

    equity = initial_equity
    eq_curve = np.empty(n, dtype=float)
    trades: list[ORBTrade] = []
    pos: Optional[dict] = None

    current_day = None
    sess_counts = {name: 0 for name, *_ in SESSIONS}

    for k in range(n):
        if dates[k] != current_day:
            current_day = dates[k]
            sess_counts = {name: 0 for name, *_ in SESSIONS}

        # 1. Manage open trade on bar k
        if pos is not None:
            ex_open = opens[k] - pos["dir"] * HALF_SPREAD
            ex_high = highs[k] - pos["dir"] * HALF_SPREAD
            ex_low = lows[k] - pos["dir"] * HALF_SPREAD

            exit_px = None
            reason = ""
            if mins[k] >= HARD_FLAT_MINUTES or dates[k] > pos["entry_date"]:
                exit_px, reason = ex_open, "HARD_FLAT_2055"
            elif (ex_low <= pos["sl"]) if pos["dir"] == 1 else (ex_high >= pos["sl"]):
                exit_px, reason = pos["sl"], "SL"
            elif (ex_high >= pos["tp"]) if pos["dir"] == 1 else (ex_low <= pos["tp"]):
                exit_px, reason = pos["tp"], "TP"

            if exit_px is not None:
                pnl = _net_pnl(pos["dir"], pos["entry_px"], exit_px, pos["lots"])
                equity += pnl
                trades.append(
                    ORBTrade(
                        session=pos["session"],
                        direction=pos["dir"],
                        entry_time=pos["entry_time"],
                        exit_time=times[k],
                        entry_price=pos["entry_px"],
                        exit_price=exit_px,
                        lots=pos["lots"],
                        net_pnl=pnl,
                        exit_reason=reason,
                    )
                )
                pos = None

        # 2. Evaluate ORB entry on bar k close -> execute on bar k+1 open
        if pos is None and k + 1 < n and bool(is_wk[k + 1]):
            next_min = mins[k + 1]
            next_day = dates[k + 1]
            atr_k = atr14[k]
            if np.isfinite(atr_k) and atr_k > 0.0:
                for name, _, _, tr_start, tr_end in SESSIONS:
                    if not (tr_start <= next_min < tr_end):
                        continue
                    used = sess_counts[name] if next_day == current_day else 0
                    if used >= MAX_TRADES_PER_SESSION:
                        break
                    orh = or_highs[name][k]
                    orl = or_lows[name][k]
                    if not (np.isfinite(orh) and np.isfinite(orl) and orh > orl):
                        break

                    direction = 1 if closes[k] > orh else (-1 if closes[k] < orl else 0)
                    if direction != 0:
                        sl_dist = SL_ATR_MULT * atr_k
                        lots = _calc_lots(equity, sl_dist)
                        if lots >= MIN_LOT_STEP:
                            entry_px = opens[k + 1] + direction * HALF_SPREAD
                            pos = {
                                "session": name,
                                "dir": direction,
                                "entry_time": times[k + 1],
                                "entry_date": next_day,
                                "entry_px": entry_px,
                                "sl": entry_px - direction * sl_dist,
                                "tp": entry_px + direction * (TP_ATR_MULT * atr_k),
                                "lots": lots,
                            }
                            if next_day == current_day:
                                sess_counts[name] += 1
                            else:
                                current_day = next_day
                                sess_counts = {n_: 0 for n_, *_ in SESSIONS}
                                sess_counts[name] = 1
                    break

        if k == n - 1 and pos is not None:
            ex_px = closes[k] - pos["dir"] * HALF_SPREAD
            pnl = _net_pnl(pos["dir"], pos["entry_px"], ex_px, pos["lots"])
            equity += pnl
            trades.append(
                ORBTrade(
                    session=pos["session"],
                    direction=pos["dir"],
                    entry_time=pos["entry_time"],
                    exit_time=times[k],
                    entry_price=pos["entry_px"],
                    exit_price=ex_px,
                    lots=pos["lots"],
                    net_pnl=pnl,
                    exit_reason="END_OF_SAMPLE",
                )
            )
            pos = None

        if pos is not None:
            mtm = closes[k] - pos["dir"] * HALF_SPREAD
            eq_curve[k] = equity + _net_pnl(pos["dir"], pos["entry_px"], mtm, pos["lots"])
        else:
            eq_curve[k] = equity

    return trades, eq_curve


def summarize_trades(
    trades: list[ORBTrade],
    initial_equity: float = INITIAL_EQUITY,
    equity_curve: Optional[np.ndarray] = None,
) -> dict:
    """Compute trade count, win rate, profit factor, net return %, and optional max DD."""
    total = len(trades)
    if total > 0:
        pnls = np.array([t.net_pnl for t in trades], dtype=float)
        win_rate = float(np.sum(pnls > 0.0) / total) * 100.0
        gp = float(np.sum(pnls[pnls > 0.0]))
        gl = float(np.abs(np.sum(pnls[pnls < 0.0])))
        pf = (gp / gl) if gl > 0.0 else (float("inf") if gp > 0.0 else 0.0)
        net_ret = (float(np.sum(pnls)) / initial_equity) * 100.0
    else:
        win_rate = 0.0
        pf = 0.0
        net_ret = 0.0

    max_dd = None
    if equity_curve is not None and len(equity_curve) > 0:
        peaks = np.maximum.accumulate(equity_curve)
        dds = np.where(peaks > 0.0, (peaks - equity_curve) / peaks, 0.0)
        max_dd = float(np.max(dds)) * 100.0

    return {
        "trades": total,
        "win_rate": win_rate,
        "profit_factor": pf,
        "net_return_pct": net_ret,
        "max_dd_pct": max_dd,
    }


def print_split_breakdown(title: str, df_slice: pd.DataFrame, trades: list[ORBTrade], eq_curve: np.ndarray) -> None:
    """Print per-session and combined ORB breakdown table for a split."""
    span_wks = max((df_slice.index[-1] - df_slice.index[0]).total_seconds() / (86400.0 * 7.0), 1e-9)
    print(f"\n{'=' * 78}")
    print(f" {title} ({df_slice.index[0]} -> {df_slice.index[-1]} | {span_wks:.2f} wks)")
    print(f"{'=' * 78}")
    print(f"{'Session':<18} | {'Trades':>6} | {'Tr/Wk':>6} | {'Win Rate %':>10} | {'Profit Factor':>13} | {'Net Return %':>12}")
    print(f"{'-'*18}-+-{'-'*6}-+-{'-'*6}-+-{'-'*10}-+-{'-'*13}-+-{'-'*12}")

    for name, *_ in SESSIONS:
        s_trades = [t for t in trades if t.session == name]
        m = summarize_trades(s_trades, INITIAL_EQUITY)
        pf_s = f"{m['profit_factor']:.2f}" if math.isfinite(m["profit_factor"]) else "inf"
        print(
            f"{name:<18} | {m['trades']:6d} | {m['trades']/span_wks:6.2f} | "
            f"{m['win_rate']:9.2f}% | {pf_s:>13} | {m['net_return_pct']:+11.2f}%"
        )

    comb = summarize_trades(trades, INITIAL_EQUITY, eq_curve)
    comb_pf = f"{comb['profit_factor']:.2f}" if math.isfinite(comb["profit_factor"]) else "inf"
    print(f"{'-'*18}-+-{'-'*6}-+-{'-'*6}-+-{'-'*10}-+-{'-'*13}-+-{'-'*12}")
    print(
        f"{'COMBINED TOTAL':<18} | {comb['trades']:6d} | {comb['trades']/span_wks:6.2f} | "
        f"{comb['win_rate']:9.2f}% | {comb_pf:>13} | {comb['net_return_pct']:+11.2f}%"
    )
    exits = pd.Series([t.exit_reason for t in trades]).value_counts().to_dict() if trades else {}
    print(f"Combined Max Drawdown %: {comb['max_dd_pct']:.2f}% | Final Equity: ${eq_curve[-1]:,.2f} | Exits: {exits}")


def main() -> None:
    m5_raw, h1_warmup, data_source = load_market_data()
    df_base = compute_indicators(m5_raw, h1_warmup=h1_warmup)
    df = build_session_ranges(df_base)

    split_idx = int(len(df) * IN_SAMPLE_RATIO)
    df_is = df.iloc[:split_idx]
    df_oos = df.iloc[split_idx:]

    print("XAUUSD 5-Minute Multi-Session ORB Backtest")
    print(f"Data Source            : {data_source}")
    print(f"Total M5 Bars (UTC)    : {len(df)} ({df.index[0]} -> {df.index[-1]})")
    print(
        f"Rules                  : SL={SL_ATR_MULT:.2f}xATR, TP={TP_ATR_MULT:.2f}xATR, "
        f"Max {MAX_TRADES_PER_SESSION}/session/day, HardFlat=20:55 UTC"
    )
    print(
        f"Cost Model             : ${SPREAD_PER_OZ:.2f}/oz spread + ${COMMISSION_RT_PER_OZ:.2f}/oz RT comm = "
        f"${SPREAD_PER_OZ + COMMISSION_RT_PER_OZ:.2f}/oz (${(SPREAD_PER_OZ + COMMISSION_RT_PER_OZ) * CONTRACT_SIZE:.2f}/lot) | Risk: {RISK_PER_TRADE*100:.1f}%"
    )

    is_trades, is_eq = run_multisession_orb(df_is, INITIAL_EQUITY)
    print_split_breakdown("IN-SAMPLE (70%)", df_is, is_trades, is_eq)

    oos_trades, oos_eq = run_multisession_orb(df_oos, INITIAL_EQUITY)
    print_split_breakdown("OUT-OF-SAMPLE (30%)", df_oos, oos_trades, oos_eq)


if __name__ == "__main__":
    main()

"""Multi-Archetype Quantitative Edge Discovery Script for XAUUSD (5-Minute).

Systematically tests 4 distinct intraday XAUUSD quantitative archetypes on the
70% In-Sample / 30% Out-of-Sample split with realistic $0.25/oz ($25/lot)
round-trip spread + commission costs and strict non-lookahead execution:
1. Asian Session Range Breakout (00:00-07:00 UTC range -> 07:00-11:00 UTC)
2. London/NY VWAP Mean-Reversion Fade (13:00-17:00 UTC stretch -> VWAP target)
3. NY Opening Range Breakout (13:30-14:00 UTC ORB -> 14:00-16:30 UTC)
4. Pure Donchian Trend Runner (07:00-17:00 UTC, 1H 200 EMA, ATR trailing stop)

Selects the top parameter set per archetype strictly on the 70% In-Sample split
and evaluates all 4 winners once on the untouched 30% Out-of-Sample split.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd

from backtest_xauusd import (
    CONTRACT_SIZE,
    HALF_SPREAD,
    COMMISSION_RT_PER_OZ,
    INITIAL_EQUITY,
    IN_SAMPLE_RATIO,
    MIN_LOT_STEP,
    RISK_PER_TRADE,
    SPREAD_PER_OZ,
    compute_indicators,
    load_market_data,
)

OOS_PF_PASS_THRESHOLD = 1.30
ROLLOVER_FLAT_MINUTES = 21 * 60
MIN_IS_TRADES_FOR_SELECTION = 10


@dataclass
class ArchetypeTrade:
    """Single-leg completed trade for edge discovery."""

    direction: int
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    lots: float
    net_pnl: float
    exit_reason: str


def _calc_single_lots(equity: float, sl_dist: float) -> float:
    """Compute position size in 0.01-lot increments risking 1% of equity."""
    if sl_dist <= 0.0 or equity <= 0.0:
        return 0.0
    raw_lots = (equity * RISK_PER_TRADE) / (sl_dist * CONTRACT_SIZE)
    lots = math.floor(raw_lots / MIN_LOT_STEP) * MIN_LOT_STEP
    return round(lots, 2)


def _leg_net_pnl(direction: int, entry_px: float, exit_px: float, lots: float) -> float:
    """Compute net USD PnL after $0.10/oz RT commission (spread in prices)."""
    oz = lots * CONTRACT_SIZE
    gross = direction * (exit_px - entry_px) * oz
    comm = COMMISSION_RT_PER_OZ * oz
    return gross - comm


def _summarize(
    trades: list[ArchetypeTrade],
    equity_curve: np.ndarray,
    df_slice: pd.DataFrame,
    initial_equity: float = INITIAL_EQUITY,
) -> dict:
    """Compute core evaluation metrics for a single run."""
    total_trades = len(trades)
    span_days = max((df_slice.index[-1] - df_slice.index[0]).total_seconds() / 86400.0, 1e-9)
    weeks = span_days / 7.0
    trades_per_week = total_trades / weeks

    if total_trades > 0:
        pnls = np.array([t.net_pnl for t in trades], dtype=float)
        win_rate = float(np.sum(pnls > 0.0) / total_trades) * 100.0
        gross_profit = float(np.sum(pnls[pnls > 0.0]))
        gross_loss = float(np.abs(np.sum(pnls[pnls < 0.0])))
        if gross_loss > 0.0:
            pf = gross_profit / gross_loss
        elif gross_profit > 0.0:
            pf = float("inf")
        else:
            pf = 0.0
    else:
        win_rate = 0.0
        pf = 0.0

    final_eq = float(equity_curve[-1]) if len(equity_curve) > 0 else initial_equity
    net_ret = ((final_eq - initial_equity) / initial_equity) * 100.0
    peaks = np.maximum.accumulate(equity_curve)
    dds = np.where(peaks > 0.0, (peaks - equity_curve) / peaks, 0.0)
    max_dd = float(np.max(dds)) * 100.0

    return {
        "total_trades": total_trades,
        "trades_per_week": trades_per_week,
        "win_rate": win_rate,
        "profit_factor": pf,
        "net_return_pct": net_ret,
        "max_drawdown_pct": max_dd,
        "final_equity": final_eq,
    }


def prepare_features(df_base: pd.DataFrame) -> pd.DataFrame:
    """Add archetype-specific strictly causal features to base indicator DataFrame."""
    df = df_base.copy()
    idx = df.index
    mins = idx.hour * 60 + idx.minute
    dates = idx.date
    df["mins"] = mins
    df["is_weekday"] = idx.day_of_week < 5

    # Session VWAP std (daily UTC reset at 00:00 UTC) & rolling 20-bar Close std
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"]
    pv = tp * vol
    p2v = (tp ** 2) * vol
    cum_vol = vol.groupby(dates).cumsum()
    cum_pv = pv.groupby(dates).cumsum()
    cum_p2v = p2v.groupby(dates).cumsum()
    e_tp2 = np.where(cum_vol > 0.0, cum_p2v / cum_vol, np.nan)
    vwap_sq = np.square(df["vwap"].to_numpy())
    df["vwap_std"] = np.sqrt(np.maximum(e_tp2 - vwap_sq, 0.0))
    df["roll20_std"] = df["Close"].rolling(20, min_periods=20).std()

    # Asian Session Range [00:00, 07:00) UTC per date (available >= 07:00 UTC)
    in_asian = (mins >= 0) & (mins < 7 * 60)
    asian_bars = df[in_asian].groupby(df.index[in_asian].date).agg(
        asian_high=("High", "max"),
        asian_low=("Low", "min"),
        asian_count=("Close", "count"),
    )
    asian_bars = asian_bars[asian_bars["asian_count"] >= 12]
    asian_bars["asian_mid"] = 0.5 * (asian_bars["asian_high"] + asian_bars["asian_low"])
    df["asian_high"] = pd.Series(dates, index=df.index).map(asian_bars["asian_high"]).to_numpy()
    df["asian_low"] = pd.Series(dates, index=df.index).map(asian_bars["asian_low"]).to_numpy()
    df["asian_mid"] = pd.Series(dates, index=df.index).map(asian_bars["asian_mid"]).to_numpy()

    # NY Opening Range [13:30, 14:00) UTC per date (available >= 14:00 UTC)
    in_ny_or = (mins >= 13 * 60 + 30) & (mins < 14 * 60)
    ny_or_bars = df[in_ny_or].groupby(df.index[in_ny_or].date).agg(
        ny_or_high=("High", "max"),
        ny_or_low=("Low", "min"),
        ny_or_count=("Close", "count"),
    )
    ny_or_bars = ny_or_bars[ny_or_bars["ny_or_count"] >= 4]
    df["ny_or_high"] = pd.Series(dates, index=df.index).map(ny_or_bars["ny_or_high"]).to_numpy()
    df["ny_or_low"] = pd.Series(dates, index=df.index).map(ny_or_bars["ny_or_low"]).to_numpy()

    # Precompute Donchian channels (strictly prior bars [t-N .. t-1])
    for dc_len in (15, 20, 30):
        df[f"dc_high_{dc_len}"] = df["High"].shift(1).rolling(dc_len, min_periods=dc_len).max()
        df[f"dc_low_{dc_len}"] = df["Low"].shift(1).rolling(dc_len, min_periods=dc_len).min()

    return df


# =============================================================================
# Archetype 1: Asian Session Range Breakout
# =============================================================================
def run_asian_breakout(
    df: pd.DataFrame,
    sl_mode: str,
    rr_ratio: float,
    max_trades_per_day: int,
) -> tuple[list[ArchetypeTrade], np.ndarray]:
    """Trade [00:00, 07:00) UTC breakouts during [07:00, 11:00) UTC London Open."""
    n = len(df)
    times = df.index
    dates = times.date
    mins = df["mins"].to_numpy()
    is_wk = df["is_weekday"].to_numpy()
    opens = df["Open"].to_numpy()
    highs = df["High"].to_numpy()
    lows = df["Low"].to_numpy()
    closes = df["Close"].to_numpy()
    atr14 = df["atr14"].to_numpy()
    ah = df["asian_high"].to_numpy()
    al = df["asian_low"].to_numpy()
    amid = df["asian_mid"].to_numpy()

    equity = INITIAL_EQUITY
    eq_curve = np.empty(n, dtype=float)
    trades: list[ArchetypeTrade] = []

    pos: Optional[dict] = None
    trades_today = 0
    current_day = None

    for k in range(n):
        if dates[k] != current_day:
            current_day = dates[k]
            trades_today = 0

        if pos is not None:
            ex_open = opens[k] - pos["dir"] * HALF_SPREAD
            ex_high = highs[k] - pos["dir"] * HALF_SPREAD
            ex_low = lows[k] - pos["dir"] * HALF_SPREAD

            exit_px = None
            reason = ""
            if mins[k] >= ROLLOVER_FLAT_MINUTES or dates[k] > pos["entry_date"]:
                exit_px, reason = ex_open, "ROLLOVER_FLAT"
            elif (ex_low <= pos["sl"]) if pos["dir"] == 1 else (ex_high >= pos["sl"]):
                exit_px, reason = pos["sl"], "SL"
            elif (ex_high >= pos["tp"]) if pos["dir"] == 1 else (ex_low <= pos["tp"]):
                exit_px, reason = pos["tp"], "TP"

            if exit_px is not None:
                pnl = _leg_net_pnl(pos["dir"], pos["entry_px"], exit_px, pos["lots"])
                equity += pnl
                trades.append(
                    ArchetypeTrade(pos["dir"], pos["entry_time"], times[k], pos["entry_px"], exit_px, pos["lots"], pnl, reason)
                )
                pos = None

        if pos is None and k + 1 < n:
            next_in_window = bool(is_wk[k + 1]) and (7 * 60 <= mins[k + 1] < 11 * 60)
            day_trade_count = trades_today if dates[k + 1] == current_day else 0
            if (
                next_in_window
                and day_trade_count < max_trades_per_day
                and np.isfinite(ah[k])
                and np.isfinite(al[k])
                and np.isfinite(atr14[k])
                and atr14[k] > 0.0
                and ah[k] > al[k]
            ):
                direction = 1 if closes[k] > ah[k] else (-1 if closes[k] < al[k] else 0)
                if direction != 0:
                    entry_px = opens[k + 1] + direction * HALF_SPREAD
                    if sl_mode == "midpoint":
                        sl_px = amid[k]
                    elif sl_mode == "atr_1.5":
                        sl_px = entry_px - direction * (1.5 * atr14[k])
                    else:
                        sl_px = entry_px - direction * (2.0 * atr14[k])

                    sl_dist = direction * (entry_px - sl_px)
                    if sl_dist > 0.0:
                        lots = _calc_single_lots(equity, sl_dist)
                        if lots >= MIN_LOT_STEP:
                            tp_px = entry_px + direction * (rr_ratio * sl_dist)
                            pos = {
                                "dir": direction,
                                "entry_time": times[k + 1],
                                "entry_date": dates[k + 1],
                                "entry_px": entry_px,
                                "sl": sl_px,
                                "tp": tp_px,
                                "lots": lots,
                            }
                            if dates[k + 1] == current_day:
                                trades_today += 1
                            else:
                                current_day = dates[k + 1]
                                trades_today = 1

        if k == n - 1 and pos is not None:
            ex_px = closes[k] - pos["dir"] * HALF_SPREAD
            pnl = _leg_net_pnl(pos["dir"], pos["entry_px"], ex_px, pos["lots"])
            equity += pnl
            trades.append(
                ArchetypeTrade(pos["dir"], pos["entry_time"], times[k], pos["entry_px"], ex_px, pos["lots"], pnl, "END_OF_SAMPLE")
            )
            pos = None

        if pos is not None:
            mtm = closes[k] - pos["dir"] * HALF_SPREAD
            eq_curve[k] = equity + _leg_net_pnl(pos["dir"], pos["entry_px"], mtm, pos["lots"])
        else:
            eq_curve[k] = equity

    return trades, eq_curve


# =============================================================================
# Archetype 2: London/NY VWAP Mean-Reversion Fade
# =============================================================================
def run_vwap_fade(
    df: pd.DataFrame,
    band_mode: str,
    bb_mult: float,
    rsi_bounds: tuple[float, float],
    sl_atr_mult: float,
) -> tuple[list[ArchetypeTrade], np.ndarray]:
    """Fade >2.0 std stretch from Session VWAP + RSI extremes during 13:00-17:00 UTC."""
    n = len(df)
    times = df.index
    dates = times.date
    mins = df["mins"].to_numpy()
    is_wk = df["is_weekday"].to_numpy()
    opens = df["Open"].to_numpy()
    highs = df["High"].to_numpy()
    lows = df["Low"].to_numpy()
    closes = df["Close"].to_numpy()
    atr14 = df["atr14"].to_numpy()
    rsi14 = df["rsi14"].to_numpy()
    vwap = df["vwap"].to_numpy()
    std_arr = df["vwap_std" if band_mode == "vwap_std" else "roll20_std"].to_numpy()
    rsi_low, rsi_high = rsi_bounds

    equity = INITIAL_EQUITY
    eq_curve = np.empty(n, dtype=float)
    trades: list[ArchetypeTrade] = []
    pos: Optional[dict] = None

    for k in range(n):
        if pos is not None:
            ex_open = opens[k] - pos["dir"] * HALF_SPREAD
            ex_high = highs[k] - pos["dir"] * HALF_SPREAD
            ex_low = lows[k] - pos["dir"] * HALF_SPREAD
            target_vwap = vwap[k] if np.isfinite(vwap[k]) else pos["vwap_entry"]

            exit_px = None
            reason = ""
            if mins[k] >= ROLLOVER_FLAT_MINUTES or dates[k] > pos["entry_date"]:
                exit_px, reason = ex_open, "ROLLOVER_FLAT"
            elif (ex_low <= pos["sl"]) if pos["dir"] == 1 else (ex_high >= pos["sl"]):
                exit_px, reason = pos["sl"], "SL"
            elif (ex_high >= target_vwap) if pos["dir"] == 1 else (ex_low <= target_vwap):
                exit_px, reason = target_vwap, "VWAP_TP"

            if exit_px is not None:
                pnl = _leg_net_pnl(pos["dir"], pos["entry_px"], exit_px, pos["lots"])
                equity += pnl
                trades.append(
                    ArchetypeTrade(pos["dir"], pos["entry_time"], times[k], pos["entry_px"], exit_px, pos["lots"], pnl, reason)
                )
                pos = None

        if pos is None and k + 1 < n:
            next_in_window = bool(is_wk[k + 1]) and (13 * 60 <= mins[k + 1] < 17 * 60)
            if (
                next_in_window
                and np.isfinite(vwap[k])
                and np.isfinite(std_arr[k])
                and np.isfinite(rsi14[k])
                and np.isfinite(atr14[k])
                and std_arr[k] > 0.0
                and atr14[k] > 0.0
            ):
                upper_band = vwap[k] + bb_mult * std_arr[k]
                lower_band = vwap[k] - bb_mult * std_arr[k]
                long_sig = (closes[k] < lower_band) and (rsi14[k] < rsi_low)
                short_sig = (closes[k] > upper_band) and (rsi14[k] > rsi_high)
                direction = 1 if long_sig else (-1 if short_sig else 0)
                if direction != 0:
                    entry_px = opens[k + 1] + direction * HALF_SPREAD
                    if direction * (vwap[k] - entry_px) > 0.0:
                        sl_dist = sl_atr_mult * atr14[k]
                        lots = _calc_single_lots(equity, sl_dist)
                        if lots >= MIN_LOT_STEP:
                            pos = {
                                "dir": direction,
                                "entry_time": times[k + 1],
                                "entry_date": dates[k + 1],
                                "entry_px": entry_px,
                                "sl": entry_px - direction * sl_dist,
                                "vwap_entry": vwap[k],
                                "lots": lots,
                            }

        if k == n - 1 and pos is not None:
            ex_px = closes[k] - pos["dir"] * HALF_SPREAD
            pnl = _leg_net_pnl(pos["dir"], pos["entry_px"], ex_px, pos["lots"])
            equity += pnl
            trades.append(
                ArchetypeTrade(pos["dir"], pos["entry_time"], times[k], pos["entry_px"], ex_px, pos["lots"], pnl, "END_OF_SAMPLE")
            )
            pos = None

        if pos is not None:
            mtm = closes[k] - pos["dir"] * HALF_SPREAD
            eq_curve[k] = equity + _leg_net_pnl(pos["dir"], pos["entry_px"], mtm, pos["lots"])
        else:
            eq_curve[k] = equity

    return trades, eq_curve


# =============================================================================
# Archetype 3: NY Opening Range Breakout (ORB)
# =============================================================================
def run_ny_orb(
    df: pd.DataFrame,
    sl_atr_mult: float,
    tp_atr_mult: float,
    max_trades_per_day: int,
    vwap_filter: bool,
) -> tuple[list[ArchetypeTrade], np.ndarray]:
    """Trade [13:30, 14:00) UTC COMEX/NY ORB breakouts during [14:00, 16:30) UTC."""
    n = len(df)
    times = df.index
    dates = times.date
    mins = df["mins"].to_numpy()
    is_wk = df["is_weekday"].to_numpy()
    opens = df["Open"].to_numpy()
    highs = df["High"].to_numpy()
    lows = df["Low"].to_numpy()
    closes = df["Close"].to_numpy()
    atr14 = df["atr14"].to_numpy()
    vwap = df["vwap"].to_numpy()
    orh = df["ny_or_high"].to_numpy()
    orl = df["ny_or_low"].to_numpy()

    equity = INITIAL_EQUITY
    eq_curve = np.empty(n, dtype=float)
    trades: list[ArchetypeTrade] = []
    pos: Optional[dict] = None
    trades_today = 0
    current_day = None

    for k in range(n):
        if dates[k] != current_day:
            current_day = dates[k]
            trades_today = 0

        if pos is not None:
            ex_open = opens[k] - pos["dir"] * HALF_SPREAD
            ex_high = highs[k] - pos["dir"] * HALF_SPREAD
            ex_low = lows[k] - pos["dir"] * HALF_SPREAD

            exit_px = None
            reason = ""
            if mins[k] >= ROLLOVER_FLAT_MINUTES or dates[k] > pos["entry_date"]:
                exit_px, reason = ex_open, "ROLLOVER_FLAT"
            elif (ex_low <= pos["sl"]) if pos["dir"] == 1 else (ex_high >= pos["sl"]):
                exit_px, reason = pos["sl"], "SL"
            elif (ex_high >= pos["tp"]) if pos["dir"] == 1 else (ex_low <= pos["tp"]):
                exit_px, reason = pos["tp"], "TP"

            if exit_px is not None:
                pnl = _leg_net_pnl(pos["dir"], pos["entry_px"], exit_px, pos["lots"])
                equity += pnl
                trades.append(
                    ArchetypeTrade(pos["dir"], pos["entry_time"], times[k], pos["entry_px"], exit_px, pos["lots"], pnl, reason)
                )
                pos = None

        if pos is None and k + 1 < n:
            next_in_window = bool(is_wk[k + 1]) and (14 * 60 <= mins[k + 1] < 16 * 60 + 30)
            day_trade_count = trades_today if dates[k + 1] == current_day else 0
            if (
                next_in_window
                and day_trade_count < max_trades_per_day
                and np.isfinite(orh[k])
                and np.isfinite(orl[k])
                and np.isfinite(atr14[k])
                and atr14[k] > 0.0
                and orh[k] > orl[k]
            ):
                long_sig = closes[k] > orh[k]
                short_sig = closes[k] < orl[k]
                if vwap_filter and np.isfinite(vwap[k]):
                    long_sig = long_sig and (closes[k] > vwap[k])
                    short_sig = short_sig and (closes[k] < vwap[k])

                direction = 1 if long_sig else (-1 if short_sig else 0)
                if direction != 0:
                    sl_dist = sl_atr_mult * atr14[k]
                    lots = _calc_single_lots(equity, sl_dist)
                    if lots >= MIN_LOT_STEP:
                        entry_px = opens[k + 1] + direction * HALF_SPREAD
                        pos = {
                            "dir": direction,
                            "entry_time": times[k + 1],
                            "entry_date": dates[k + 1],
                            "entry_px": entry_px,
                            "sl": entry_px - direction * sl_dist,
                            "tp": entry_px + direction * (tp_atr_mult * atr14[k]),
                            "lots": lots,
                        }
                        if dates[k + 1] == current_day:
                            trades_today += 1
                        else:
                            current_day = dates[k + 1]
                            trades_today = 1

        if k == n - 1 and pos is not None:
            ex_px = closes[k] - pos["dir"] * HALF_SPREAD
            pnl = _leg_net_pnl(pos["dir"], pos["entry_px"], ex_px, pos["lots"])
            equity += pnl
            trades.append(
                ArchetypeTrade(pos["dir"], pos["entry_time"], times[k], pos["entry_px"], ex_px, pos["lots"], pnl, "END_OF_SAMPLE")
            )
            pos = None

        if pos is not None:
            mtm = closes[k] - pos["dir"] * HALF_SPREAD
            eq_curve[k] = equity + _leg_net_pnl(pos["dir"], pos["entry_px"], mtm, pos["lots"])
        else:
            eq_curve[k] = equity

    return trades, eq_curve


# =============================================================================
# Archetype 4: Pure Donchian Trend Runner
# =============================================================================
def run_donchian_runner(
    df: pd.DataFrame,
    dc_len: int,
    trail_atr_mult: float,
    hold_overnight: bool,
) -> tuple[list[ArchetypeTrade], np.ndarray]:
    """Trade Donchian breakouts during 07:00-17:00 UTC with 1H 200 EMA & ATR trailing stop."""
    n = len(df)
    times = df.index
    dates = times.date
    mins = df["mins"].to_numpy()
    is_wk = df["is_weekday"].to_numpy()
    opens = df["Open"].to_numpy()
    highs = df["High"].to_numpy()
    lows = df["Low"].to_numpy()
    closes = df["Close"].to_numpy()
    atr14 = df["atr14"].to_numpy()
    ema_htf = df["ema_htf"].to_numpy()
    dc_high = df[f"dc_high_{dc_len}"].to_numpy()
    dc_low = df[f"dc_low_{dc_len}"].to_numpy()

    equity = INITIAL_EQUITY
    eq_curve = np.empty(n, dtype=float)
    trades: list[ArchetypeTrade] = []
    pos: Optional[dict] = None

    for k in range(n):
        if pos is not None:
            ex_open = opens[k] - pos["dir"] * HALF_SPREAD
            ex_high = highs[k] - pos["dir"] * HALF_SPREAD
            ex_low = lows[k] - pos["dir"] * HALF_SPREAD

            exit_px = None
            reason = ""
            if (not hold_overnight) and (mins[k] >= ROLLOVER_FLAT_MINUTES or dates[k] > pos["entry_date"]):
                exit_px, reason = ex_open, "ROLLOVER_FLAT"
            elif (ex_low <= pos["trail_sl"]) if pos["dir"] == 1 else (ex_high >= pos["trail_sl"]):
                exit_px, reason = pos["trail_sl"], "TRAIL_SL"

            if exit_px is not None:
                pnl = _leg_net_pnl(pos["dir"], pos["entry_px"], exit_px, pos["lots"])
                equity += pnl
                trades.append(
                    ArchetypeTrade(pos["dir"], pos["entry_time"], times[k], pos["entry_px"], exit_px, pos["lots"], pnl, reason)
                )
                pos = None
            else:
                # Non-lookahead update: update trailing stop after bar k survives
                if pos["dir"] == 1:
                    pos["best_px"] = max(pos["best_px"], ex_high)
                    pos["trail_sl"] = max(pos["trail_sl"], pos["best_px"] - pos["trail_dist"])
                else:
                    pos["best_px"] = min(pos["best_px"], ex_low)
                    pos["trail_sl"] = min(pos["trail_sl"], pos["best_px"] + pos["trail_dist"])

        if pos is None and k + 1 < n:
            next_in_window = bool(is_wk[k + 1]) and (7 * 60 <= mins[k + 1] < 17 * 60)
            if (
                next_in_window
                and np.isfinite(dc_high[k])
                and np.isfinite(dc_low[k])
                and np.isfinite(ema_htf[k])
                and np.isfinite(atr14[k])
                and atr14[k] > 0.0
            ):
                long_sig = (closes[k] > dc_high[k]) and (closes[k] > ema_htf[k])
                short_sig = (closes[k] < dc_low[k]) and (closes[k] < ema_htf[k])
                direction = 1 if long_sig else (-1 if short_sig else 0)
                if direction != 0:
                    trail_dist = trail_atr_mult * atr14[k]
                    lots = _calc_single_lots(equity, trail_dist)
                    if lots >= MIN_LOT_STEP:
                        entry_px = opens[k + 1] + direction * HALF_SPREAD
                        pos = {
                            "dir": direction,
                            "entry_time": times[k + 1],
                            "entry_date": dates[k + 1],
                            "entry_px": entry_px,
                            "best_px": entry_px,
                            "trail_dist": trail_dist,
                            "trail_sl": entry_px - direction * trail_dist,
                            "lots": lots,
                        }

        if k == n - 1 and pos is not None:
            ex_px = closes[k] - pos["dir"] * HALF_SPREAD
            pnl = _leg_net_pnl(pos["dir"], pos["entry_px"], ex_px, pos["lots"])
            equity += pnl
            trades.append(
                ArchetypeTrade(pos["dir"], pos["entry_time"], times[k], pos["entry_px"], ex_px, pos["lots"], pnl, "END_OF_SAMPLE")
            )
            pos = None

        if pos is not None:
            mtm = closes[k] - pos["dir"] * HALF_SPREAD
            eq_curve[k] = equity + _leg_net_pnl(pos["dir"], pos["entry_px"], mtm, pos["lots"])
        else:
            eq_curve[k] = equity

    return trades, eq_curve


def optimize_archetype(
    name: str,
    runner: Callable[..., tuple[list[ArchetypeTrade], np.ndarray]],
    param_grid: list[tuple[str, tuple]],
    df_is: pd.DataFrame,
    df_oos: pd.DataFrame,
) -> dict:
    """Select best parameter set strictly on In-Sample, then evaluate once on OOS."""
    is_candidates = []
    for label, args in param_grid:
        trades_is, eq_is = runner(df_is, *args)
        m_is = _summarize(trades_is, eq_is, df_is)
        is_candidates.append((label, args, m_is))

    qual = [c for c in is_candidates if c[2]["total_trades"] >= MIN_IS_TRADES_FOR_SELECTION]
    pool = qual if qual else [c for c in is_candidates if c[2]["total_trades"] > 0] or is_candidates
    best_label, best_args, best_is = max(
        pool,
        key=lambda c: (
            min(c[2]["profit_factor"], 1e6),
            c[2]["net_return_pct"],
            c[2]["total_trades"],
        ),
    )

    trades_oos, eq_oos = runner(df_oos, *best_args)
    m_oos = _summarize(trades_oos, eq_oos, df_oos)
    return {
        "name": name,
        "best_params": best_label,
        "is_metrics": best_is,
        "oos_metrics": m_oos,
        "oos_trades": trades_oos,
        "grid_count": len(param_grid),
    }


def main() -> None:
    m5_raw, h1_warmup, data_source = load_market_data()
    df_base = compute_indicators(m5_raw, h1_warmup=h1_warmup)
    df = prepare_features(df_base)

    split_idx = int(len(df) * IN_SAMPLE_RATIO)
    df_is = df.iloc[:split_idx]
    df_oos = df.iloc[split_idx:]

    print("XAUUSD 5-Minute Quantitative Edge Discovery (4 Orthogonal Archetypes)")
    print(f"Data Source            : {data_source}")
    print(f"Total M5 Bars (UTC)    : {len(df)} ({df.index[0]} -> {df.index[-1]})")
    print(f"In-Sample / OOS Split  : {len(df_is)} IS bars (70%) / {len(df_oos)} OOS bars (30%)")
    print(
        f"Cost Model             : ${SPREAD_PER_OZ:.2f}/oz spread + ${COMMISSION_RT_PER_OZ:.2f}/oz RT comm = "
        f"${SPREAD_PER_OZ + COMMISSION_RT_PER_OZ:.2f}/oz (${(SPREAD_PER_OZ + COMMISSION_RT_PER_OZ) * CONTRACT_SIZE:.2f}/lot) | Risk: {RISK_PER_TRADE*100:.1f}%"
    )

    archetypes = [
        (
            "1. Asian Range Breakout",
            run_asian_breakout,
            [
                (f"sl={sl}, rr={rr}, max_d={md}", (sl, rr, md))
                for sl, rr, md in itertools.product(["midpoint", "atr_1.5", "atr_2.0"], [1.5, 1.75, 2.0], [1, 2])
            ],
        ),
        (
            "2. VWAP Mean-Rev Fade",
            run_vwap_fade,
            [
                (f"std={bm}, bb={bb}, rsi={rb}, sl={sl}x", (bm, bb, rb, sl))
                for bm, bb, rb, sl in itertools.product(
                    ["vwap_std", "roll20_std"], [2.0, 2.5], [(25.0, 75.0), (30.0, 70.0)], [1.5, 2.0, 2.5]
                )
            ],
        ),
        (
            "3. NY ORB Breakout",
            run_ny_orb,
            [
                (f"sl={sl}x, tp={tp}x, max_d={md}, vwap={vf}", (sl, tp, md, vf))
                for sl, tp, md, vf in itertools.product([1.25, 1.5, 1.75], [1.75, 2.0, 2.5], [1, 2], [False, True])
            ],
        ),
        (
            "4. Donchian Trend Runner",
            run_donchian_runner,
            [
                (f"dc={dc}, trail={tr}x, ovn={ov}", (dc, tr, ov))
                for dc, tr, ov in itertools.product([15, 20, 30], [1.5, 2.0, 2.5, 3.0], [False, True])
            ],
        ),
    ]

    results = [optimize_archetype(name, fn, grid, df_is, df_oos) for name, fn, grid in archetypes]

    print(f"\n{'=' * 96}")
    print(" IN-SAMPLE (70%) SELECTED WINNERS PER ARCHETYPE")
    print(f"{'=' * 96}")
    for r in results:
        m = r["is_metrics"]
        pf_s = f"{m['profit_factor']:.2f}" if math.isfinite(m["profit_factor"]) else "inf"
        print(
            f"{r['name']:<26} | {r['best_params']:<34} | T={m['total_trades']:3d} "
            f"WR={m['win_rate']:5.1f}% PF={pf_s:>5} Ret={m['net_return_pct']:+6.2f}% DD={m['max_drawdown_pct']:5.2f}%"
        )

    ranked = sorted(
        results,
        key=lambda r: (
            min(r["oos_metrics"]["profit_factor"], 1e6),
            r["oos_metrics"]["net_return_pct"],
        ),
        reverse=True,
    )

    print(f"\n{'=' * 96}")
    print(" OUT-OF-SAMPLE (30%) RANKING TABLE (Ranked by OOS Profit Factor)")
    print(f"{'=' * 96}")
    print(
        f"{'Rank':<4} | {'Archetype':<26} | {'OOS PF':>6} | {'Win %':>7} | "
        f"{'Trades':>6} | {'Net Ret':>8} | {'Max DD':>7} | {'Pass (>1.30)'}"
    )
    print(f"{'-'*4}-+-{'-'*26}-+-{'-'*6}-+-{'-'*7}-+-{'-'*6}-+-{'-'*8}-+-{'-'*7}-+-{'-'*12}")
    any_pass = False
    for rank, r in enumerate(ranked, 1):
        m = r["oos_metrics"]
        pf = m["profit_factor"]
        pf_s = f"{pf:.2f}" if math.isfinite(pf) else "inf"
        passed = pf > OOS_PF_PASS_THRESHOLD and m["total_trades"] >= 5
        if pf > OOS_PF_PASS_THRESHOLD:
            any_pass = True
        flag = "PASS" if passed else ("PASS*" if pf > OOS_PF_PASS_THRESHOLD else "FAIL")
        print(
            f"{rank:<4} | {r['name']:<26} | {pf_s:>6} | {m['win_rate']:6.2f}% | "
            f"{m['total_trades']:6d} | {m['net_return_pct']:+7.2f}% | {m['max_drawdown_pct']:6.2f}% | {flag}"
        )

    print("\nOOS Validation Verdict:")
    if not any_pass:
        print(
            f"ALERT: NONE of the 4 archetypes passed Out-of-Sample Profit Factor > {OOS_PF_PASS_THRESHOLD:.2f} "
            f"after $0.25/oz ($25/lot) round-trip costs on this dataset."
        )
    else:
        passing = [r["name"] for r in ranked if r["oos_metrics"]["profit_factor"] > OOS_PF_PASS_THRESHOLD]
        print(f"Passing Archetype(s) (OOS PF > {OOS_PF_PASS_THRESHOLD:.2f}): {', '.join(passing)}")
        for r in ranked:
            if r["oos_metrics"]["profit_factor"] > OOS_PF_PASS_THRESHOLD and r["oos_metrics"]["total_trades"] < 10:
                print(
                    f"NOTE: {r['name']} has small OOS sample size ({r['oos_metrics']['total_trades']} trades); "
                    f"validate on >= 6 months of M5 data before live deployment."
                )


if __name__ == "__main__":
    main()

"""XAUUSD 5-Minute Trend-Pullback + RSI Momentum Backtest Engine.

Implements the upgraded XAUUSD 5-minute Trend-Pullback + RSI Momentum
specification in Python (pandas and numpy):
- Loads local `xauusd_m5.csv` if present; otherwise downloads maximum available
  (up to 60 days) 5-minute Gold futures (`GC=F`) data via `yfinance`, aligned
  to UTC (plus extended `GC=F` 1h history solely for 200-EMA warmup).
- Non-lookahead H1 200-EMA mapping, daily UTC-reset VWAP, M5 EMA(9)/EMA(21),
  Wilder's ATR(14), and Wilder's RSI(14).
- 60% TP1 / 40% TP2 execution at bar `t+1` open with $0.25/oz ($25/standard lot)
  round-trip spread + commission penalty and +$0.10/oz breakeven buffer after TP1.
- 70% In-Sample / 30% Out-of-Sample evaluation with full performance report.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf


# =============================================================================
# Strategy & Simulation Constants (Agent 1 Specification)
# =============================================================================
CONTRACT_SIZE = 100.0          # M = $100 per $1.00 move per 1.00 lot
MIN_LOT_STEP = 0.01            # Minimum lot increment per leg
INITIAL_EQUITY = 100_000.0     # Starting account equity in USD

# Realistic $0.25/oz ($25 per standard lot) round-trip cost:
# Modeled as $0.15/oz Bid/Ask spread ($0.075 half-spread per side) +
# $0.10/oz ($10/lot) round-trip commission ($0.05/oz per side).
SPREAD_PER_OZ = 0.15
HALF_SPREAD = SPREAD_PER_OZ / 2.0
COMMISSION_RT_PER_OZ = 0.10
BE_BUFFER_PER_OZ = 0.10        # +$0.10/oz buffer on SL after TP1 hits

# Indicator & Strategy Defaults
HTF_EMA_PERIOD = 200
HTF_SLOPE_LOOKBACK = 5
EMA_FAST_PERIOD = 9
EMA_SLOW_PERIOD = 21
ATR_PERIOD = 14
RSI_PERIOD = 14
ADX_PERIOD = 14
ADX_MIN_THRESHOLD = 22.0       # Require ADX(14) >= 22 on bar t
PULLBACK_LOOKBACK = 3
RSI_LONG_LOW = 45.0
RSI_LONG_HIGH = 68.0
RSI_SHORT_LOW = 32.0
RSI_SHORT_HIGH = 55.0
ENABLE_HARD_FLAT = True        # Daily hard flat enabled at 18:00 UTC
HARD_FLAT_HOUR_UTC = 18
SESSION_START_HOUR_UTC = 7     # Active liquid window: [07:00, 17:00) UTC Mon-Fri
SESSION_END_HOUR_UTC = 17
NEWS_SPIKE_ATR_MULT = 3.0
MIN_BODY_ATR_MULT = 0.30       # Minimum trigger candle body >= 0.30 * ATR(14)
SL_ATR_MULT = 1.6
TP1_ATR_MULT = 0.65
TP2_ATR_MULT = 1.8
TP1_CLOSE_FRAC = 0.70
RISK_PER_TRADE = 0.01          # 1% of current equity

# In-Sample Grid Optimization Settings
MIN_IS_TRADES_TARGET = 80
MIN_IS_TP1_WIN_RATE = 72.0
GRID_SL_ATR_MULTS = [1.6, 1.8, 2.0]
GRID_TP1_ATR_MULTS = [0.65, 0.75, 0.85]
GRID_TP1_CLOSE_FRACS = [0.60, 0.70]
GRID_TP2_ATR_MULTS = [1.5, 1.8, 2.0]
GRID_EMA_SLOW_PERIODS = [21, 20]
GRID_PULLBACK_LOOKBACKS = [2, 3]

IN_SAMPLE_RATIO = 0.70
DATA_CSV_PATH = Path(__file__).resolve().parent / "xauusd_m5.csv"


@dataclass(frozen=True)
class StrategyParams:
    """Parameter tuple evaluated by grid optimization and backtester."""

    sl_atr_mult: float = SL_ATR_MULT
    tp1_atr_mult: float = TP1_ATR_MULT
    tp1_close_frac: float = TP1_CLOSE_FRAC
    tp2_atr_mult: float = TP2_ATR_MULT
    ema_slow_period: int = EMA_SLOW_PERIOD
    pullback_lookback: int = PULLBACK_LOOKBACK


@dataclass
class OpenPosition:
    """Tracks state of an active dual-leg XAUUSD position."""

    direction: int             # +1 Long, -1 Short
    entry_bar_idx: int
    entry_time: pd.Timestamp
    entry_date: object
    entry_price: float         # Spread-adjusted entry price E
    atr_frozen: float          # ATR14[t] frozen at signal close
    q1_lots: float
    q2_lots: float
    sl0: float
    sl_active: float
    tp1: float
    tp2: float
    tp1_hit: bool = False
    tp1_bar_idx: int = -1
    q1_pnl_net: float = 0.0
    q1_exit_reason: str = ""


@dataclass
class TradeRecord:
    """Completed trade summary across both legs."""

    direction: int
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    total_lots: float
    tp1_hit: bool
    tp2_hit: bool
    q1_exit_reason: str
    q2_exit_reason: str
    net_pnl: float
    gross_pnl: float
    commission_paid: float
    return_on_equity_pct: float


def _flatten_yf_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance DataFrame columns to single-level OHLCV."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    rename_map = {c: str(c).strip().capitalize() for c in df.columns}
    df = df.rename(columns=rename_map)
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {missing}")
    return df[required].copy()


def _ensure_utc_index(df: pd.DataFrame) -> pd.DataFrame:
    """Convert DataFrame index to timezone-aware UTC, sorted and deduplicated."""
    out = df.copy()
    idx = pd.to_datetime(out.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    out.index = idx
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out["Volume"] = out["Volume"].fillna(0.0).astype(float)
    for col in ("Open", "High", "Low", "Close"):
        out[col] = out[col].astype(float)
    return out


def load_market_data(csv_path: Path = DATA_CSV_PATH) -> tuple[pd.DataFrame, Optional[pd.DataFrame], str]:
    """Load M5 OHLCV data (and optional warmup H1 data) aligned to UTC.

    If `xauusd_m5.csv` exists, loads it directly. Otherwise downloads the
    maximum available 5-minute `GC=F` data (60d) and historical 1-hour `GC=F`
    data (730d) for clean 200-EMA warmup without lookahead.
    """
    if csv_path.exists():
        raw = pd.read_csv(csv_path)
        time_col = None
        for candidate in ("Datetime", "datetime", "Timestamp", "timestamp", "Time", "time", "Date", "date"):
            if candidate in raw.columns:
                time_col = candidate
                break
        if time_col is None:
            time_col = raw.columns[0]
        raw[time_col] = pd.to_datetime(raw[time_col], utc=True)
        raw = raw.set_index(time_col)
        m5 = _ensure_utc_index(_flatten_yf_columns(raw))
        return m5, None, f"Local CSV ({csv_path.name})"

    m5_raw = yf.download("GC=F", period="60d", interval="5m", progress=False, auto_adjust=False)
    if m5_raw.empty:
        raise RuntimeError("Failed to download GC=F 5-minute data from yfinance.")
    m5 = _ensure_utc_index(_flatten_yf_columns(m5_raw))

    # Fetch extended H1 bars strictly prior to M5 start so H1 200-EMA is fully
    # warmed up from day 1 without discarding In-Sample M5 bars.
    h1_warmup = None
    try:
        h1_raw = yf.download("GC=F", period="730d", interval="1h", progress=False, auto_adjust=False)
        if not h1_raw.empty:
            h1_warmup = _ensure_utc_index(_flatten_yf_columns(h1_raw))
    except Exception:
        h1_warmup = None

    return m5, h1_warmup, "yfinance GC=F (5m, max 60d)"


def compute_indicators(m5: pd.DataFrame, h1_warmup: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Compute all non-repainting indicators strictly per Agent 1 spec."""
    df = m5.copy()

    # 3A. 1-Hour 200 EMA mapped to M5 with H1_close_time <= T_t (T_t = tau(t) + 5m)
    h1_from_m5 = (
        df.resample("1h", label="left", closed="left")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        .dropna(subset=["Close"])
    )

    if h1_warmup is not None and not h1_warmup.empty:
        prior_h1 = h1_warmup[h1_warmup.index < h1_from_m5.index[0]]
        h1 = pd.concat([prior_h1, h1_from_m5])
        h1 = h1[~h1.index.duplicated(keep="last")].sort_index()
    else:
        h1 = h1_from_m5

    h1["ema_htf"] = h1["Close"].ewm(span=HTF_EMA_PERIOD, adjust=False, min_periods=HTF_EMA_PERIOD).mean()
    h1["ema_htf_prev5"] = h1["ema_htf"].shift(HTF_SLOPE_LOOKBACK)
    h1["h1_close_time"] = h1.index + pd.Timedelta(hours=1)

    m5_close_df = pd.DataFrame({"m5_close_time": df.index + pd.Timedelta(minutes=5)}, index=df.index)
    mapped = pd.merge_asof(
        m5_close_df.sort_values("m5_close_time"),
        h1[["h1_close_time", "ema_htf", "ema_htf_prev5"]].sort_values("h1_close_time"),
        left_on="m5_close_time",
        right_on="h1_close_time",
        direction="backward",
    )
    df["ema_htf"] = mapped["ema_htf"].to_numpy()
    df["ema_htf_prev5"] = mapped["ema_htf_prev5"].to_numpy()

    # 3B. Session VWAP (Daily UTC Reset at 00:00 UTC)
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3.0
    pv = typical_price * df["Volume"]
    utc_dates = df.index.date
    cum_pv = pv.groupby(utc_dates).cumsum()
    cum_vol = df["Volume"].groupby(utc_dates).cumsum()
    df["vwap"] = np.where(cum_vol > 0.0, cum_pv / cum_vol, np.nan)

    # 3C. M5 Wilder's ATR (Period 14, alpha = 1/14)
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr14"] = tr.ewm(alpha=1.0 / ATR_PERIOD, adjust=False, min_periods=ATR_PERIOD).mean()

    # 3D. M5 Trend EMAs (9, 20, 21), Wilder's RSI(14), and Wilder's ADX(14)
    df["ema9"] = df["Close"].ewm(span=EMA_FAST_PERIOD, adjust=False, min_periods=EMA_FAST_PERIOD).mean()
    df["ema20"] = df["Close"].ewm(span=20, adjust=False, min_periods=20).mean()
    df["ema21"] = df["Close"].ewm(span=21, adjust=False, min_periods=21).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / RSI_PERIOD, adjust=False, min_periods=RSI_PERIOD).mean()
    avg_loss = loss.ewm(alpha=1.0 / RSI_PERIOD, adjust=False, min_periods=RSI_PERIOD).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = np.where((avg_loss == 0.0) & (avg_gain > 0.0), 100.0, rsi)
    rsi = np.where((avg_loss == 0.0) & (avg_gain == 0.0), 50.0, rsi)
    df["rsi14"] = rsi

    up_move = df["High"] - df["High"].shift(1)
    down_move = df["Low"].shift(1) - df["Low"]
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0), index=df.index)
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / ADX_PERIOD, adjust=False, min_periods=ADX_PERIOD).mean() / df["atr14"]
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / ADX_PERIOD, adjust=False, min_periods=ADX_PERIOD).mean() / df["atr14"]
    di_sum = plus_di + minus_di
    dx = np.where(di_sum > 0.0, 100.0 * (plus_di - minus_di).abs() / di_sum, 0.0)
    df["adx14"] = pd.Series(dx, index=df.index).ewm(alpha=1.0 / ADX_PERIOD, adjust=False, min_periods=ADX_PERIOD).mean()

    # Session flags: Active liquid window [07:00, 17:00) UTC Mon-Fri; hard flat at 18:00 UTC
    minutes_of_day = df.index.hour * 60 + df.index.minute
    is_weekday = df.index.day_of_week < 5
    df["in_session"] = (
        is_weekday
        & (minutes_of_day >= SESSION_START_HOUR_UTC * 60)
        & (minutes_of_day < SESSION_END_HOUR_UTC * 60)
    )
    df["is_hard_flat"] = (minutes_of_day >= HARD_FLAT_HOUR_UTC * 60) if ENABLE_HARD_FLAT else False

    return df


def _calc_leg_lots(equity: float, atr_val: float, params: StrategyParams) -> tuple[float, float]:
    """Calculate Q1 and Q2 lot sizes risking 1% equity across params.sl_atr_mult * ATR."""
    sl_dist = params.sl_atr_mult * atr_val
    if sl_dist <= 0.0 or equity <= 0.0:
        return 0.0, 0.0
    risk_dollars = equity * RISK_PER_TRADE
    total_lots_raw = risk_dollars / (sl_dist * CONTRACT_SIZE)
    total_lots = math.floor(total_lots_raw / MIN_LOT_STEP) * MIN_LOT_STEP
    q1_lots = round(math.floor((total_lots * params.tp1_close_frac) / MIN_LOT_STEP) * MIN_LOT_STEP, 2)
    q2_lots = round(total_lots - q1_lots, 2)
    if q1_lots < MIN_LOT_STEP or q2_lots < MIN_LOT_STEP:
        return 0.0, 0.0
    return q1_lots, q2_lots


def _close_leg_pnl(direction: int, entry_price: float, exit_price: float, lots: float) -> tuple[float, float, float]:
    """Return (net_pnl, gross_pnl, commission) for a closed leg."""
    oz = lots * CONTRACT_SIZE
    gross_pnl = direction * (exit_price - entry_price) * oz
    commission = COMMISSION_RT_PER_OZ * oz
    return gross_pnl - commission, gross_pnl, commission


def _mark_to_market_equity(equity: float, pos: Optional[OpenPosition], close_mid: float) -> float:
    """Compute mark-to-market equity at bar close using Bid/Ask exit prices."""
    if pos is None:
        return equity
    mtm_exit = close_mid - pos.direction * HALF_SPREAD
    remaining_lots = pos.q2_lots if pos.tp1_hit else (pos.q1_lots + pos.q2_lots)
    unrealized_net, _, _ = _close_leg_pnl(pos.direction, pos.entry_price, mtm_exit, remaining_lots)
    return equity + unrealized_net


def run_backtest(
    df_slice: pd.DataFrame,
    params: Optional[StrategyParams] = None,
    initial_equity: float = INITIAL_EQUITY,
) -> tuple[list[TradeRecord], np.ndarray]:
    """Run exact bar-by-bar state-machine backtest on an M5 slice."""
    if params is None:
        params = StrategyParams()
    n = len(df_slice)
    if n < 2:
        return [], np.array([initial_equity], dtype=float)

    times = df_slice.index
    dates = times.date
    opens = df_slice["Open"].to_numpy()
    highs = df_slice["High"].to_numpy()
    lows = df_slice["Low"].to_numpy()
    closes = df_slice["Close"].to_numpy()
    ema_htf = df_slice["ema_htf"].to_numpy()
    ema_htf_prev5 = df_slice["ema_htf_prev5"].to_numpy()
    vwap = df_slice["vwap"].to_numpy()
    atr14 = df_slice["atr14"].to_numpy()
    ema9 = df_slice["ema9"].to_numpy()
    slow_col = "ema20" if params.ema_slow_period == 20 else "ema21"
    ema_slow = df_slice[slow_col].to_numpy()
    rsi14 = df_slice["rsi14"].to_numpy()
    adx14 = df_slice["adx14"].to_numpy()
    in_session = df_slice["in_session"].to_numpy()
    is_hard_flat = df_slice["is_hard_flat"].to_numpy()
    lb = params.pullback_lookback

    equity = initial_equity
    pos: Optional[OpenPosition] = None
    trades: list[TradeRecord] = []
    equity_curve = np.empty(n, dtype=float)

    def record_full_close(
        active_pos: OpenPosition,
        exit_time: pd.Timestamp,
        q2_exit_price: float,
        q2_reason: str,
        q1_override_price: Optional[float] = None,
        q1_override_reason: Optional[str] = None,
    ) -> None:
        nonlocal equity, pos
        if active_pos.tp1_hit:
            q1_net = active_pos.q1_pnl_net
            q1_gross = q1_net + COMMISSION_RT_PER_OZ * (active_pos.q1_lots * CONTRACT_SIZE)
            q1_comm = COMMISSION_RT_PER_OZ * (active_pos.q1_lots * CONTRACT_SIZE)
            q1_reason = active_pos.q1_exit_reason
        else:
            p1 = q1_override_price if q1_override_price is not None else q2_exit_price
            q1_reason = q1_override_reason if q1_override_reason is not None else q2_reason
            q1_net, q1_gross, q1_comm = _close_leg_pnl(
                active_pos.direction, active_pos.entry_price, p1, active_pos.q1_lots
            )

        q2_net, q2_gross, q2_comm = _close_leg_pnl(
            active_pos.direction, active_pos.entry_price, q2_exit_price, active_pos.q2_lots
        )
        total_net = q1_net + q2_net
        total_gross = q1_gross + q2_gross
        total_comm = q1_comm + q2_comm
        eq_before = equity - (q1_net if active_pos.tp1_hit else 0.0)
        equity += q2_net if active_pos.tp1_hit else total_net

        trades.append(
            TradeRecord(
                direction=active_pos.direction,
                entry_time=active_pos.entry_time,
                exit_time=exit_time,
                entry_price=active_pos.entry_price,
                total_lots=round(active_pos.q1_lots + active_pos.q2_lots, 2),
                tp1_hit=active_pos.tp1_hit,
                tp2_hit=(q2_reason == "TP2"),
                q1_exit_reason=q1_reason,
                q2_exit_reason=q2_reason,
                net_pnl=total_net,
                gross_pnl=total_gross,
                commission_paid=total_comm,
                return_on_equity_pct=(total_net / eq_before) * 100.0 if eq_before > 0 else 0.0,
            )
        )
        pos = None

    for k in range(n):
        # ---------------------------------------------------------------------
        # 1. Manage Open Position on Bar k (k >= t + 1)
        # ---------------------------------------------------------------------
        if pos is not None:
            exit_open = opens[k] - pos.direction * HALF_SPREAD
            exit_high = highs[k] - pos.direction * HALF_SPREAD
            exit_low = lows[k] - pos.direction * HALF_SPREAD

            # Rule 1: Daily Hard Flat at tod(k) >= 17:00 UTC (disabled in 24/5 mode)
            if ENABLE_HARD_FLAT and (is_hard_flat[k] or dates[k] > pos.entry_date):
                record_full_close(pos, times[k], exit_open, "HARD_FLAT")
            else:
                # Rule 2: Check SL_active first (pessimistic intrabar tie-breaking)
                sl_breached = (exit_low <= pos.sl_active) if pos.direction == 1 else (exit_high >= pos.sl_active)
                if sl_breached:
                    sl_reason = "BE_STOP" if pos.tp1_hit else "SL0"
                    record_full_close(pos, times[k], pos.sl_active, sl_reason)
                elif not pos.tp1_hit:
                    # Rule 3: TP1 check (evaluate Q2 starting on bar k + 1)
                    tp1_reached = (exit_high >= pos.tp1) if pos.direction == 1 else (exit_low <= pos.tp1)
                    if tp1_reached:
                        q1_net, _, _ = _close_leg_pnl(pos.direction, pos.entry_price, pos.tp1, pos.q1_lots)
                        equity += q1_net
                        pos.q1_pnl_net = q1_net
                        pos.q1_exit_reason = "TP1"
                        pos.tp1_hit = True
                        pos.tp1_bar_idx = k
                        pos.sl_active = pos.entry_price + pos.direction * BE_BUFFER_PER_OZ
                elif k > pos.tp1_bar_idx:
                    # Evaluating Q2 starting on bar k + 1 after TP1 hit
                    tp2_reached = (exit_high >= pos.tp2) if pos.direction == 1 else (exit_low <= pos.tp2)
                    if tp2_reached:
                        record_full_close(pos, times[k], pos.tp2, "TP2")

        # ---------------------------------------------------------------------
        # 2. Evaluate Entry Signal at Close of Bar k (Execute at Open of k + 1)
        # ---------------------------------------------------------------------
        if pos is None and k >= lb and k + 1 < n:
            bar_range = highs[k] - lows[k]
            atr_k = atr14[k]
            ema_htf_k = ema_htf[k]
            ema_htf_prev5_k = ema_htf_prev5[k]
            vwap_k = vwap[k]
            ema9_k = ema9[k]
            ema_slow_k = ema_slow[k]
            rsi_k = rsi14[k]
            rsi_prev = rsi14[k - 1]
            adx_k = adx14[k]
            c_k = closes[k]
            o_k = opens[k]

            pullback_finite = all(np.isfinite(ema_slow[k - j]) for j in range(1, lb + 1))

            pre_checks = (
                bool(in_session[k + 1])
                and np.isfinite(atr_k)
                and np.isfinite(ema_htf_k)
                and np.isfinite(ema_htf_prev5_k)
                and np.isfinite(vwap_k)
                and np.isfinite(ema9_k)
                and np.isfinite(ema_slow_k)
                and np.isfinite(rsi_k)
                and np.isfinite(rsi_prev)
                and np.isfinite(adx_k)
                and pullback_finite
                and adx_k >= ADX_MIN_THRESHOLD
                and atr_k > 0.0
                and bar_range > 0.0
                and bar_range <= NEWS_SPIKE_ATR_MULT * atr_k
                and abs(c_k - o_k) >= MIN_BODY_ATR_MULT * atr_k
            )

            if pre_checks:
                long_pullback = any(lows[k - j] <= ema_slow[k - j] for j in range(1, lb + 1))
                long_rsi = (
                    ((rsi_prev <= RSI_LONG_LOW) and (rsi_k > RSI_LONG_LOW))
                    or ((RSI_LONG_LOW <= rsi_k <= RSI_LONG_HIGH) and (rsi_k > rsi_prev))
                )
                long_sig = (
                    (c_k > ema_htf_k)
                    and (ema_htf_k > ema_htf_prev5_k)
                    and (c_k > vwap_k)
                    and (ema9_k > ema_slow_k)
                    and long_pullback
                    and (c_k > ema9_k)
                    and (c_k > o_k)
                    and long_rsi
                )

                short_pullback = any(highs[k - j] >= ema_slow[k - j] for j in range(1, lb + 1))
                short_rsi = (
                    ((rsi_prev >= RSI_SHORT_HIGH) and (rsi_k < RSI_SHORT_HIGH))
                    or ((RSI_SHORT_LOW <= rsi_k <= RSI_SHORT_HIGH) and (rsi_k < rsi_prev))
                )
                short_sig = (
                    (c_k < ema_htf_k)
                    and (ema_htf_k < ema_htf_prev5_k)
                    and (c_k < vwap_k)
                    and (ema9_k < ema_slow_k)
                    and short_pullback
                    and (c_k < ema9_k)
                    and (c_k < o_k)
                    and short_rsi
                )

                direction = 1 if long_sig else (-1 if short_sig else 0)
                if direction != 0:
                    q1_lots, q2_lots = _calc_leg_lots(equity, atr_k, params)
                    if q1_lots >= MIN_LOT_STEP and q2_lots >= MIN_LOT_STEP:
                        entry_px = opens[k + 1] + direction * HALF_SPREAD
                        sl0 = entry_px - direction * (params.sl_atr_mult * atr_k)
                        tp1 = entry_px + direction * (params.tp1_atr_mult * atr_k)
                        tp2 = entry_px + direction * (params.tp2_atr_mult * atr_k)
                        pos = OpenPosition(
                            direction=direction,
                            entry_bar_idx=k + 1,
                            entry_time=times[k + 1],
                            entry_date=dates[k + 1],
                            entry_price=entry_px,
                            atr_frozen=atr_k,
                            q1_lots=q1_lots,
                            q2_lots=q2_lots,
                            sl0=sl0,
                            sl_active=sl0,
                            tp1=tp1,
                            tp2=tp2,
                        )

        # Force-close any remaining open trade at the very end of the sample slice
        if k == n - 1 and pos is not None:
            eod_exit = closes[k] - pos.direction * HALF_SPREAD
            record_full_close(pos, times[k], eod_exit, "END_OF_SAMPLE")

        equity_curve[k] = _mark_to_market_equity(equity, pos, closes[k])

    return trades, equity_curve


def compute_metrics(
    trades: list[TradeRecord],
    equity_curve: np.ndarray,
    df_slice: pd.DataFrame,
    initial_equity: float = INITIAL_EQUITY,
) -> dict:
    """Compute required performance metrics from trades and bar-by-bar equity."""
    total_trades = len(trades)
    span_days = max((df_slice.index[-1] - df_slice.index[0]).total_seconds() / 86400.0, 1e-9)
    weeks = span_days / 7.0
    trades_per_week = total_trades / weeks

    if total_trades > 0:
        pnls = np.array([t.net_pnl for t in trades], dtype=float)
        tp1_hits = sum(1 for t in trades if t.tp1_hit)
        tp2_hits = sum(1 for t in trades if t.tp2_hit)
        tp1_win_rate = (tp1_hits / total_trades) * 100.0
        tp2_win_rate = (tp2_hits / total_trades) * 100.0
        net_win_rate = (np.sum(pnls > 0.0) / total_trades) * 100.0

        gross_profit = float(np.sum(pnls[pnls > 0.0]))
        gross_loss = float(np.abs(np.sum(pnls[pnls < 0.0])))
        if gross_loss > 0.0:
            profit_factor = gross_profit / gross_loss
        elif gross_profit > 0.0:
            profit_factor = float("inf")
        else:
            profit_factor = 0.0
    else:
        tp1_hits = 0
        tp2_hits = 0
        tp1_win_rate = 0.0
        tp2_win_rate = 0.0
        net_win_rate = 0.0
        profit_factor = 0.0

    final_equity = float(equity_curve[-1]) if len(equity_curve) > 0 else initial_equity
    net_return_pct = ((final_equity - initial_equity) / initial_equity) * 100.0

    peaks = np.maximum.accumulate(equity_curve)
    drawdowns = np.where(peaks > 0.0, (peaks - equity_curve) / peaks, 0.0)
    max_drawdown_pct = float(np.max(drawdowns)) * 100.0

    return {
        "start_utc": df_slice.index[0],
        "end_utc": df_slice.index[-1],
        "bars": len(df_slice),
        "weeks": weeks,
        "total_trades": total_trades,
        "trades_per_week": trades_per_week,
        "tp1_hits": tp1_hits,
        "tp2_hits": tp2_hits,
        "tp1_win_rate": tp1_win_rate,
        "tp2_win_rate": tp2_win_rate,
        "net_win_rate": net_win_rate,
        "profit_factor": profit_factor,
        "net_return_pct": net_return_pct,
        "max_drawdown_pct": max_drawdown_pct,
        "final_equity": final_equity,
    }


def _print_segment_report(title: str, metrics: dict, trades: list[TradeRecord]) -> None:
    """Print formatted backtest report for one sample segment."""
    pf_str = f"{metrics['profit_factor']:.2f}" if math.isfinite(metrics["profit_factor"]) else "inf"
    print(f"\n{'=' * 68}")
    print(f" {title}")
    print(f"{'=' * 68}")
    print(f"Period (UTC)           : {metrics['start_utc']} -> {metrics['end_utc']} ({metrics['bars']} bars, {metrics['weeks']:.2f} wks)")
    print(f"Initial -> Final Eq.   : ${INITIAL_EQUITY:,.2f} -> ${metrics['final_equity']:,.2f}")
    print(f"Total Trades           : {metrics['total_trades']}")
    print(f"Trades per Week        : {metrics['trades_per_week']:.2f}")
    print(f"TP1 Hit Rate (Win %)   : {metrics['tp1_win_rate']:.2f}% ({metrics['tp1_hits']}/{metrics['total_trades']})")
    print(f"Full TP2 Win Rate %    : {metrics['tp2_win_rate']:.2f}% ({metrics['tp2_hits']}/{metrics['total_trades']})")
    print(f"Net Trade Win Rate %   : {metrics['net_win_rate']:.2f}%")
    print(f"Profit Factor          : {pf_str}")
    print(f"Net Return %           : {metrics['net_return_pct']:+.2f}%")
    print(f"Max Drawdown %         : {metrics['max_drawdown_pct']:.2f}%")

    if trades:
        longs = [t for t in trades if t.direction == 1]
        shorts = [t for t in trades if t.direction == -1]
        q2_reasons = pd.Series([t.q2_exit_reason for t in trades]).value_counts().to_dict()
        total_comm = sum(t.commission_paid for t in trades)
        print(f"Long / Short Split     : {len(longs)} Long / {len(shorts)} Short")
        print(f"Q2 Exit Breakdown      : {q2_reasons}")
        print(f"Commission Paid        : ${total_comm:,.2f} (plus ${SPREAD_PER_OZ:.2f}/oz spread embedded)")


def _print_suggested_tweaks(
    oos_metrics: dict,
    oos_trades: list[TradeRecord],
    is_metrics: dict,
    params: StrategyParams,
) -> None:
    """Print targeted parameter tweaks when Out-of-Sample Profit Factor < 1.4."""
    print(f"\n{'=' * 68}")
    print(" SUGGESTED PARAMETER TWEAKS (OOS Profit Factor < 1.40)")
    print(f"{'=' * 68}")

    if not oos_trades:
        print("- Zero Out-of-Sample trades triggered. Consider relaxing ADX or pullback filters.")
        return

    sl0_losses = sum(1 for t in oos_trades if not t.tp1_hit and t.q2_exit_reason == "SL0")
    be_stops = sum(1 for t in oos_trades if t.tp1_hit and t.q2_exit_reason == "BE_STOP")
    hard_flats = sum(1 for t in oos_trades if t.q2_exit_reason == "HARD_FLAT")
    longs = [t for t in oos_trades if t.direction == 1]
    shorts = [t for t in oos_trades if t.direction == -1]
    long_pnl = sum(t.net_pnl for t in longs)
    short_pnl = sum(t.net_pnl for t in shorts)

    print(
        f"Diagnostics -> OOS PF={oos_metrics['profit_factor']:.2f} (IS PF={is_metrics['profit_factor']:.2f}), "
        f"SL0 stops={sl0_losses}/{len(oos_trades)}, BE stops={be_stops}/{len(oos_trades)}, "
        f"Hard Flats={hard_flats}, Long PnL=${long_pnl:+.2f}, Short PnL=${short_pnl:+.2f}."
    )
    print("Recommended parameter adjustments to test on a new validation split:")
    tweaks: list[str] = []
    tp1_be_r = params.tp1_close_frac * (params.tp1_atr_mult / params.sl_atr_mult)
    tp2_full_r = tp1_be_r + (1.0 - params.tp1_close_frac) * (params.tp2_atr_mult / params.sl_atr_mult)
    if oos_metrics["tp1_win_rate"] < 72.0:
        tweaks.append(
            f"Boost TP1 hit rate above 72% (OOS={oos_metrics['tp1_win_rate']:.2f}%): test tightening "
            f"TP1_ATR_MULT (0.55-0.65) or relaxing MIN_BODY_ATR_MULT (from {MIN_BODY_ATR_MULT:.2f} -> 0.15-0.20)."
        )
    else:
        tweaks.append(
            f"Improve reward-to-risk vs SL ({params.sl_atr_mult:.2f}xATR): TP1={params.tp1_atr_mult:.2f}xATR "
            f"({int(params.tp1_close_frac*100)}%) yields ~{tp1_be_r:.2f}R on BE-stopped trades and ~{tp2_full_r:.2f}R "
            f"on full TP2 wins; test raising TP2_ATR_MULT or widening trailing BE trigger."
        )
    if sl0_losses >= len(oos_trades) * 0.30:
        tweaks.append(
            f"Reduce initial SL0 stop-outs ({sl0_losses}/{len(oos_trades)} OOS): test raising ADX_MIN_THRESHOLD "
            f"(from {ADX_MIN_THRESHOLD:.0f} -> 25) or restricting NY late-hour entries to [07:00, 16:00) UTC."
        )
    if (long_pnl < 0 and short_pnl > 0) or (short_pnl < 0 and long_pnl > 0):
        tweaks.append(
            "Directional asymmetry observed vs. H1 200-EMA: test steeper H1 EMA slope threshold or "
            "require Close > EMA200 on H1 for at least 2 consecutive H1 closes."
        )
    if hard_flats > 0:
        tweaks.append(
            f"Hard flats triggered ({hard_flats}x at {HARD_FLAT_HOUR_UTC:02d}:00 UTC): test ending new entries "
            f"at 16:00 UTC so open trades have >= 2 hours before rollover flat."
        )

    for idx, msg in enumerate(tweaks, 1):
        print(f"{idx}. {msg}")


def optimize_in_sample(
    df_is: pd.DataFrame,
) -> tuple[StrategyParams, list[TradeRecord], np.ndarray, dict, str]:
    """Grid-search strictly on In-Sample data and return top parameter set."""
    all_results: list[tuple[StrategyParams, list[TradeRecord], np.ndarray, dict]] = []
    combos = itertools.product(
        GRID_SL_ATR_MULTS,
        GRID_TP1_ATR_MULTS,
        GRID_TP1_CLOSE_FRACS,
        GRID_TP2_ATR_MULTS,
        GRID_EMA_SLOW_PERIODS,
        GRID_PULLBACK_LOOKBACKS,
    )
    for sl_m, tp1_m, tp1_frac, tp2_m, ema_slow, lb in combos:
        params = StrategyParams(
            sl_atr_mult=sl_m,
            tp1_atr_mult=tp1_m,
            tp1_close_frac=tp1_frac,
            tp2_atr_mult=tp2_m,
            ema_slow_period=ema_slow,
            pullback_lookback=lb,
        )
        trades, eq = run_backtest(df_is, params=params, initial_equity=INITIAL_EQUITY)
        metrics = compute_metrics(trades, eq, df_is, initial_equity=INITIAL_EQUITY)
        all_results.append((params, trades, eq, metrics))

    strict = [
        r for r in all_results
        if r[3]["total_trades"] >= MIN_IS_TRADES_TARGET and r[3]["tp1_win_rate"] >= MIN_IS_TP1_WIN_RATE
    ]
    if strict:
        winner = max(strict, key=lambda r: (r[3]["profit_factor"], r[3]["net_return_pct"]))
        note = (
            f"Strict filter matched {len(strict)}/{len(all_results)} combinations "
            f"(>= {MIN_IS_TRADES_TARGET} IS trades & >= {MIN_IS_TP1_WIN_RATE:.0f}% TP1 Win Rate)."
        )
        return winner[0], winner[1], winner[2], winner[3], note

    max_obs_trades = max(r[3]["total_trades"] for r in all_results)
    tp1_only = [
        r for r in all_results
        if r[3]["total_trades"] >= 30 and r[3]["tp1_win_rate"] >= MIN_IS_TP1_WIN_RATE
    ]
    if tp1_only:
        winner = max(tp1_only, key=lambda r: (r[3]["profit_factor"], r[3]["total_trades"]))
        note = (
            f"0/{len(all_results)} combinations reached >= {MIN_IS_TRADES_TARGET} IS trades on this "
            f"{all_results[0][3]['weeks']:.2f}-week IS window (max observed = {max_obs_trades} trades). "
            f"Fallback selected top IS Profit Factor among {len(tp1_only)} combinations with "
            f">= 30 IS trades & TP1 Win Rate >= {MIN_IS_TP1_WIN_RATE:.0f}%."
        )
        return winner[0], winner[1], winner[2], winner[3], note

    winner = max(all_results, key=lambda r: (r[3]["profit_factor"], r[3]["tp1_win_rate"]))
    note = (
        f"0/{len(all_results)} combinations met strict IS filters (max trades = {max_obs_trades}); "
        f"fallback selected highest IS Profit Factor overall."
    )
    return winner[0], winner[1], winner[2], winner[3], note


def _print_comparison_table(is_metrics: dict, oos_metrics: dict) -> None:
    """Print side-by-side In-Sample vs Out-of-Sample summary table."""
    is_pf = f"{is_metrics['profit_factor']:.2f}" if math.isfinite(is_metrics["profit_factor"]) else "inf"
    oos_pf = f"{oos_metrics['profit_factor']:.2f}" if math.isfinite(oos_metrics["profit_factor"]) else "inf"
    print(f"\n{'=' * 68}")
    print(" IN-SAMPLE vs. OUT-OF-SAMPLE PERFORMANCE TABLE")
    print(f"{'=' * 68}")
    print(f"{'Metric':<28} | {'In-Sample (70%)':>16} | {'Out-of-Sample (30%)':>18}")
    print(f"{'-' * 28}-+-{'-' * 16}-+-{'-' * 18}")
    rows = [
        ("Total Trades", f"{is_metrics['total_trades']}", f"{oos_metrics['total_trades']}"),
        ("Trades per Week", f"{is_metrics['trades_per_week']:.2f}", f"{oos_metrics['trades_per_week']:.2f}"),
        ("TP1 Win Rate %", f"{is_metrics['tp1_win_rate']:.2f}%", f"{oos_metrics['tp1_win_rate']:.2f}%"),
        ("Full TP2 Win Rate %", f"{is_metrics['tp2_win_rate']:.2f}%", f"{oos_metrics['tp2_win_rate']:.2f}%"),
        ("Profit Factor", is_pf, oos_pf),
        ("Net Return %", f"{is_metrics['net_return_pct']:+.2f}%", f"{oos_metrics['net_return_pct']:+.2f}%"),
        ("Max Drawdown %", f"{is_metrics['max_drawdown_pct']:.2f}%", f"{oos_metrics['max_drawdown_pct']:.2f}%"),
    ]
    for label, v_is, v_oos in rows:
        print(f"{label:<28} | {v_is:>16} | {v_oos:>18}")


def main() -> None:
    m5_raw, h1_warmup, data_source = load_market_data()
    df = compute_indicators(m5_raw, h1_warmup=h1_warmup)

    split_idx = int(len(df) * IN_SAMPLE_RATIO)
    df_is = df.iloc[:split_idx]
    df_oos = df.iloc[split_idx:]

    print("XAUUSD 5-Minute Backtest Report (IS Grid Optimization -> OOS Validation)")
    print(f"Data Source            : {data_source}")
    print(f"Total M5 Bars (UTC)    : {len(df)} ({df.index[0]} -> {df.index[-1]})")
    print(
        f"Active Filters         : Session=[{SESSION_START_HOUR_UTC:02d}:00, {SESSION_END_HOUR_UTC:02d}:00) UTC Mon-Fri, "
        f"HardFlat={HARD_FLAT_HOUR_UTC:02d}:00 UTC, ADX(14)>={ADX_MIN_THRESHOLD:.0f}, "
        f"H1_slope={HTF_SLOPE_LOOKBACK}h, body>={MIN_BODY_ATR_MULT:.2f}xATR"
    )
    print(f"Cost Model             : ${SPREAD_PER_OZ:.2f}/oz spread + ${COMMISSION_RT_PER_OZ:.2f}/oz RT comm = ${SPREAD_PER_OZ + COMMISSION_RT_PER_OZ:.2f}/oz (${(SPREAD_PER_OZ + COMMISSION_RT_PER_OZ) * CONTRACT_SIZE:.2f}/lot)")
    print(f"BE Buffer after TP1    : +${BE_BUFFER_PER_OZ:.2f}/oz | Risk/Trade: {RISK_PER_TRADE * 100:.1f}%")

    win_params, is_trades, is_eq, is_metrics, grid_note = optimize_in_sample(df_is)
    print(f"\n{'=' * 68}")
    print(" IN-SAMPLE GRID SELECTION RESULT")
    print(f"{'=' * 68}")
    print(f"Selection Status       : {grid_note}")
    print(
        f"Winning Parameters     : SL={win_params.sl_atr_mult}xATR, TP1={win_params.tp1_atr_mult}xATR "
        f"(close {int(win_params.tp1_close_frac*100)}%), TP2={win_params.tp2_atr_mult}xATR "
        f"(close {int(round((1-win_params.tp1_close_frac)*100))}%), "
        f"EMA({EMA_FAST_PERIOD}/{win_params.ema_slow_period}), pullback_lookback={win_params.pullback_lookback}"
    )

    _print_segment_report("IN-SAMPLE (70%) - SELECTED SET", is_metrics, is_trades)

    oos_trades, oos_eq = run_backtest(df_oos, params=win_params, initial_equity=INITIAL_EQUITY)
    oos_metrics = compute_metrics(oos_trades, oos_eq, df_oos, initial_equity=INITIAL_EQUITY)
    _print_segment_report("OUT-OF-SAMPLE (30%) - UNTOUCHED VERIFICATION", oos_metrics, oos_trades)

    _print_comparison_table(is_metrics, oos_metrics)

    if oos_metrics["profit_factor"] < 1.4:
        _print_suggested_tweaks(oos_metrics, oos_trades, is_metrics, win_params)


if __name__ == "__main__":
    main()

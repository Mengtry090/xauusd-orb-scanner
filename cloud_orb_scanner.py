"""Cloud-Ready XAUUSD 5-Minute Multi-Session ORB Scanner -> Direct Telegram.

Supports single-pass execution (`--once` for GitHub Actions cron), continuous
loop execution (`--loop` for local testing), and `--dry-run` verification.
Pulls live real-time Spot `XAU/USD` 5m candles from Twelve Data when
`TWELVEDATA_API_KEY` is configured (falling back to `yfinance` `GC=F`/`MGC=F`),
evaluates Asian, London, and New York Opening Range Breakouts on confirmed closed bars,
tracks deduplication state in `scanner_state.json`, and sends HTML alerts
directly to the Telegram Bot API.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import logging
import math
import os
import signal
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import httpx
import numpy as np
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
STATE_PATH = BASE_DIR / "scanner_state.json"
TRADE_HISTORY_PATH = BASE_DIR / "trade_history.json"

TELEGRAM_API_BASE = "https://api.telegram.org"
TWELVEDATA_API_URL = "https://api.twelvedata.com/time_series"
TWELVEDATA_PRICE_URL = "https://api.twelvedata.com/price"
TWELVEDATA_SYMBOL = "XAU/USD"
TWELVEDATA_INTERVAL = "5min"
TWELVEDATA_OUTPUTSIZE = 500
GITHUB_REPO = "Mengtry090/xauusd-orb-scanner"
TICKER_CANDIDATES = ("GC=F", "MGC=F")
YF_PERIOD = "5d"
YF_INTERVAL = "5m"
WAKE_OFFSET_SECONDS = 3
SIGNAL_MAX_AGE_MINUTES = 45

# Strategy parameters matching backtest_multisession_orb.py & xauusd_5m_scalper.pine
ATR_PERIOD = 14
USE_EMA_FILTER = True
EMA_PERIOD = 200
MIN_ORB_ATR_MULT = 0.5
MAX_ORB_ATR_MULT = 3.0
CONFIRM_BARS = 1
BREAKOUT_BUFFER_ATR_MULT = 0.10
SL_ATR_MULT = 1.25
TP_ATR_MULT = 2.50
BE_TRIGGER_R = 1.0
MAX_SPIKE_ATR_MULT = 3.0
MIN_CLOSE_STRENGTH = 0.65
MAX_TRADES_PER_SESSION = 2
MAX_CONSECUTIVE_SL_PER_SESSION = 2
MIN_ORB_BARS = 4
HARD_FLAT_MINUTES = 20 * 60 + 55  # 20:55 UTC

# Active sessions (Mon-Fri UTC):
# (name, orb_start_min, orb_end_min, trade_start_min, trade_end_min) in UTC
ACTIVE_SESSIONS = (
    ("Asian", 0 * 60, 0 * 60 + 30, 0 * 60 + 30, 6 * 60 + 30),
    ("London", 7 * 60, 7 * 60 + 30, 7 * 60 + 30, 13 * 60),
    ("NY", 13 * 60 + 30, 14 * 60, 14 * 60, 20 * 60 + 30),
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logging.getLogger("yfinance").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("cloud_orb_scanner")

_STOP_REQUESTED = False


def _handle_stop_signal(signum: int, _frame: Any) -> None:
    """Handle SIGINT/SIGTERM for graceful shutdown in --loop mode."""
    global _STOP_REQUESTED
    logger.info("Received signal %s; stopping scanner...", signum)
    _STOP_REQUESTED = True


@dataclass(frozen=True)
class ORBSignal:
    """Confirmed 5-minute ORB breakout signal."""

    session: str
    direction: str  # "BUY" or "SELL"
    bar_time: pd.Timestamp
    entry: float
    sl: float
    tp: float
    orb_high: float
    orb_low: float
    atr14: float

    @property
    def key(self) -> str:
        """Unique idempotency key for deduplication across GitHub Action runs."""
        return f"{self.bar_time.strftime('%Y-%m-%dT%H:%M:%SZ')}|{self.session}|{self.direction}"

    def format_telegram_html(self) -> str:
        """Format alert cleanly as Telegram HTML with BUY/SELL emojis."""
        emoji = "🟢" if self.direction == "BUY" else "🔴"
        ts_str = self.bar_time.strftime("%Y-%m-%d %H:%M UTC")
        return "\n".join(
            [
                f"{emoji} <b>XAUUSD 5m ORB {html.escape(self.direction)}</b>",
                "",
                f"• <b>Session:</b> <code>{html.escape(self.session)}</code>",
                f"• <b>Entry:</b> <code>{self.entry:.2f}</code>",
                f"• <b>SL:</b> <code>{self.sl:.2f}</code>",
                f"• <b>TP:</b> <code>{self.tp:.2f}</code>",
                f"• <b>ORB High:</b> <code>{self.orb_high:.2f}</code>",
                f"• <b>ORB Low:</b> <code>{self.orb_low:.2f}</code>",
                f"• <b>ATR(14):</b> <code>{self.atr14:.2f}</code>",
                f"• <b>Time:</b> <code>{html.escape(ts_str)}</code>",
            ]
        )


def _load_env_file() -> None:
    """Load local .env file if present without overriding container env vars."""
    if ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH, override=False)


def _get_telegram_config() -> tuple[str, str]:
    """Read TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from env (falling back to .env)."""
    _load_env_file()
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    return bot_token, chat_id


def _get_twelvedata_api_key() -> str:
    """Read optional TWELVEDATA_API_KEY from env (falling back to .env)."""
    _load_env_file()
    return os.getenv("TWELVEDATA_API_KEY", "").strip()


def _get_github_token() -> str:
    """Read optional GITHUB_TOKEN (or GH_TOKEN) from env (falling back to .env)."""
    _load_env_file()
    return (os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN") or "").strip()


def _floor_to_5m(ts: pd.Timestamp) -> pd.Timestamp:
    """Floor a UTC timestamp to its 5-minute candle open boundary."""
    return ts.floor("5min")


def _fetch_twelvedata_m5_candles(api_key: str, now_ts: pd.Timestamp) -> pd.DataFrame:
    """Fetch real-time 5m Spot XAU/USD candles from Twelve Data sorted ascending UTC."""
    params = {
        "symbol": TWELVEDATA_SYMBOL,
        "interval": TWELVEDATA_INTERVAL,
        "outputsize": TWELVEDATA_OUTPUTSIZE,
        "timezone": "UTC",
        "apikey": api_key,
    }
    with httpx.Client(timeout=15.0) as client:
        resp = client.get(TWELVEDATA_API_URL, params=params)
        resp.raise_for_status()
        payload = resp.json()

    if payload.get("status") != "ok" or not payload.get("values"):
        msg = payload.get("message") or payload.get("code") or str(payload)
        raise RuntimeError(f"Twelve Data API error: {msg}")

    df = pd.DataFrame(payload["values"])
    required = ["datetime", "open", "high", "low", "close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in Twelve Data response: {missing}")

    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df = df.set_index("datetime")
    df = df.rename(
        columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
    )
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    for col in ("Open", "High", "Low", "Close", "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df["Volume"] = df["Volume"].fillna(0.0).astype(float)

    # Real-time Spot feed: drop only the currently forming 5-minute candle
    current_open = _floor_to_5m(now_ts)
    df = df[df.index < current_open]
    if len(df) < ATR_PERIOD + 5:
        raise RuntimeError(f"Insufficient closed Twelve Data bars: {len(df)}")
    return df


def _normalize_yf_df(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance DataFrame columns and UTC index."""
    if raw.empty:
        return raw
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns={c: str(c).strip().capitalize() for c in df.columns})
    required = ["Open", "High", "Low", "Close", "Volume"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing column {col} in market feed")
    df = df[required].copy()

    idx = pd.to_datetime(df.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    df.index = idx
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df["Volume"] = df["Volume"].fillna(0.0).astype(float)
    for col in ("Open", "High", "Low", "Close"):
        df[col] = df[col].astype(float)
    return df


def fetch_closed_m5_candles(
    tickers: tuple[str, ...] = TICKER_CANDIDATES,
    now_utc: Optional[datetime] = None,
) -> tuple[pd.DataFrame, str]:
    """Fetch closed 5m Gold candles (Twelve Data Spot XAU/USD primary, yfinance fallback)."""
    now_ts = pd.Timestamp(now_utc or datetime.now(timezone.utc))
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    else:
        now_ts = now_ts.tz_convert("UTC")

    last_error: Optional[Exception] = None
    td_api_key = _get_twelvedata_api_key()
    if td_api_key:
        try:
            df_td = _fetch_twelvedata_m5_candles(td_api_key, now_ts)
            return df_td, "XAU/USD (Twelve Data)"
        except Exception as exc:
            last_error = exc
            logger.warning(
                "Twelve Data XAU/USD fetch failed (%s); falling back to yfinance", exc
            )

    for ticker in tickers:
        try:
            raw = yf.download(
                ticker,
                period=YF_PERIOD,
                interval=YF_INTERVAL,
                progress=False,
                auto_adjust=False,
            )
            df = _normalize_yf_df(raw)
            if df.empty or len(df) < ATR_PERIOD + 5:
                continue

            # Exclude any bar whose 5m candle window has not closed
            df = df[(df.index + pd.Timedelta(minutes=5)) <= now_ts]
            if df.empty:
                continue

            # Yahoo CME futures (GC=F / MGC=F) have ~10m delay and continue updating
            # the newest bar until ~15m old (or Volume == 0 while forming). Drop it
            # so only immutable closed bars are evaluated.
            while len(df) > 1:
                last_idx = df.index[-1]
                last_vol = float(df["Volume"].iloc[-1])
                age = now_ts - last_idx
                if age < pd.Timedelta(minutes=15) or (
                    last_vol == 0.0 and age < pd.Timedelta(minutes=30)
                ):
                    df = df.iloc[:-1]
                else:
                    break

            if len(df) >= ATR_PERIOD + 5:
                return df, f"{ticker} (yfinance)"
        except Exception as exc:
            last_error = exc
            logger.warning("Feed fetch failed for %s: %s", ticker, exc)

    raise RuntimeError(f"All 5m Gold feeds failed ({tickers}): {last_error}")


def prepare_indicators_and_ranges(df: pd.DataFrame) -> pd.DataFrame:
    """Compute 14-period Wilder ATR, 200-period EMA, and Asian/London/NY Opening Ranges."""
    out = df.copy()
    prev_close = out["Close"].shift(1)
    tr = pd.concat(
        [
            out["High"] - out["Low"],
            (out["High"] - prev_close).abs(),
            (out["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr14"] = tr.ewm(
        alpha=1.0 / ATR_PERIOD, adjust=False, min_periods=ATR_PERIOD
    ).mean()
    out["ema200"] = out["Close"].ewm(
        span=EMA_PERIOD, adjust=False, min_periods=EMA_PERIOD
    ).mean()

    mins = out.index.hour * 60 + out.index.minute
    out["mins"] = mins
    out["is_weekday"] = out.index.day_of_week < 5
    dates = pd.Series(out.index.date, index=out.index)

    for name, or_start, or_end, _, _ in ACTIVE_SESSIONS:
        mask = (mins >= or_start) & (mins < or_end) & out["is_weekday"]
        if mask.any():
            grouped = out[mask].groupby(out.index[mask].date).agg(
                or_high=("High", "max"),
                or_low=("Low", "min"),
                or_cnt=("Close", "count"),
            )
            grouped = grouped[grouped["or_cnt"] >= MIN_ORB_BARS]
            out[f"{name}_or_high"] = dates.map(grouped["or_high"]).to_numpy()
            out[f"{name}_or_low"] = dates.map(grouped["or_low"]).to_numpy()
        else:
            out[f"{name}_or_high"] = np.nan
            out[f"{name}_or_low"] = np.nan

    return out


def _parse_utc_timestamp(raw: Any) -> Optional[pd.Timestamp]:
    """Parse a timestamp value into a timezone-aware UTC pandas Timestamp."""
    if not raw:
        return None
    try:
        ts = pd.Timestamp(raw)
        if pd.isna(ts):
            return None
        if ts.tzinfo is None:
            return ts.tz_localize("UTC")
        return ts.tz_convert("UTC")
    except Exception:
        return None


def _empty_state() -> dict[str, Any]:
    """Return clean initial state dictionary."""
    return {
        "sent_signals": [],
        "session_directions": {},
        "active_trade": None,
        "last_state_bar": None,
        "sl_streak": {"date": None, "count": 0, "paused_session": None},
        "last_daily_recap_date": None,
        "last_weekly_recap_date": None,
        "manual_paused": False,
        "last_scan_utc": None,
    }


def _normalize_state_dict(data: Any) -> Optional[dict[str, Any]]:
    """Validate and merge a parsed state JSON object into the default schema."""
    if not isinstance(data, dict):
        return None
    base = _empty_state()
    base.update(data)
    base["manual_paused"] = bool(base.get("manual_paused", False))
    if base.get("active_trade") is None and isinstance(data.get("position"), dict):
        base["active_trade"] = data["position"]
    streak = base.get("sl_streak")
    if not isinstance(streak, dict):
        base["sl_streak"] = {"date": None, "count": 0, "paused_session": None}
    else:
        base["sl_streak"] = {
            "date": streak.get("date"),
            "count": int(streak.get("count") or 0),
            "paused_session": streak.get("paused_session"),
        }
    return base


def load_state(path: Path = STATE_PATH) -> dict[str, Any]:
    """Load persisted state JSON if present."""
    if not path.exists():
        return _empty_state()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        normalized = _normalize_state_dict(data)
        return normalized if normalized is not None else _empty_state()
    except Exception as exc:
        logger.warning("Could not parse %s (%s); starting fresh state", path, exc)
        return _empty_state()


def save_state(state: dict[str, Any], path: Path = STATE_PATH) -> bool:
    """Persist state to disk only if contents changed; return True if written."""
    streak = state.get("sl_streak")
    norm_streak = (
        {
            "date": streak.get("date"),
            "count": int(streak.get("count") or 0),
            "paused_session": streak.get("paused_session"),
        }
        if isinstance(streak, dict)
        else {"date": None, "count": 0, "paused_session": None}
    )
    normalized = {
        "sent_signals": sorted(set(state.get("sent_signals", [])))[-500:],
        "session_directions": {
            k: state["session_directions"][k]
            for k in sorted(state.get("session_directions", {}).keys())[-60:]
        },
        "active_trade": state.get("active_trade"),
        "last_state_bar": state.get("last_state_bar"),
        "sl_streak": norm_streak,
        "last_daily_recap_date": state.get("last_daily_recap_date"),
        "last_weekly_recap_date": state.get("last_weekly_recap_date"),
        "manual_paused": bool(state.get("manual_paused", False)),
        "last_scan_utc": state.get("last_scan_utc"),
    }
    new_json = json.dumps(normalized, indent=2) + "\n"
    if path.exists():
        try:
            if path.read_text(encoding="utf-8") == new_json:
                return False
        except OSError:
            pass

    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(new_json, encoding="utf-8")
    tmp_path.replace(path)
    return True


def _normalize_trade_history(data: Any) -> Optional[list[dict[str, Any]]]:
    """Validate and normalize parsed trade_history.json payload into a list of dicts."""
    if isinstance(data, dict) and isinstance(data.get("trades"), list):
        items = data["trades"]
    elif isinstance(data, list):
        items = data
    else:
        return None
    return [dict(item) for item in items if isinstance(item, dict)]


def load_trade_history(path: Path = TRADE_HISTORY_PATH) -> list[dict[str, Any]]:
    """Load persisted closed trade history JSON if present."""
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        normalized = _normalize_trade_history(data)
        return normalized if normalized is not None else []
    except Exception as exc:
        logger.warning("Could not parse %s (%s); starting empty trade history", path, exc)
        return []


def save_trade_history(
    history: list[dict[str, Any]],
    path: Path = TRADE_HISTORY_PATH,
) -> bool:
    """Persist closed trade history to disk only if contents changed."""
    new_json = json.dumps(history, indent=2) + "\n"
    if path.exists():
        try:
            if path.read_text(encoding="utf-8") == new_json:
                return False
        except OSError:
            pass

    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(new_json, encoding="utf-8")
    tmp_path.replace(path)
    return True


def _trade_dedup_key(trade: dict[str, Any]) -> tuple[str, str, str]:
    """Return idempotency key for a closed trade record."""
    return (
        str(trade.get("entry_time") or trade.get("bar_time") or ""),
        str(trade.get("session") or ""),
        str(trade.get("direction") or "").upper(),
    )


def append_closed_trades(
    history: list[dict[str, Any]],
    closed_trades: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Append unseen closed trade records; returns (updated_history, newly_added)."""
    updated = list(history)
    seen = {_trade_dedup_key(t) for t in updated}
    added: list[dict[str, Any]] = []
    for trade in closed_trades:
        key = _trade_dedup_key(trade)
        if key not in seen:
            seen.add(key)
            updated.append(trade)
            added.append(trade)
    return updated, added


def _compute_trade_stats(trades: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate trade outcome metrics from closed trade records."""
    total = len(trades)
    wins = sum(1 for t in trades if str(t.get("result", "")).upper() == "TP")
    losses = sum(1 for t in trades if str(t.get("result", "")).upper() == "SL")
    flats = sum(1 for t in trades if str(t.get("result", "")).upper() == "FLAT")
    bes = sum(1 for t in trades if str(t.get("result", "")).upper() == "BE")

    pnls = [float(t.get("pnl_oz", 0.0)) for t in trades]
    rs = [float(t.get("r_multiple", 0.0)) for t in trades]
    gross_profit = sum(p for p in pnls if p > 0.0)
    gross_loss = abs(sum(p for p in pnls if p < 0.0))
    net_pnl_oz = sum(pnls)
    total_r = sum(rs)
    win_rate = (wins / total) * 100.0 if total > 0 else 0.0
    if gross_loss > 0.0:
        profit_factor: Optional[float] = gross_profit / gross_loss
    elif gross_profit > 0.0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0 if total > 0 else None

    return {
        "total": total,
        "wins": wins,
        "losses": losses,
        "flats": flats,
        "bes": bes,
        "win_rate": win_rate,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "profit_factor": profit_factor,
        "net_pnl_oz": net_pnl_oz,
        "total_r": total_r,
    }


def _update_active_trade(
    active_trade: Optional[dict[str, Any]],
    bar_ts: pd.Timestamp,
    bar_high: float,
    bar_low: float,
    bar_close: float,
    mins: int,
) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]], bool]:
    """Advance virtual trade state on a closed bar.

    Returns `(new_trade, closed_record, trade_updated)`. Handles SL/TP/Hard-Flat
    exits and auto-breakeven shift to `entry` when floating profit reaches `+1.0 R`.
    """
    if not isinstance(active_trade, dict):
        return None, None, False
    entry_ts = _parse_utc_timestamp(active_trade.get("bar_time") or active_trade.get("entry_time"))
    if entry_ts is None or bar_ts <= entry_ts:
        return active_trade, None, False

    direction = str(active_trade.get("direction", "BUY")).upper()
    session = str(active_trade.get("session", "?"))
    entry = float(active_trade["entry"])
    sl = float(active_trade["sl"])
    initial_sl = float(active_trade.get("initial_sl", sl))
    tp = float(active_trade["tp"])
    be_moved = bool(active_trade.get("be_moved", False))
    entry_date = str(active_trade.get("entry_date") or entry_ts.strftime("%Y-%m-%d"))
    bar_date = bar_ts.strftime("%Y-%m-%d")
    risk = abs(entry - initial_sl)

    result: Optional[str] = None
    exit_price: Optional[float] = None

    if bar_date > entry_date:
        # Missed EOD cutoff on entry_date; close immediately at first available close
        result, exit_price = "FLAT", bar_close
    elif direction == "BUY":
        if bar_low <= sl:
            result, exit_price = ("BE" if be_moved else "SL"), sl
        elif bar_high >= tp:
            result, exit_price = "TP", tp
        elif mins >= HARD_FLAT_MINUTES:
            result, exit_price = "FLAT", bar_close
    else:
        if bar_high >= sl:
            result, exit_price = ("BE" if be_moved else "SL"), sl
        elif bar_low <= tp:
            result, exit_price = "TP", tp
        elif mins >= HARD_FLAT_MINUTES:
            result, exit_price = "FLAT", bar_close

    if result is not None and exit_price is not None:
        sign = 1.0 if direction == "BUY" else -1.0
        pnl_oz = sign * (exit_price - entry)
        r_multiple = (pnl_oz / risk) if risk > 0.0 else 0.0

        logger.info(
            "Virtual trade closed (%s %s %s at %.2f | PnL=%+.2f/oz | %+.2fR)",
            result,
            direction,
            session,
            exit_price,
            pnl_oz,
            r_multiple,
        )
        closed_record = {
            "session": session,
            "direction": direction,
            "entry_time": entry_ts.isoformat(),
            "exit_time": bar_ts.isoformat(),
            "entry": entry,
            "sl": sl,
            "initial_sl": initial_sl,
            "tp": tp,
            "exit_price": exit_price,
            "result": result,
            "pnl_oz": round(pnl_oz, 2),
            "r_multiple": round(r_multiple, 2),
        }
        return None, closed_record, True

    # Auto-Breakeven: shift SL to entry once price reaches +1.0 R in favor
    if not be_moved and risk > 0.0:
        be_trigger = (
            entry + BE_TRIGGER_R * risk
            if direction == "BUY"
            else entry - BE_TRIGGER_R * risk
        )
        be_hit = (bar_high >= be_trigger) if direction == "BUY" else (bar_low <= be_trigger)
        if be_hit:
            updated_trade = dict(active_trade)
            updated_trade["initial_sl"] = initial_sl
            updated_trade["sl"] = entry
            updated_trade["be_moved"] = True
            logger.info(
                "Auto-Breakeven triggered (+%.1fR) for %s %s; SL moved %.2f -> %.2f",
                BE_TRIGGER_R,
                direction,
                session,
                sl,
                entry,
            )
            return updated_trade, None, True

    return active_trade, None, False


def _evaluate_orb_range_quality(
    orb_range: float,
    atr_val: float,
) -> tuple[bool, Optional[str]]:
    """Check whether ORB range lies within [MIN_ORB_ATR_MULT, MAX_ORB_ATR_MULT] * ATR.

    Returns `(is_valid, skip_reason)` where `skip_reason` is None when valid,
    or `'too_tight'` / `'too_wide'` / `'invalid_atr'`.
    """
    if not (
        math.isfinite(atr_val)
        and atr_val > 0.0
        and math.isfinite(orb_range)
        and orb_range > 0.0
    ):
        return False, "invalid_atr"
    if orb_range < MIN_ORB_ATR_MULT * atr_val:
        return False, "too_tight"
    if orb_range > MAX_ORB_ATR_MULT * atr_val:
        return False, "too_wide"
    return True, None


def _format_ema_status(latest_close: float, latest_ema: float) -> tuple[str, str]:
    """Return `(ema_value_str, ema_bias_str)` for Telegram HTML /status."""
    if not math.isfinite(latest_ema):
        return f"N/A (warming up &lt;{EMA_PERIOD} bars)", "Warming up (entries blocked)"
    ema_str = f"${latest_ema:.2f}"
    if latest_close > latest_ema:
        suffix = "BUY only" if USE_EMA_FILTER else "filter off"
        return ema_str, f"Bullish above ({suffix})"
    if latest_close < latest_ema:
        suffix = "SELL only" if USE_EMA_FILTER else "filter off"
        return ema_str, f"Bearish below ({suffix})"
    return ema_str, "Neutral at EMA200"


def evaluate_session_bars(
    df: pd.DataFrame,
    state: dict[str, Any],
    now_utc: Optional[datetime] = None,
    full_history: bool = False,
) -> tuple[list[ORBSignal], list[dict[str, Any]], bool]:
    """Evaluate closed M5 bars against open-position exits and Asian/London/NY ORB rules.

    Returns `(signals_to_send, closed_trades, state_changed)`.
    In `--once` mode (`full_history=False`), scans only bars strictly after
    `last_state_bar` within the current UTC day (or since an open trade's entry
    timestamp) so `scanner_state.json` only changes when a trade opens, moves to BE,
    or closes.
    """
    if len(df) < 2:
        return [], [], False

    now_ts = pd.Timestamp(now_utc or datetime.now(timezone.utc))
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    else:
        now_ts = now_ts.tz_convert("UTC")

    sent_set = set(state.get("sent_signals", []))
    sess_dirs: dict[str, list[str]] = {
        k: list(v) for k, v in state.get("session_directions", {}).items()
    }
    raw_streak = state.get("sl_streak")
    sl_streak: dict[str, Any] = (
        {
            "date": raw_streak.get("date"),
            "count": int(raw_streak.get("count") or 0),
            "paused_session": raw_streak.get("paused_session"),
        }
        if isinstance(raw_streak, dict)
        else {"date": None, "count": 0, "paused_session": None}
    )
    active_trade: Optional[dict[str, Any]] = state.get("active_trade")
    last_state_ts = _parse_utc_timestamp(state.get("last_state_bar"))
    today_str = now_ts.strftime("%Y-%m-%d")

    if full_history:
        start_idx = 1
    else:
        mask = df.index.strftime("%Y-%m-%d") == today_str
        if isinstance(active_trade, dict):
            entry_ts_open = _parse_utc_timestamp(
                active_trade.get("bar_time") or active_trade.get("entry_time")
            )
            if entry_ts_open is not None:
                mask = mask | (df.index > entry_ts_open)
        if last_state_ts is not None:
            mask = mask & (df.index > last_state_ts)
        if not mask.any():
            return [], [], False
        start_idx = int(np.argmax(mask))

    manual_paused = bool(state.get("manual_paused", False))
    signals: list[ORBSignal] = []
    closed_trades: list[dict[str, Any]] = []
    state_changed = False

    for k in range(start_idx, len(df)):
        bar_ts = df.index[k]
        bar_open = float(df["Open"].iloc[k])
        bar_high = float(df["High"].iloc[k])
        bar_low = float(df["Low"].iloc[k])
        bar_close = float(df["Close"].iloc[k])
        atr_val = float(df["atr14"].iloc[k])
        mins = int(df["mins"].iloc[k])
        is_wk = bool(df["is_weekday"].iloc[k])
        day_str = bar_ts.strftime("%Y-%m-%d")

        if sl_streak.get("date") != day_str:
            sl_streak = {"date": day_str, "count": 0, "paused_session": None}

        active_trade, closed_record, trade_updated = _update_active_trade(
            active_trade, bar_ts, bar_high, bar_low, bar_close, mins
        )
        if trade_updated:
            state["last_state_bar"] = bar_ts.isoformat()
            state_changed = True
        if closed_record is not None:
            closed_trades.append(closed_record)
            closed_entry_ts = _parse_utc_timestamp(closed_record.get("entry_time"))
            closed_day = (
                closed_entry_ts.strftime("%Y-%m-%d")
                if closed_entry_ts is not None
                else day_str
            )
            closed_sess_key = f"{closed_day}|{closed_record['session']}"
            if closed_record["result"] == "SL":
                if sl_streak.get("date") != closed_day:
                    sl_streak = {"date": closed_day, "count": 1, "paused_session": None}
                else:
                    sl_streak["count"] = int(sl_streak.get("count") or 0) + 1
                if sl_streak["count"] >= MAX_CONSECUTIVE_SL_PER_SESSION:
                    sl_streak["paused_session"] = closed_sess_key
                    logger.warning(
                        "Circuit breaker triggered (%d consecutive SLs); pausing %s until next session",
                        sl_streak["count"],
                        closed_sess_key,
                    )
            else:
                sl_streak["count"] = 0
                if sl_streak.get("paused_session") == closed_sess_key:
                    sl_streak["paused_session"] = None

        bar_range = bar_high - bar_low
        confirm_bars = max(1, int(CONFIRM_BARS))
        ema_val = (
            float(df["ema200"].iloc[k]) if "ema200" in df.columns else float("nan")
        )
        ema_ready = (not USE_EMA_FILTER) or math.isfinite(ema_val)
        if (
            not manual_paused
            and k >= confirm_bars
            and (full_history or day_str == today_str)
            and active_trade is None
            and is_wk
            and mins < HARD_FLAT_MINUTES
            and math.isfinite(atr_val)
            and atr_val > 0.0
            and ema_ready
            and bar_range > 0.0
            and bar_range <= MAX_SPIKE_ATR_MULT * atr_val
        ):
            for sess_name, _, _, tr_start, tr_end in ACTIVE_SESSIONS:
                if not (tr_start <= mins < tr_end):
                    continue

                orh = float(df[f"{sess_name}_or_high"].iloc[k])
                orl = float(df[f"{sess_name}_or_low"].iloc[k])
                if not (math.isfinite(orh) and math.isfinite(orl) and orh > orl):
                    break

                sess_key = f"{day_str}|{sess_name}"
                if sl_streak.get("paused_session") == sess_key:
                    break
                if sl_streak.get("paused_session"):
                    # Entered a new session after an earlier session's pause
                    sl_streak["paused_session"] = None
                    sl_streak["count"] = 0

                orb_range = orh - orl
                orb_rng_ok, _ = _evaluate_orb_range_quality(orb_range, atr_val)
                if not orb_rng_ok:
                    break

                used_list = sess_dirs.get(sess_key, [])
                if len(used_list) >= MAX_TRADES_PER_SESSION:
                    break
                used_dirs = set(used_list)

                brk_buf = max(0.0, float(BREAKOUT_BUFFER_ATR_MULT)) * atr_val
                buy_level = orh + brk_buf
                sell_level = orl - brk_buf
                recent_closes = [
                    float(df["Close"].iloc[k - i]) for i in range(confirm_bars)
                ]
                pre_streak_close = float(df["Close"].iloc[k - confirm_bars])

                long_streak_ok = all(c > buy_level for c in recent_closes) and (
                    pre_streak_close <= buy_level
                )
                short_streak_ok = all(c < sell_level for c in recent_closes) and (
                    pre_streak_close >= sell_level
                )

                long_close_pos = (bar_close - bar_low) / bar_range
                short_close_pos = (bar_high - bar_close) / bar_range
                ema_long_ok = (not USE_EMA_FILTER) or (bar_close > ema_val)
                ema_short_ok = (not USE_EMA_FILTER) or (bar_close < ema_val)

                raw_long = (
                    long_streak_ok
                    and (bar_close > bar_open)
                    and (long_close_pos >= MIN_CLOSE_STRENGTH)
                    and ema_long_ok
                )
                raw_short = (
                    short_streak_ok
                    and (bar_close < bar_open)
                    and (short_close_pos >= MIN_CLOSE_STRENGTH)
                    and ema_short_ok
                )

                direction: Optional[str] = None
                if raw_long and "BUY" not in used_dirs:
                    direction = "BUY"
                elif raw_short and not raw_long and "SELL" not in used_dirs:
                    direction = "SELL"

                if direction is not None:
                    sign = 1.0 if direction == "BUY" else -1.0
                    sl_px = bar_close - sign * (SL_ATR_MULT * atr_val)
                    tp_px = bar_close + sign * (TP_ATR_MULT * atr_val)
                    sig = ORBSignal(
                        session=sess_name,
                        direction=direction,
                        bar_time=bar_ts,
                        entry=bar_close,
                        sl=sl_px,
                        tp=tp_px,
                        orb_high=orh,
                        orb_low=orl,
                        atr14=atr_val,
                    )
                    if sig.key not in sent_set:
                        sent_set.add(sig.key)
                        sess_dirs.setdefault(sess_key, []).append(direction)
                        active_trade = {
                            "session": sess_name,
                            "direction": direction,
                            "bar_time": bar_ts.isoformat(),
                            "entry_date": day_str,
                            "entry": bar_close,
                            "sl": sl_px,
                            "initial_sl": sl_px,
                            "tp": tp_px,
                            "be_moved": False,
                            "orb_high": orh,
                            "orb_low": orl,
                            "atr14": atr_val,
                        }
                        state["last_state_bar"] = bar_ts.isoformat()
                        state_changed = True

                        if full_history or (now_ts - bar_ts) <= pd.Timedelta(
                            minutes=SIGNAL_MAX_AGE_MINUTES
                        ):
                            signals.append(sig)
                        else:
                            logger.warning(
                                "Recorded stale signal [%s] without sending (age > %sm)",
                                sig.key,
                                SIGNAL_MAX_AGE_MINUTES,
                            )
                break

    state["sent_signals"] = sorted(sent_set)
    state["session_directions"] = sess_dirs
    state["active_trade"] = active_trade
    state["sl_streak"] = sl_streak
    return signals, closed_trades, state_changed


def _build_entry_base_html(trade: dict[str, Any]) -> str:
    """Return original entry HTML from active_trade, or reconstruct it from fields."""
    saved = trade.get("base_html")
    if isinstance(saved, str) and saved.strip():
        return saved.strip()

    direction = str(trade.get("direction", "BUY")).upper()
    emoji = "🟢" if direction == "BUY" else "🔴"
    session = str(trade.get("session", "?"))
    entry = float(trade.get("entry", 0.0))
    sl = float(trade.get("sl", 0.0))
    tp = float(trade.get("tp", 0.0))
    entry_ts = _parse_utc_timestamp(trade.get("bar_time") or trade.get("entry_time"))
    ts_str = (
        entry_ts.strftime("%Y-%m-%d %H:%M UTC")
        if entry_ts is not None
        else str(trade.get("bar_time") or trade.get("entry_time") or "N/A")
    )

    lines = [
        f"{emoji} <b>XAUUSD 5m ORB {html.escape(direction)}</b>",
        "",
        f"• <b>Session:</b> <code>{html.escape(session)}</code>",
        f"• <b>Entry:</b> <code>{entry:.2f}</code>",
        f"• <b>SL:</b> <code>{sl:.2f}</code>",
        f"• <b>TP:</b> <code>{tp:.2f}</code>",
    ]
    if trade.get("orb_high") is not None:
        lines.append(f"• <b>ORB High:</b> <code>{float(trade['orb_high']):.2f}</code>")
    if trade.get("orb_low") is not None:
        lines.append(f"• <b>ORB Low:</b> <code>{float(trade['orb_low']):.2f}</code>")
    if trade.get("atr14") is not None:
        lines.append(f"• <b>ATR(14):</b> <code>{float(trade['atr14']):.2f}</code>")
    lines.append(f"• <b>Time:</b> <code>{html.escape(ts_str)}</code>")
    return "\n".join(lines)


def _format_duration_and_exit_time(
    entry_raw: Any,
    exit_raw: Any,
) -> tuple[str, str]:
    """Format hold duration and exit UTC timestamp string."""
    entry_ts = _parse_utc_timestamp(entry_raw)
    exit_ts = _parse_utc_timestamp(exit_raw)
    if entry_ts is not None and exit_ts is not None and exit_ts >= entry_ts:
        return _format_countdown(exit_ts - entry_ts), exit_ts.strftime("%Y-%m-%d %H:%M UTC")
    return "N/A", str(exit_raw or "N/A")


def format_open_signal_edit_html(
    active_trade: dict[str, Any],
    live_price: float,
) -> str:
    """Build updated HTML for an OPEN position's original Telegram signal message."""
    base_html = _build_entry_base_html(active_trade)
    lines = [
        ln for ln in base_html.splitlines()
        if not ln.startswith("• <b>Status:</b>")
    ]

    direction = str(active_trade.get("direction", "BUY")).upper()
    entry = float(active_trade.get("entry", 0.0))
    sl = float(active_trade.get("sl", 0.0))
    initial_sl = float(active_trade.get("initial_sl", sl))
    sign = 1.0 if direction == "BUY" else -1.0
    pnl_oz = sign * (live_price - entry)
    risk = abs(entry - initial_sl)
    r_mult = (pnl_oz / risk) if risk > 0.0 else 0.0

    pnl_sign = "+" if pnl_oz >= 0.0 else "-"
    be_note = " | 🛡️ SL moved to BE" if active_trade.get("be_moved") else ""
    status_line = (
        f"• <b>Status:</b> 🟡 <code>OPEN | Live: ${live_price:,.2f} | "
        f"Floating: {pnl_sign}${abs(pnl_oz):.2f} ({r_mult:+.2f} R){be_note}</code>"
    )
    lines.append(status_line)
    return "\n".join(lines)


def format_closed_signal_edit_html(
    closed_trade: dict[str, Any],
    active_trade: Optional[dict[str, Any]] = None,
) -> str:
    """Build final outcome HTML to edit the original entry Telegram message in place."""
    source_trade = dict(active_trade) if isinstance(active_trade, dict) else dict(closed_trade)
    base_html = _build_entry_base_html(source_trade)
    body_lines = [
        ln for ln in base_html.splitlines()[1:]
        if not ln.startswith("• <b>Status:</b>")
    ]

    result = str(closed_trade.get("result", "FLAT")).upper()
    outcome_label = (
        "✅ TP HIT"
        if result == "TP"
        else (
            "❌ SL HIT"
            if result == "SL"
            else ("🛡️ BE STOP" if result == "BE" else "⏹ HARD FLAT")
        )
    )
    direction = str(closed_trade.get("direction", "BUY")).upper()
    dir_emoji = "🟢" if direction == "BUY" else "🔴"
    header = f"{dir_emoji} <b>XAUUSD 5m ORB {html.escape(direction)} — {outcome_label}</b>"

    exit_px = float(closed_trade.get("exit_price", 0.0))
    pnl_oz = float(closed_trade.get("pnl_oz", 0.0))
    r_mult = float(closed_trade.get("r_multiple", 0.0))
    duration_str, exit_time_str = _format_duration_and_exit_time(
        closed_trade.get("entry_time"),
        closed_trade.get("exit_time"),
    )
    pnl_sign = "+" if pnl_oz >= 0.0 else "-"
    pnl_str = f"{pnl_sign}${abs(pnl_oz):.2f}/oz"
    r_str = f"{r_mult:+.2f}R"

    return "\n".join(
        [
            header,
            *body_lines,
            f"• <b>Status:</b> {outcome_label}",
            f"• <b>Exit Price:</b> <code>${exit_px:.2f}</code>",
            f"• <b>Hold Duration:</b> <code>{html.escape(duration_str)}</code> (<code>{html.escape(exit_time_str)}</code>)",
            f"• <b>Final PnL:</b> <code>{html.escape(pnl_str)} ({html.escape(r_str)})</code>",
        ]
    )


def format_exit_telegram_html(
    trade: dict[str, Any],
    history: list[dict[str, Any]],
) -> str:
    """Format a closed-trade Telegram HTML exit alert with live Win Rate."""
    result = str(trade.get("result", "FLAT")).upper()
    if result == "TP":
        header = "✅ <b>TP HIT — XAUUSD 5m ORB</b>"
    elif result == "SL":
        header = "❌ <b>SL HIT — XAUUSD 5m ORB</b>"
    elif result == "BE":
        header = "🛡️ <b>BE STOP — XAUUSD 5m ORB</b>"
    else:
        header = "⏹ <b>HARD FLAT — XAUUSD 5m ORB</b>"

    direction = str(trade.get("direction", "BUY")).upper()
    dir_emoji = "🟢" if direction == "BUY" else "🔴"
    session = str(trade.get("session", "?"))
    entry = float(trade.get("entry", 0.0))
    exit_px = float(trade.get("exit_price", 0.0))
    pnl_oz = float(trade.get("pnl_oz", 0.0))
    r_mult = float(trade.get("r_multiple", 0.0))

    duration_str, exit_time_str = _format_duration_and_exit_time(
        trade.get("entry_time"),
        trade.get("exit_time"),
    )

    pnl_sign = "+" if pnl_oz >= 0.0 else "-"
    pnl_str = f"{pnl_sign}${abs(pnl_oz):.2f}/oz"
    r_str = f"{r_mult:+.2f}R"

    stats = _compute_trade_stats(history)
    wr_str = f"{stats['win_rate']:.1f}% ({stats['wins']}W / {stats['losses']}L"
    if stats["bes"] > 0:
        wr_str += f" / {stats['bes']}BE"
    if stats["flats"] > 0:
        wr_str += f" / {stats['flats']}F"
    wr_str += ")"

    return "\n".join(
        [
            header,
            "",
            f"• <b>Direction:</b> {dir_emoji} <code>{html.escape(direction)}</code>",
            f"• <b>Session:</b> <code>{html.escape(session)}</code>",
            f"• <b>Entry:</b> <code>${entry:.2f}</code>",
            f"• <b>Exit:</b> <code>${exit_px:.2f}</code>",
            f"• <b>Duration:</b> <code>{html.escape(duration_str)}</code> (<code>{html.escape(exit_time_str)}</code>)",
            f"• <b>PnL:</b> <code>{html.escape(pnl_str)}</code>",
            f"• <b>R-Multiple:</b> <code>{html.escape(r_str)}</code>",
            f"• <b>Live Win Rate:</b> <code>{html.escape(wr_str)}</code>",
        ]
    )


def _resolve_telegram_credentials(
    bot_token: Optional[str] = None,
    chat_id: Optional[str] = None,
) -> tuple[str, str]:
    """Resolve Telegram bot token and chat ID from explicit args or env/.env."""
    env_token, env_chat_id = _get_telegram_config()
    resolved_token = (bot_token if bot_token is not None else env_token).strip()
    resolved_chat_id = (chat_id if chat_id is not None else env_chat_id).strip()
    if not resolved_token or not resolved_chat_id:
        raise RuntimeError(
            "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID in environment/.env"
        )
    return resolved_token, resolved_chat_id


def _post_telegram_method(
    method: str,
    payload: dict[str, Any],
    bot_token: str,
) -> tuple[int, dict[str, Any]]:
    """POST to a Telegram Bot API method and return (status_code, json_dict)."""
    url = f"{TELEGRAM_API_BASE}/bot{bot_token}/{method}"
    with httpx.Client(timeout=10.0) as client:
        resp = client.post(url, json=payload)
        try:
            data = resp.json()
        except ValueError:
            data = {"ok": False, "description": resp.text}
        return resp.status_code, data


def send_telegram_html(
    html_text: str,
    bot_token: Optional[str] = None,
    chat_id: Optional[str] = None,
    reply_to_message_id: Optional[int] = None,
) -> Optional[int]:
    """Send HTML alert via Telegram Bot API and return `result.message_id`."""
    resolved_token, resolved_chat_id = _resolve_telegram_credentials(bot_token, chat_id)
    payload: dict[str, Any] = {
        "chat_id": resolved_chat_id,
        "text": html_text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    if reply_to_message_id is not None:
        payload["reply_to_message_id"] = int(reply_to_message_id)
        payload["allow_sending_without_reply"] = True

    status_code, data = _post_telegram_method("sendMessage", payload, resolved_token)
    if status_code >= 400 or not data.get("ok", False):
        raise RuntimeError(
            f"Telegram API error ({status_code}): {data.get('description', data)}"
        )
    msg_id = data.get("result", {}).get("message_id")
    return int(msg_id) if msg_id is not None else None


def edit_telegram_html(
    message_id: int,
    html_text: str,
    chat_id: Optional[str] = None,
    bot_token: Optional[str] = None,
) -> bool:
    """Edit an existing Telegram HTML message in place via `editMessageText`.

    Ignores harmless `message is not modified` 400 responses and returns True if
    the message reflects the updated text (False on non-fatal edit errors).
    """
    resolved_token, resolved_chat_id = _resolve_telegram_credentials(bot_token, chat_id)
    payload: dict[str, Any] = {
        "chat_id": resolved_chat_id,
        "message_id": int(message_id),
        "text": html_text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    try:
        status_code, data = _post_telegram_method("editMessageText", payload, resolved_token)
    except Exception as exc:
        logger.warning("Telegram editMessageText failed for msg_id=%s: %s", message_id, exc)
        return False

    if data.get("ok", False):
        return True

    desc = str(data.get("description", ""))
    if status_code == 400 and "message is not modified" in desc.lower():
        return True

    logger.warning(
        "Telegram editMessageText rejected (%s) for msg_id=%s: %s",
        status_code,
        message_id,
        desc or data,
    )
    return False


def _describe_current_session_status(now_utc: datetime) -> str:
    """Return human-readable UTC session status string."""
    if now_utc.weekday() >= 5:
        return "Weekend (Markets Closed)"
    mins = now_utc.hour * 60 + now_utc.minute
    for name, or_s, or_e, tr_s, tr_e in ACTIVE_SESSIONS:
        if or_s <= mins < or_e:
            return f"{name} ORB Window ({or_s//60:02d}:{or_s%60:02d}-{or_e//60:02d}:{or_e%60:02d} UTC)"
        if tr_s <= mins < tr_e:
            return f"{name} Breakout Window ({tr_s//60:02d}:{tr_s%60:02d}-{tr_e//60:02d}:{tr_e%60:02d} UTC)"
    return "Inter-Session / Rollover Pause"


def _next_orb_window(now_utc: datetime) -> tuple[str, datetime]:
    """Return (session_name, start_datetime_utc) for the next Asian/London/NY ORB window."""
    for day_offset in range(0, 5):
        cand_date = (now_utc + timedelta(days=day_offset)).date()
        if cand_date.weekday() >= 5:
            continue
        for name, orb_s, _, _, _ in ACTIVE_SESSIONS:
            start_dt = datetime(
                cand_date.year,
                cand_date.month,
                cand_date.day,
                orb_s // 60,
                orb_s % 60,
                tzinfo=timezone.utc,
            )
            if start_dt > now_utc:
                return name, start_dt
    # Fallback (unreachable within 5 days, Mon-Fri always hits within <=3 days)
    return ACTIVE_SESSIONS[0][0], now_utc + timedelta(days=1)


def _format_countdown(delta: timedelta) -> str:
    """Format a positive timedelta cleanly as 'Xd Yh Zm' or 'Yh Zm'."""
    total_mins = max(0, int(math.ceil(delta.total_seconds() / 60.0)))
    days, rem_mins = divmod(total_mins, 24 * 60)
    hours, mins = divmod(rem_mins, 60)
    parts: list[str] = []
    if days > 0:
        parts.append(f"{days}d")
    if hours > 0 or days > 0:
        parts.append(f"{hours}h")
    parts.append(f"{mins}m")
    return " ".join(parts)


def _find_previous_orb_summary(df: pd.DataFrame) -> Optional[dict[str, Any]]:
    """Return summary dict of the most recent valid Asian/London/NY ORB session in df."""
    for k in range(len(df) - 1, -1, -1):
        if not bool(df["is_weekday"].iloc[k]):
            continue
        mins = int(df["mins"].iloc[k])
        for sess_name, _, _, tr_s, tr_e in ACTIVE_SESSIONS:
            if tr_s <= mins < tr_e:
                orh = float(df[f"{sess_name}_or_high"].iloc[k])
                orl = float(df[f"{sess_name}_or_low"].iloc[k])
                if math.isfinite(orh) and math.isfinite(orl) and orh > orl:
                    return {
                        "session": sess_name,
                        "date": df.index[k].strftime("%Y-%m-%d"),
                        "orb_high": orh,
                        "orb_low": orl,
                        "range": orh - orl,
                        "last_close": float(df["Close"].iloc[k]),
                    }
    return None


def _format_active_trade_line(active_trade: Optional[dict[str, Any]]) -> str:
    """Render current virtual position summary from scanner_state.json."""
    if not isinstance(active_trade, dict):
        return "<code>Flat (watching for breakout)</code>"
    direction = html.escape(str(active_trade.get("direction", "?")))
    sess = html.escape(str(active_trade.get("session", "?")))
    entry = float(active_trade.get("entry", 0.0))
    sl = float(active_trade.get("sl", 0.0))
    tp = float(active_trade.get("tp", 0.0))
    return (
        f"<code>{direction} ({sess}) @ {entry:.2f} | SL {sl:.2f} | TP {tp:.2f}</code>"
    )


def fetch_live_spot_price(now_utc: Optional[datetime] = None) -> tuple[float, str]:
    """Fetch real-time Spot XAU/USD price from Twelve Data, falling back to last closed bar."""
    td_api_key = _get_twelvedata_api_key()
    if td_api_key:
        try:
            params = {
                "symbol": TWELVEDATA_SYMBOL,
                "apikey": td_api_key,
            }
            with httpx.Client(timeout=10.0) as client:
                resp = client.get(TWELVEDATA_PRICE_URL, params=params)
                resp.raise_for_status()
                payload = resp.json()
            raw_price = payload.get("price")
            price = float(raw_price) if raw_price is not None else float("nan")
            if not (math.isfinite(price) and price > 0.0):
                msg = payload.get("message") or payload.get("code") or str(payload)
                raise RuntimeError(f"Twelve Data /price error: {msg}")
            return price, "XAU/USD (Twelve Data Live)"
        except Exception as exc:
            logger.warning(
                "Twelve Data /price failed (%s); falling back to latest closed candle",
                exc,
            )

    df_raw, active_ticker = fetch_closed_m5_candles(now_utc=now_utc)
    return float(df_raw["Close"].iloc[-1]), f"{active_ticker} (Last Closed)"


def _parse_state_freshness(state: dict[str, Any]) -> tuple[float, float, int]:
    """Return comparable (latest_activity_epoch, state_bar_epoch, sent_signals_count)."""
    sent = state.get("sent_signals") or []
    sent_count = len(sent) if isinstance(sent, list) else 0
    ts_raw = state.get("last_state_bar")
    if not ts_raw and sent_count > 0:
        ts_raw = str(sent[-1]).split("|", 1)[0]
    state_ts = _parse_utc_timestamp(ts_raw)
    scan_ts = _parse_utc_timestamp(state.get("last_scan_utc"))
    state_epoch = float(state_ts.timestamp()) if state_ts is not None else 0.0
    scan_epoch = float(scan_ts.timestamp()) if scan_ts is not None else 0.0
    return max(state_epoch, scan_epoch), state_epoch, sent_count


def _fetch_github_json(
    filename: str,
    repo: str = GITHUB_REPO,
    branch: str = "main",
) -> Optional[Any]:
    """Read a JSON file from GitHub via HTTPS without local CLI dependencies.

    Uses GitHub Contents API when ``GITHUB_TOKEN`` (or ``GH_TOKEN``) is set
    (required for private repositories and free of raw CDN lag), and falls back
    to ``raw.githubusercontent.com`` for public repositories.
    """
    token = _get_github_token()
    base_headers = {"User-Agent": "xauusd-orb-scanner"}
    raw_url = f"https://raw.githubusercontent.com/{repo}/{branch}/{filename}"

    try:
        with httpx.Client(timeout=10.0) as client:
            if token:
                api_url = f"https://api.github.com/repos/{repo}/contents/{filename}"
                api_headers = {
                    **base_headers,
                    "Accept": "application/vnd.github+json",
                    "Authorization": f"Bearer {token}",
                    "X-GitHub-Api-Version": "2022-11-28",
                }
                resp = client.get(api_url, params={"ref": branch}, headers=api_headers)
                if resp.status_code == 200:
                    payload = resp.json()
                    encoded = payload.get("content", "")
                    if encoded:
                        decoded = base64.b64decode(encoded).decode("utf-8")
                        return json.loads(decoded)
                logger.warning(
                    "GitHub Contents API returned HTTP %s for %s",
                    resp.status_code,
                    filename,
                )

            raw_headers = {**base_headers, "Cache-Control": "no-cache"}
            resp = client.get(raw_url, headers=raw_headers)
            if resp.status_code == 200:
                return resp.json()

            logger.warning(
                "Could not read GitHub %s (HTTP %s%s)",
                filename,
                resp.status_code,
                "; set GITHUB_TOKEN if repository is private" if not token else "",
            )
            return None
    except Exception as exc:
        logger.warning("GitHub %s sync failed (%s)", filename, exc)
        return None


def _fetch_github_state(
    repo: str = GITHUB_REPO,
    branch: str = "main",
) -> Optional[dict[str, Any]]:
    """Read scanner_state.json from GitHub via HTTPS."""
    data = _fetch_github_json("scanner_state.json", repo=repo, branch=branch)
    return _normalize_state_dict(data) if data is not None else None


def _fetch_github_trade_history(
    repo: str = GITHUB_REPO,
    branch: str = "main",
) -> Optional[list[dict[str, Any]]]:
    """Read trade_history.json from GitHub via HTTPS."""
    data = _fetch_github_json("trade_history.json", repo=repo, branch=branch)
    return _normalize_trade_history(data) if data is not None else None


def _push_github_file(
    filename: str,
    local_path: Path,
    commit_message: str,
    repo: str = GITHUB_REPO,
    branch: str = "main",
) -> bool:
    """Push a local JSON file to GitHub via the Contents API when GITHUB_TOKEN is set.

    Retries once on HTTP 409 (SHA conflict). Returns True on HTTP 200/201.
    """
    token = _get_github_token()
    if not token or not local_path.exists():
        return False

    try:
        raw_bytes = local_path.read_bytes()
    except OSError as exc:
        logger.warning("Could not read %s for GitHub push (%s)", local_path, exc)
        return False

    api_url = f"https://api.github.com/repos/{repo}/contents/{filename}"
    headers = {
        "User-Agent": "xauusd-orb-scanner",
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    encoded_content = base64.b64encode(raw_bytes).decode("ascii")

    try:
        with httpx.Client(timeout=15.0) as client:
            for attempt in range(2):
                sha: Optional[str] = None
                get_resp = client.get(api_url, params={"ref": branch}, headers=headers)
                if get_resp.status_code == 200:
                    meta = get_resp.json()
                    sha = meta.get("sha")
                    existing_b64 = (meta.get("content") or "").replace("\n", "")
                    if existing_b64 == encoded_content:
                        return False
                elif get_resp.status_code != 404:
                    logger.warning(
                        "GitHub GET %s returned HTTP %s before push",
                        filename,
                        get_resp.status_code,
                    )
                    return False

                payload: dict[str, Any] = {
                    "message": commit_message,
                    "content": encoded_content,
                    "branch": branch,
                }
                if sha:
                    payload["sha"] = sha

                put_resp = client.put(api_url, json=payload, headers=headers)
                if put_resp.status_code in (200, 201):
                    logger.info("Pushed %s to GitHub (%s@%s)", filename, repo, branch)
                    return True
                if put_resp.status_code == 409 and attempt == 0:
                    logger.warning("GitHub SHA conflict pushing %s; retrying once...", filename)
                    continue
                logger.warning(
                    "GitHub PUT %s failed (HTTP %s): %s",
                    filename,
                    put_resp.status_code,
                    put_resp.text[:200],
                )
                return False
    except Exception as exc:
        logger.warning("GitHub push for %s failed (%s)", filename, exc)
        return False
    return False


def _parse_history_freshness(history: list[dict[str, Any]]) -> tuple[int, float]:
    """Return comparable (trade_count, latest_exit_epoch) for history freshness."""
    if not history:
        return 0, 0.0
    last_ts = _parse_utc_timestamp(
        history[-1].get("exit_time") or history[-1].get("entry_time")
    )
    return len(history), float(last_ts.timestamp()) if last_ts is not None else 0.0


def _load_latest_trade_history(
    history_path: Path = TRADE_HISTORY_PATH,
    sync_github: bool = True,
) -> tuple[list[dict[str, Any]], str]:
    """Load the fresher trade history between local disk and GitHub (read-only)."""
    local_history = load_trade_history(history_path)
    if not sync_github:
        return local_history, "Local disk"

    remote_history = _fetch_github_trade_history()
    if remote_history is None:
        return local_history, "Local disk (GitHub unavailable)"

    if _parse_history_freshness(remote_history) >= _parse_history_freshness(local_history):
        return remote_history, f"GitHub ({GITHUB_REPO})"
    return local_history, "Local disk (synced)"


def _format_profit_factor(pf: Optional[float]) -> str:
    """Format profit factor value cleanly for Telegram HTML."""
    if pf is None:
        return "N/A"
    if math.isinf(pf):
        return "∞"
    return f"{pf:.2f}"


def _format_session_stats_lines(trades: list[dict[str, Any]]) -> list[str]:
    """Build By Session (Asian, London, NY) breakdown lines for /stats."""
    lines = ["", "<b>By Session:</b>"]
    for sess_name, _, _, _, _ in ACTIVE_SESSIONS:
        sess_trades = [
            t
            for t in trades
            if str(t.get("session", "")).strip().lower() == sess_name.lower()
        ]
        s = _compute_trade_stats(sess_trades)
        if s["total"] == 0:
            lines.append(
                f"• <b>{html.escape(sess_name)}:</b> "
                "<code>0 trades | 0W / 0L / 0BE | WR N/A | PF N/A | 0.00R</code>"
            )
        else:
            pf_str = _format_profit_factor(s["profit_factor"])
            flat_part = f" / {s['flats']}F" if s["flats"] > 0 else ""
            trade_lbl = "trade" if s["total"] == 1 else "trades"
            lines.append(
                f"• <b>{html.escape(sess_name)}:</b> "
                f"<code>{s['total']} {trade_lbl} | "
                f"{s['wins']}W / {s['losses']}L / {s['bes']}BE{flat_part} | "
                f"WR {s['win_rate']:.1f}% | PF {pf_str} | {s['total_r']:+.2f}R</code>"
            )
    return lines


def get_stats_html(
    history_path: Path = TRADE_HISTORY_PATH,
    sync_github: bool = True,
) -> str:
    """Return read-only Telegram HTML performance stats from trade_history.json."""
    trades, source = _load_latest_trade_history(history_path, sync_github=sync_github)
    stats = _compute_trade_stats(trades)
    session_lines = _format_session_stats_lines(trades)

    if stats["total"] == 0:
        return "\n".join(
            [
                "📊 <b>XAUUSD 5m ORB — Performance Stats</b>",
                "",
                "• <b>Total Closed Trades:</b> <code>0</code> (<code>0 TP | 0 SL | 0 FLAT</code>)",
                "• <b>Win Rate:</b> <code>N/A</code> | <b>Profit Factor:</b> <code>N/A</code>",
                "• <b>Net PnL:</b> <code>$0.00/oz (0.00R)</code>",
                f"• <b>Source:</b> <code>{html.escape(source)}</code>",
                *session_lines,
                "",
                "<i>No closed trades recorded yet. Stats will populate after the first trade hits TP, SL, or 20:55 UTC Hard Flat.</i>",
            ]
        )

    pf_str = _format_profit_factor(stats["profit_factor"])

    net_pnl = stats["net_pnl_oz"]
    pnl_sign = "+" if net_pnl >= 0.0 else "-"
    net_pnl_str = f"{pnl_sign}${abs(net_pnl):.2f}/oz ({stats['total_r']:+.2f}R)"

    be_part = f" | {stats['bes']} BE" if stats["bes"] > 0 else ""
    lines = [
        "📊 <b>XAUUSD 5m ORB — Performance Stats</b>",
        "",
        (
            f"• <b>Total Closed Trades:</b> <code>{stats['total']}</code> "
            f"(<code>{stats['wins']} TP | {stats['losses']} SL{be_part} | {stats['flats']} FLAT</code>)"
        ),
        f"• <b>Win Rate:</b> <code>{stats['win_rate']:.1f}%</code> | <b>Profit Factor:</b> <code>{pf_str}</code>",
        f"• <b>Net PnL:</b> <code>{html.escape(net_pnl_str)}</code>",
        f"• <b>Source:</b> <code>{html.escape(source)}</code>",
        *session_lines,
        "",
        "<b>Last 5 Closed Trades:</b>",
    ]

    for trade in reversed(trades[-5:]):
        res = str(trade.get("result", "FLAT")).upper()
        res_emoji = (
            "✅"
            if res == "TP"
            else ("❌" if res == "SL" else ("🛡️" if res == "BE" else "⏹"))
        )
        ts = _parse_utc_timestamp(trade.get("exit_time") or trade.get("entry_time"))
        date_str = ts.strftime("%Y-%m-%d") if ts is not None else str(trade.get("exit_time") or "?")[:10]
        sess = str(trade.get("session", "?"))
        direction = str(trade.get("direction", "?")).upper()
        r_val = float(trade.get("r_multiple", 0.0))
        lines.append(
            f"• {res_emoji} <code>{html.escape(date_str)}</code> | "
            f"<code>{html.escape(sess)}</code> <code>{html.escape(direction)}</code> | "
            f"<b>{html.escape(res)}</b> (<code>{r_val:+.2f}R</code>)"
        )

    return "\n".join(lines)


def _trade_utc_date(trade: dict[str, Any]) -> Optional[datetime.date]:
    """Return the UTC calendar date of a closed trade (using exit_time, fallback entry_time)."""
    ts = _parse_utc_timestamp(trade.get("exit_time") or trade.get("entry_time"))
    return ts.date() if ts is not None else None


def _parse_target_utc_date(raw_date: Optional[str]) -> datetime.date:
    """Parse optional 'YYYY-MM-DD' date string, defaulting to today in UTC."""
    if raw_date is None or not str(raw_date).strip():
        return datetime.now(timezone.utc).date()
    return datetime.strptime(str(raw_date).strip(), "%Y-%m-%d").date()


def _format_pnl_oz_and_r(net_pnl: float, total_r: float) -> str:
    """Format Net PnL in $/oz and R-multiple cleanly."""
    pnl_sign = "+" if net_pnl > 0.0 else ("-" if net_pnl < 0.0 else "")
    return f"{pnl_sign}${abs(net_pnl):.2f}/oz ({total_r:+.2f}R)"


def _format_w_l_be_summary(stats: dict[str, Any]) -> str:
    """Format `W / L / BE` summary (plus FLAT if present)."""
    summary = f"{stats['wins']}W / {stats['losses']}L / {stats['bes']}BE"
    if stats["flats"] > 0:
        summary += f" / {stats['flats']}F"
    return summary


def _build_daily_recap_html(
    trades: list[dict[str, Any]],
    target_date_utc: Optional[str] = None,
) -> str:
    """Build Daily Recap Telegram HTML from a list of closed trade dicts."""
    target_date = _parse_target_utc_date(target_date_utc)
    target_str = target_date.strftime("%Y-%m-%d")
    day_trades = [t for t in trades if _trade_utc_date(t) == target_date]
    stats = _compute_trade_stats(day_trades)
    session_lines = _format_session_stats_lines(day_trades)

    wr_str = f"{stats['win_rate']:.1f}%" if stats["total"] > 0 else "N/A"
    net_str = _format_pnl_oz_and_r(stats["net_pnl_oz"], stats["total_r"])

    lines = [
        f"📅 <b>XAUUSD ORB Daily Recap — {target_str} (UTC)</b>",
        "",
        f"• <b>Total Trades Today:</b> <code>{stats['total']}</code> (<code>{_format_w_l_be_summary(stats)}</code>)",
        f"• <b>Win Rate:</b> <code>{wr_str}</code>",
        f"• <b>Net PnL:</b> <code>{html.escape(net_str)}</code>",
        *session_lines,
        "",
    ]

    if not day_trades:
        lines.append("<i>No closed trades recorded today.</i>")
    else:
        lines.append("<b>Today's Closed Trades:</b>")
        for trade in day_trades:
            res = str(trade.get("result", "FLAT")).upper()
            res_emoji = (
                "✅"
                if res == "TP"
                else ("❌" if res == "SL" else ("🛡️" if res == "BE" else "⏹"))
            )
            ts = _parse_utc_timestamp(trade.get("exit_time") or trade.get("entry_time"))
            time_str = ts.strftime("%H:%M UTC") if ts is not None else "?"
            sess = str(trade.get("session", "?"))
            direction = str(trade.get("direction", "?")).upper()
            r_val = float(trade.get("r_multiple", 0.0))
            lines.append(
                f"• {res_emoji} <code>{html.escape(sess)}</code> <code>{html.escape(direction)}</code> | "
                f"<b>{html.escape(res)}</b> (<code>{r_val:+.2f}R</code>) @ <code>{html.escape(time_str)}</code>"
            )

    return "\n".join(lines)


def get_daily_recap_html(
    target_date_utc: Optional[str] = None,
    history_path: Path = TRADE_HISTORY_PATH,
    sync_github: bool = True,
) -> str:
    """Return read-only Telegram HTML Daily Recap for `target_date_utc` (default today UTC)."""
    trades, _ = _load_latest_trade_history(history_path, sync_github=sync_github)
    return _build_daily_recap_html(trades, target_date_utc=target_date_utc)


def _build_weekly_recap_html(
    trades: list[dict[str, Any]],
    reference_date_utc: Optional[str] = None,
) -> str:
    """Build Mon-Fri Weekly Recap Telegram HTML from a list of closed trade dicts."""
    ref_date = _parse_target_utc_date(reference_date_utc)
    monday = ref_date - timedelta(days=ref_date.weekday())
    friday = monday + timedelta(days=4)

    week_trades = [
        t
        for t in trades
        if (td := _trade_utc_date(t)) is not None and monday <= td <= friday
    ]
    stats = _compute_trade_stats(week_trades)
    session_lines = _format_session_stats_lines(week_trades)

    wr_str = f"{stats['win_rate']:.1f}%" if stats["total"] > 0 else "N/A"
    pf_str = _format_profit_factor(stats["profit_factor"])
    net_str = _format_pnl_oz_and_r(stats["net_pnl_oz"], stats["total_r"])

    best_session_line = "• <b>Best Session:</b> <code>N/A (no closed trades this week)</code>"
    session_candidates: list[tuple[float, float, int, str]] = []
    for sess_name, _, _, _, _ in ACTIVE_SESSIONS:
        sess_trades = [
            t
            for t in week_trades
            if str(t.get("session", "")).strip().lower() == sess_name.lower()
        ]
        if not sess_trades:
            continue
        s = _compute_trade_stats(sess_trades)
        session_candidates.append(
            (s["total_r"], s["win_rate"], s["total"], sess_name)
        )
    if session_candidates:
        best_r, best_wr, best_cnt, best_name = max(session_candidates)
        best_session_line = (
            f"• <b>Best Session:</b> <code>{html.escape(best_name)} "
            f"({best_r:+.2f}R | WR {best_wr:.1f}% | {best_cnt} trade{'s' if best_cnt != 1 else ''})</code>"
        )

    lines = [
        "📊 <b>XAUUSD ORB Weekly Recap (Mon–Fri)</b>",
        f"• <b>Week:</b> <code>{monday.isoformat()} to {friday.isoformat()} UTC</code>",
        f"• <b>Total Trades:</b> <code>{stats['total']}</code> (<code>{_format_w_l_be_summary(stats)}</code>)",
        f"• <b>Win Rate:</b> <code>{wr_str}</code> | <b>Profit Factor:</b> <code>{pf_str}</code>",
        f"• <b>Net PnL:</b> <code>{html.escape(net_str)}</code>",
        best_session_line,
        *session_lines,
    ]
    return "\n".join(lines)


def get_weekly_recap_html(
    reference_date_utc: Optional[str] = None,
    history_path: Path = TRADE_HISTORY_PATH,
    sync_github: bool = True,
) -> str:
    """Return read-only Telegram HTML Weekly Recap (Mon-Fri UTC) for `reference_date_utc`."""
    trades, _ = _load_latest_trade_history(history_path, sync_github=sync_github)
    return _build_weekly_recap_html(trades, reference_date_utc=reference_date_utc)


def get_recent_history_html(
    limit: int = 8,
    history_path: Path = TRADE_HISTORY_PATH,
    sync_github: bool = True,
) -> str:
    """Return read-only Telegram HTML listing the last `limit` closed trades."""
    safe_limit = max(1, int(limit))
    trades, source = _load_latest_trade_history(history_path, sync_github=sync_github)
    if not trades:
        return "\n".join(
            [
                "📜 <b>XAUUSD 5m ORB — Trade History</b>",
                "",
                f"• <b>Source:</b> <code>{html.escape(source)}</code>",
                "",
                "<i>No closed trades recorded yet.</i>",
            ]
        )

    recent = list(reversed(trades[-safe_limit:]))
    lines = [
        f"📜 <b>XAUUSD 5m ORB — Last {len(recent)} Closed Trade{'s' if len(recent) != 1 else ''}</b>",
        f"• <b>Source:</b> <code>{html.escape(source)}</code> (total: <code>{len(trades)}</code>)",
        "",
    ]
    for trade in recent:
        res = str(trade.get("result", "FLAT")).upper()
        res_emoji = (
            "✅"
            if res == "TP"
            else ("❌" if res == "SL" else ("🛡️" if res == "BE" else "⏹"))
        )
        ts = _parse_utc_timestamp(trade.get("exit_time") or trade.get("entry_time"))
        ts_str = (
            ts.strftime("%Y-%m-%d %H:%M UTC")
            if ts is not None
            else str(trade.get("exit_time") or trade.get("entry_time") or "?")
        )
        sess = str(trade.get("session", "?"))
        direction = str(trade.get("direction", "?")).upper()
        r_val = float(trade.get("r_multiple", 0.0))
        lines.append(
            f"• {res_emoji} <code>{html.escape(ts_str)}</code> | "
            f"<code>{html.escape(sess)}</code> <code>{html.escape(direction)}</code> | "
            f"<b>{html.escape(res)}</b> (<code>{r_val:+.2f}R</code>)"
        )
    return "\n".join(lines)


def set_manual_paused(
    paused: bool,
    state_path: Path = STATE_PATH,
    sync_github: bool = True,
) -> dict[str, Any]:
    """Persist `manual_paused` flag to local `scanner_state.json` (and GitHub if configured)."""
    state = load_state(state_path)
    if sync_github:
        remote_state = _fetch_github_state()
        if remote_state is not None and _parse_state_freshness(remote_state) > _parse_state_freshness(state):
            state = remote_state
    state["manual_paused"] = bool(paused)
    save_state(state, state_path)
    return state


def _format_scanner_heartbeat(state: dict[str, Any], now_dt: datetime) -> str:
    """Format elapsed time since `last_scan_utc` for `/status`."""
    last_scan_ts = _parse_utc_timestamp(state.get("last_scan_utc"))
    if last_scan_ts is None:
        return "N/A (no scan recorded yet)"
    now_ts = pd.Timestamp(now_dt)
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    else:
        now_ts = now_ts.tz_convert("UTC")
    elapsed_sec = max(0, int((now_ts - last_scan_ts).total_seconds()))
    if elapsed_sec < 60:
        age_str = f"{elapsed_sec}s ago"
    else:
        total_mins = elapsed_sec // 60
        days, rem_mins = divmod(total_mins, 24 * 60)
        hours, mins = divmod(rem_mins, 60)
        parts: list[str] = []
        if days > 0:
            parts.append(f"{days}d")
        if hours > 0 or days > 0:
            parts.append(f"{hours}h")
        parts.append(f"{mins}m")
        age_str = f"{' '.join(parts)} ago"
    return f"{age_str} ({last_scan_ts.strftime('%H:%M UTC')})"


def _load_latest_state(
    state_path: Path = STATE_PATH,
    sync_github: bool = True,
) -> tuple[dict[str, Any], str]:
    """Load the fresher state between local disk and GitHub (strictly read-only)."""
    local_state = load_state(state_path)
    if not sync_github:
        return local_state, "Local disk"

    remote_state = _fetch_github_state()
    if remote_state is None:
        return local_state, "Local disk (GitHub unavailable)"

    if _parse_state_freshness(remote_state) > _parse_state_freshness(local_state):
        return remote_state, f"GitHub ({GITHUB_REPO})"
    return local_state, "Local disk (synced)"


def _format_last_signal_summary(state: dict[str, Any]) -> str:
    """Format the most recent recorded signal from state['sent_signals']."""
    sent = state.get("sent_signals") or []
    if not sent:
        return "<code>None recorded yet</code>"

    last_key = str(sent[-1])
    parts = last_key.split("|")
    if len(parts) == 3:
        ts_raw, sess, direction = parts
        emoji = "🟢" if direction == "BUY" else "🔴"
        try:
            ts = pd.Timestamp(ts_raw)
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            else:
                ts = ts.tz_convert("UTC")
            ts_fmt = ts.strftime("%Y-%m-%d %H:%M UTC")
        except Exception:
            ts_fmt = ts_raw
        summary = (
            f"{emoji} <b>{html.escape(direction)}</b> | "
            f"<code>{html.escape(sess)}</code> | <code>{html.escape(ts_fmt)}</code>"
        )
    else:
        summary = f"<code>{html.escape(last_key)}</code>"

    last_state_bar = state.get("last_state_bar")
    if last_state_bar:
        try:
            lsb_ts = pd.Timestamp(last_state_bar)
            if lsb_ts.tzinfo is None:
                lsb_ts = lsb_ts.tz_localize("UTC")
            else:
                lsb_ts = lsb_ts.tz_convert("UTC")
            summary += f" (last update <code>{lsb_ts.strftime('%H:%M UTC')}</code>)"
        except Exception:
            pass
    return summary


def get_current_signal_html(
    now_utc: Optional[datetime] = None,
    state_path: Path = STATE_PATH,
    sync_github: bool = True,
) -> str:
    """Return read-only Telegram HTML for current active holding signal or FLAT status."""
    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    else:
        now_dt = now_dt.astimezone(timezone.utc)

    state, state_source = _load_latest_state(state_path, sync_github=sync_github)
    live_price, price_source = fetch_live_spot_price(now_utc=now_dt)

    now_str = now_dt.strftime("%Y-%m-%d %H:%M UTC")
    active_trade = state.get("active_trade")

    if isinstance(active_trade, dict):
        direction = str(active_trade.get("direction", "BUY")).upper()
        is_buy = direction == "BUY"
        emoji = "🟢" if is_buy else "🔴"
        session = str(active_trade.get("session", "?"))
        entry = float(active_trade.get("entry", 0.0))
        sl = float(active_trade.get("sl", 0.0))
        tp = float(active_trade.get("tp", 0.0))

        bar_time_raw = active_trade.get("bar_time")
        try:
            entry_ts = pd.Timestamp(bar_time_raw)
            if entry_ts.tzinfo is None:
                entry_ts = entry_ts.tz_localize("UTC")
            else:
                entry_ts = entry_ts.tz_convert("UTC")
            entry_time_str = entry_ts.strftime("%Y-%m-%d %H:%M UTC")
            entry_date = str(
                active_trade.get("entry_date") or entry_ts.strftime("%Y-%m-%d")
            )
        except Exception:
            entry_time_str = str(bar_time_raw or "Unknown")
            entry_date = str(
                active_trade.get("entry_date") or now_dt.strftime("%Y-%m-%d")
            )

        pnl_oz = (live_price - entry) if is_buy else (entry - live_price)
        initial_sl = float(active_trade.get("initial_sl", sl))
        risk = abs(entry - initial_sl)
        r_mult = (pnl_oz / risk) if risk > 0.0 else 0.0
        pnl_sign = "+" if pnl_oz >= 0.0 else "-"
        pnl_str = f"{pnl_sign}${abs(pnl_oz):.2f}/oz ({r_mult:+.2f}R)"

        sl_dist = (live_price - sl) if is_buy else (sl - live_price)
        tp_dist = (tp - live_price) if is_buy else (live_price - tp)
        sl_be_tag = " 🛡️ BE" if active_trade.get("be_moved") else ""
        sl_dist_str = (
            f"${sl_dist:.2f} away{sl_be_tag}"
            if sl_dist > 0.0
            else f"BREACHED by ${abs(sl_dist):.2f}{sl_be_tag}"
        )
        tp_dist_str = (
            f"${tp_dist:.2f} remaining"
            if tp_dist > 0.0
            else f"REACHED (+${abs(tp_dist):.2f})"
        )

        try:
            cutoff_dt = datetime.strptime(entry_date, "%Y-%m-%d").replace(
                hour=HARD_FLAT_MINUTES // 60,
                minute=HARD_FLAT_MINUTES % 60,
                tzinfo=timezone.utc,
            )
            if cutoff_dt > now_dt:
                cutoff_str = f"20:55 UTC ({_format_countdown(cutoff_dt - now_dt)} left)"
            else:
                cutoff_str = "20:55 UTC (cutoff reached)"
        except Exception:
            cutoff_str = "20:55 UTC"

        return "\n".join(
            [
                f"{emoji} <b>XAUUSD 5m ORB — Active {html.escape(direction)} Position</b>",
                "",
                f"• <b>Direction:</b> {emoji} <code>{html.escape(direction)}</code>",
                f"• <b>Session:</b> <code>{html.escape(session)}</code>",
                f"• <b>Entry Time:</b> <code>{html.escape(entry_time_str)}</code>",
                f"• <b>Spot Entry Price:</b> <code>${entry:.2f}</code>",
                f"• <b>Live Spot Price:</b> <code>${live_price:.2f}</code> (<code>{html.escape(price_source)}</code>)",
                f"• <b>Floating PnL:</b> <code>{html.escape(pnl_str)}</code>",
                f"• <b>Stop Loss (SL):</b> <code>${sl:.2f}</code> (<code>{html.escape(sl_dist_str)}</code>)",
                f"• <b>Take Profit (TP):</b> <code>${tp:.2f}</code> (<code>{html.escape(tp_dist_str)}</code>)",
                f"• <b>Hard Flat Cutoff:</b> <code>{html.escape(cutoff_str)}</code>",
                f"• <b>State Source:</b> <code>{html.escape(state_source)}</code> | <code>{now_str}</code>",
            ]
        )

    return "\n".join(
        [
            "⚪ <b>XAUUSD 5m ORB — No Active Holding Signal (FLAT)</b>",
            "",
            f"• <b>Time:</b> <code>{now_str}</code>",
            f"• <b>Session:</b> <code>{html.escape(_describe_current_session_status(now_dt))}</code>",
            f"• <b>Live Spot XAU/USD:</b> <code>${live_price:.2f}</code> (<code>{html.escape(price_source)}</code>)",
            f"• <b>Last Recorded Signal:</b> {_format_last_signal_summary(state)}",
            f"• <b>State Source:</b> <code>{html.escape(state_source)}</code>",
        ]
    )


def get_market_analysis_html(
    now_utc: Optional[datetime] = None,
    state_path: Path = STATE_PATH,
    sync_github: bool = True,
) -> str:
    """Return a read-only Telegram HTML market & ORB status report.

    Does not send Telegram alerts or mutate `scanner_state.json`.
    """
    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    else:
        now_dt = now_dt.astimezone(timezone.utc)

    df_raw, active_ticker = fetch_closed_m5_candles(now_utc=now_dt)
    df = prepare_indicators_and_ranges(df_raw)
    state, _ = _load_latest_state(state_path, sync_github=sync_github)

    latest_ts = df.index[-1]
    latest_close = float(df["Close"].iloc[-1])
    latest_atr = float(df["atr14"].iloc[-1])
    latest_ema = float(df["ema200"].iloc[-1]) if "ema200" in df.columns else float("nan")
    atr_str = f"${latest_atr:.2f}" if math.isfinite(latest_atr) else "N/A"
    ema_str, ema_bias = _format_ema_status(latest_close, latest_ema)
    today_str = now_dt.strftime("%Y-%m-%d")
    mins_now = now_dt.hour * 60 + now_dt.minute
    is_wk_now = now_dt.weekday() < 5
    active_trade = state.get("active_trade")
    manual_paused = bool(state.get("manual_paused", False))
    heartbeat_str = _format_scanner_heartbeat(state, now_dt)

    date_strs = df.index.strftime("%Y-%m-%d")

    # Check if currently inside an ORB formation window or active breakout window
    orb_sess: Optional[tuple[str, int, int, int, int]] = None
    bo_sess: Optional[tuple[str, int, int, int, int]] = None
    if is_wk_now:
        for sess in ACTIVE_SESSIONS:
            _, orb_s, orb_e, tr_s, tr_e = sess
            if orb_s <= mins_now < orb_e:
                orb_sess = sess
                break
            if tr_s <= mins_now < tr_e:
                bo_sess = sess
                break

    ticker_esc = html.escape(active_ticker)
    now_str = now_dt.strftime("%Y-%m-%d %H:%M UTC")
    bar_str = latest_ts.strftime("%Y-%m-%d %H:%M UTC")

    # 1. Inside ORB formation window (00:00-00:30, 07:00-07:30, or 13:30-14:00 UTC)
    if orb_sess is not None:
        sess_name, orb_s, orb_e, _, _ = orb_sess
        orb_mask = (date_strs == today_str) & (df["mins"] >= orb_s) & (df["mins"] < orb_e)
        orb_cnt = int(orb_mask.sum())
        mins_left = max(0, orb_e - mins_now)

        if orb_cnt > 0:
            dev_high = float(df.loc[orb_mask, "High"].max())
            dev_low = float(df.loc[orb_mask, "Low"].min())
            range_line = (
                f"<code>{dev_high:.2f}</code> / <code>{dev_low:.2f}</code> "
                f"(Range: <code>${dev_high - dev_low:.2f}</code>)"
            )
        else:
            range_line = (
                "<code>Waiting for first closed bar (~10-15m Yahoo CME delay)</code>"
                if "yfinance" in active_ticker.lower()
                else "<code>Waiting for first closed 5m ORB bar</code>"
            )

        orb_lines = [
            f"⏳ <b>XAUUSD 5m ORB — {html.escape(sess_name)} Range Forming</b>",
            "",
            f"• <b>Time:</b> <code>{now_str}</code>",
            f"• <b>Session:</b> <code>{html.escape(sess_name)} ORB ({orb_s//60:02d}:{orb_s%60:02d}-{orb_e//60:02d}:{orb_e%60:02d} UTC)</code>",
            f"• <b>Feed / Last Closed:</b> <code>{ticker_esc} | ${latest_close:.2f} ({bar_str})</code>",
            f"• <b>ORB Bars Closed:</b> <code>{orb_cnt} / 6</code> (min {MIN_ORB_BARS} required)",
            f"• <b>Developing High / Low:</b> {range_line}",
            f"• <b>ATR(14):</b> <code>{atr_str}</code>",
            f"• <b>EMA({EMA_PERIOD}):</b> <code>{ema_str}</code> (<code>{html.escape(ema_bias)}</code>)",
            f"• <b>Scanner Heartbeat:</b> <code>{html.escape(heartbeat_str)}</code>",
        ]
        if manual_paused:
            orb_lines.append("• <b>Scanner Mode:</b> <code>⏸ Scanner Paused (manual)</code>")
        orb_lines.append(
            f"• <b>Status:</b> Waiting <code>{mins_left}m</code> for {html.escape(sess_name)} breakout window at <code>{orb_e//60:02d}:{orb_e%60:02d} UTC</code>."
        )
        return "\n".join(orb_lines)

    # 2. Inside active breakout window (00:30-06:30, 07:30-13:00, or 14:00-20:30 UTC)
    if bo_sess is not None:
        sess_name, orb_s, orb_e, tr_s, tr_e = bo_sess
        orb_mask = (date_strs == today_str) & (df["mins"] >= orb_s) & (df["mins"] < orb_e)
        orb_cnt = int(orb_mask.sum())

        sess_key = f"{today_str}|{sess_name}"
        used_dirs = set(state.get("session_directions", {}).get(sess_key, []))
        buy_slot = "Used" if "BUY" in used_dirs else "Open"
        sell_slot = "Used" if "SELL" in used_dirs else "Open"

        lines = [
            f"📡 <b>XAUUSD 5m ORB — {html.escape(sess_name)} Breakout Live</b>",
            "",
            f"• <b>Time:</b> <code>{now_str}</code>",
            f"• <b>Session:</b> <code>{html.escape(sess_name)} ({tr_s//60:02d}:{tr_s%60:02d}-{tr_e//60:02d}:{tr_e%60:02d} UTC)</code>",
            f"• <b>Feed / Price:</b> <code>{ticker_esc} | ${latest_close:.2f} ({bar_str})</code>",
        ]

        orb_skip_reason: Optional[str] = None
        rng = 0.0
        if orb_cnt > 0:
            orh = float(df.loc[orb_mask, "High"].max())
            orl = float(df.loc[orb_mask, "Low"].min())
            rng = orh - orl
            orb_ready = (orb_cnt >= MIN_ORB_BARS) and (orh > orl)
            ready_note = "" if orb_ready else f" (awaiting &gt;= {MIN_ORB_BARS} closed bars)"
            if orb_ready:
                _, orb_skip_reason = _evaluate_orb_range_quality(rng, latest_atr)

            ratio_note = (
                f" = <code>{rng / latest_atr:.2f}x ATR</code>"
                if (math.isfinite(latest_atr) and latest_atr > 0.0)
                else ""
            )
            buy_gap = orh - latest_close
            sell_gap = latest_close - orl
            buy_block = (
                " [blocked: below EMA200]"
                if (USE_EMA_FILTER and math.isfinite(latest_ema) and latest_close <= latest_ema)
                else ""
            )
            sell_block = (
                " [blocked: above EMA200]"
                if (USE_EMA_FILTER and math.isfinite(latest_ema) and latest_close >= latest_ema)
                else ""
            )
            buy_txt = (
                f"<code>+${buy_gap:.2f}</code> needed (&gt; <code>{orh:.2f}</code>){buy_block}"
                if buy_gap > 0.0
                else f"<code>+${abs(buy_gap):.2f}</code> above ORB High (needs fresh close &gt; <code>{orh:.2f}</code>){buy_block}"
            )
            sell_txt = (
                f"<code>-${sell_gap:.2f}</code> needed (&lt; <code>{orl:.2f}</code>){sell_block}"
                if sell_gap > 0.0
                else f"<code>-${abs(sell_gap):.2f}</code> below ORB Low (needs fresh close &lt; <code>{orl:.2f}</code>){sell_block}"
            )

            lines.extend(
                [
                    f"• <b>ORB High / Low:</b> <code>{orh:.2f}</code> / <code>{orl:.2f}</code> (Range: <code>${rng:.2f}</code>{ratio_note}, <code>{orb_cnt}</code> bars{ready_note})",
                    f"• <b>BUY Breakout (&gt; High):</b> {buy_txt}",
                    f"• <b>SELL Breakout (&lt; Low):</b> {sell_txt}",
                ]
            )
        else:
            lines.append(
                f"• <b>ORB Status:</b> <code>0 / 6 closed bars from {orb_s//60:02d}:{orb_s%60:02d}-{orb_e//60:02d}:{orb_e%60:02d} UTC on feed yet</code>"
            )

        risk_note = (
            f" | SL 1.25x: <code>${SL_ATR_MULT * latest_atr:.2f}</code> | TP 2.50x: <code>${TP_ATR_MULT * latest_atr:.2f}</code>"
            if math.isfinite(latest_atr)
            else ""
        )
        lines.extend(
            [
                f"• <b>ATR(14):</b> <code>{atr_str}</code>{risk_note}",
                f"• <b>EMA({EMA_PERIOD}):</b> <code>{ema_str}</code> (<code>{html.escape(ema_bias)}</code>)",
                f"• <b>{html.escape(sess_name)} Slots:</b> <code>BUY: {buy_slot} | SELL: {sell_slot}</code>",
                f"• <b>Position State:</b> {_format_active_trade_line(active_trade)}",
                f"• <b>Scanner Heartbeat:</b> <code>{html.escape(heartbeat_str)}</code>",
            ]
        )
        if manual_paused:
            lines.append("• <b>Scanner Mode:</b> <code>⏸ Scanner Paused (manual)</code>")

        is_sl_paused = (
            isinstance(state.get("sl_streak"), dict)
            and state["sl_streak"].get("paused_session") == sess_key
        )
        if isinstance(active_trade, dict):
            status_msg = "Managing open virtual trade (BE at +1.0R) until SL/TP or 20:55 UTC hard flat."
        elif manual_paused:
            status_msg = "⏸ Scanner Paused (manual) — new breakout entries skipped; use /resume to re-enable."
        elif is_sl_paused:
            status_msg = f"Circuit breaker active ({MAX_CONSECUTIVE_SL_PER_SESSION} consecutive SLs); paused until next session."
        elif buy_slot == "Used" and sell_slot == "Used":
            status_msg = f"Max {MAX_TRADES_PER_SESSION} trades used for {html.escape(sess_name)} today; waiting for next session."
        elif orb_cnt < MIN_ORB_BARS:
            status_msg = f"Waiting for at least {MIN_ORB_BARS} confirmed {html.escape(sess_name)} ORB bars on feed."
        elif orb_skip_reason == "too_tight":
            min_req = MIN_ORB_ATR_MULT * latest_atr
            status_msg = (
                f"Skipped {html.escape(sess_name)}: ORB range too tight "
                f"(<code>${rng:.2f}</code> = <code>{rng / latest_atr:.2f}x ATR</code> &lt; "
                f"<code>{MIN_ORB_ATR_MULT:.1f}x</code> min <code>${min_req:.2f}</code>)."
            )
        elif orb_skip_reason == "too_wide":
            max_allowed = MAX_ORB_ATR_MULT * latest_atr
            status_msg = (
                f"Skipped {html.escape(sess_name)}: ORB range too wide/exhausted "
                f"(<code>${rng:.2f}</code> = <code>{rng / latest_atr:.2f}x ATR</code> &gt; "
                f"<code>{MAX_ORB_ATR_MULT:.1f}x</code> max <code>${max_allowed:.2f}</code>)."
            )
        elif USE_EMA_FILTER and not math.isfinite(latest_ema):
            status_msg = f"Waiting for {EMA_PERIOD} closed 5m bars to warm up EMA({EMA_PERIOD})."
        else:
            bias_hint = (
                "BUY only above EMA200"
                if (USE_EMA_FILTER and latest_close > latest_ema)
                else (
                    "SELL only below EMA200"
                    if (USE_EMA_FILTER and latest_close < latest_ema)
                    else "EMA200 neutral"
                )
            )
            status_msg = (
                f"Scanning closed 5m bars for strong-body breakout outside ORB "
                f"({bias_hint}, close strength &gt;= 65%, max spike &lt;= 3.0x ATR)."
            )
        lines.append(f"• <b>Status:</b> {status_msg}")
        return "\n".join(lines)

    # 3. Between sessions / rollover / weekend
    next_name, next_dt = _next_orb_window(now_dt)
    countdown_str = _format_countdown(next_dt - now_dt)
    prev_summary = _find_previous_orb_summary(df)

    if prev_summary is not None:
        prev_line = (
            f"<code>{html.escape(prev_summary['session'])} ({prev_summary['date']}): "
            f"High {prev_summary['orb_high']:.2f} / Low {prev_summary['orb_low']:.2f} "
            f"(Range ${prev_summary['range']:.2f})</code>"
        )
    else:
        prev_line = "<code>No completed Asian/London/NY ORB found in 5d window</code>"

    status_label = _describe_current_session_status(now_dt)
    wait_msg = (
        "Managing open trade until 20:55 UTC hard flat; next ORB window is "
        if isinstance(active_trade, dict)
        else "Waiting for next Opening Range window: "
    ) + f"<b>{html.escape(next_name)}</b> at <code>{next_dt.strftime('%Y-%m-%d %H:%M UTC')}</code>."

    between_lines = [
        f"⏸️ <b>XAUUSD 5m ORB — {html.escape(status_label)}</b>",
        "",
        f"• <b>Time:</b> <code>{now_str}</code>",
        f"• <b>Feed / Last Closed Price:</b> <code>{ticker_esc} | ${latest_close:.2f} ({bar_str})</code>",
        f"• <b>ATR(14):</b> <code>{atr_str}</code>",
        f"• <b>EMA({EMA_PERIOD}):</b> <code>{ema_str}</code> (<code>{html.escape(ema_bias)}</code>)",
        f"• <b>Previous Session ORB:</b> {prev_line}",
        f"• <b>Next ORB Window:</b> <code>{html.escape(next_name)}</code> in <code>{countdown_str}</code> (<code>{next_dt.strftime('%m-%d %H:%M UTC')}</code>)",
        f"• <b>Position State:</b> {_format_active_trade_line(active_trade)}",
        f"• <b>Scanner Heartbeat:</b> <code>{html.escape(heartbeat_str)}</code>",
    ]
    if manual_paused:
        between_lines.append("• <b>Scanner Mode:</b> <code>⏸ Scanner Paused (manual)</code>")
    between_lines.append(f"• <b>Status:</b> {wait_msg}")
    return "\n".join(between_lines)


def run_dry_run() -> int:
    """Print live feed verification, session status, ORB/ATR, and sample Telegram HTML."""
    now_utc = datetime.now(timezone.utc)
    df_raw, active_ticker = fetch_closed_m5_candles(now_utc=now_utc)
    df = prepare_indicators_and_ranges(df_raw)

    sim_state = _empty_state()
    hist_signals, hist_closed, _ = evaluate_session_bars(
        df, sim_state, now_utc=now_utc, full_history=True
    )

    latest_sess_row = None
    latest_sess_name = None
    latest_sess_ts = None
    for k in range(len(df) - 1, -1, -1):
        mins = int(df["mins"].iloc[k])
        if not bool(df["is_weekday"].iloc[k]):
            continue
        for sess_name, _, _, tr_start, tr_end in ACTIVE_SESSIONS:
            if tr_start <= mins < tr_end:
                orh = float(df[f"{sess_name}_or_high"].iloc[k])
                orl = float(df[f"{sess_name}_or_low"].iloc[k])
                atr_val = float(df["atr14"].iloc[k])
                if math.isfinite(orh) and math.isfinite(orl) and math.isfinite(atr_val):
                    latest_sess_row = df.iloc[k]
                    latest_sess_name = sess_name
                    latest_sess_ts = df.index[k]
                    break
        if latest_sess_row is not None:
            break

    print("=== XAUUSD 5m Cloud ORB Scanner Dry Run ===")
    print(f"Current UTC Time     : {now_utc.strftime('%Y-%m-%d %H:%M:%S UTC')}")
    print(f"Session Status       : {_describe_current_session_status(now_utc)}")
    print(f"Active Feed          : {active_ticker} ({len(df)} closed 5m bars)")
    latest_ema_val = float(df["ema200"].iloc[-1]) if "ema200" in df.columns else float("nan")
    ema_disp = f"{latest_ema_val:.2f}" if math.isfinite(latest_ema_val) else "N/A"
    print(
        f"Latest Closed Bar    : {df.index[-1].strftime('%Y-%m-%d %H:%M UTC')} "
        f"(Close={df['Close'].iloc[-1]:.2f}, ATR14={df['atr14'].iloc[-1]:.2f}, EMA200={ema_disp})"
    )

    if latest_sess_row is not None and latest_sess_name is not None and latest_sess_ts is not None:
        orh = float(latest_sess_row[f"{latest_sess_name}_or_high"])
        orl = float(latest_sess_row[f"{latest_sess_name}_or_low"])
        atr_val = float(latest_sess_row["atr14"])
        close_px = float(latest_sess_row["Close"])
        print(f"Latest Session Bar   : {latest_sess_ts.strftime('%Y-%m-%d %H:%M UTC')} ({latest_sess_name})")
        print(f"ORB High / Low       : {orh:.2f} / {orl:.2f} | ATR(14): {atr_val:.2f}")

        if hist_signals:
            sample = hist_signals[-1]
            print(f"Latest 5d Breakout   : {sample.key} ({len(hist_signals)} total signals in 5d)")
        else:
            direction = "BUY" if close_px >= (orh + orl) / 2.0 else "SELL"
            sign = 1.0 if direction == "BUY" else -1.0
            sample = ORBSignal(
                session=latest_sess_name,
                direction=direction,
                bar_time=latest_sess_ts,
                entry=close_px,
                sl=close_px - sign * SL_ATR_MULT * atr_val,
                tp=close_px + sign * TP_ATR_MULT * atr_val,
                orb_high=orh,
                orb_low=orl,
                atr14=atr_val,
            )
            print("Latest 5d Breakout   : None (showing sample HTML payload from latest session bar)")

        print("--- Sample Telegram HTML Payload ---")
        print(sample.format_telegram_html())
    else:
        print("No valid Asian/London/NY session bar with complete ORB range found in 5d window.")

    return 0


RECAP_SEND_HOUR_UTC = 21


def _maybe_send_scheduled_recaps(
    state: dict[str, Any],
    running_history: list[dict[str, Any]],
    now_utc: datetime,
    bot_token: str,
    chat_id: str,
) -> bool:
    """Send Daily Recap at >= 21:00 UTC (Mon-Fri) and Weekly Recap on Fridays, once each."""
    if now_utc.weekday() >= 5 or now_utc.hour < RECAP_SEND_HOUR_UTC:
        return False

    today_str = now_utc.strftime("%Y-%m-%d")
    changed = False

    if state.get("last_daily_recap_date") != today_str:
        daily_html = _build_daily_recap_html(running_history, target_date_utc=today_str)
        msg_id = send_telegram_html(daily_html, bot_token=bot_token, chat_id=chat_id)
        state["last_daily_recap_date"] = today_str
        changed = True
        logger.info("Sent Daily Recap for %s (msg_id=%s)", today_str, msg_id)

    if now_utc.weekday() == 4 and state.get("last_weekly_recap_date") != today_str:
        weekly_html = _build_weekly_recap_html(running_history, reference_date_utc=today_str)
        msg_id = send_telegram_html(weekly_html, bot_token=bot_token, chat_id=chat_id)
        state["last_weekly_recap_date"] = today_str
        changed = True
        logger.info("Sent Weekly Recap for week ending %s (msg_id=%s)", today_str, msg_id)

    return changed


def run_daily_recap(
    target_date_utc: Optional[str] = None,
    state_path: Path = STATE_PATH,
    history_path: Path = TRADE_HISTORY_PATH,
) -> int:
    """Send Daily Recap HTML to Telegram for `target_date_utc` (default today UTC)."""
    now_utc = datetime.now(timezone.utc)
    bot_token, chat_id = _get_telegram_config()
    if not bot_token or not chat_id:
        logger.error("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is missing.")
        return 1
    target_str = _parse_target_utc_date(target_date_utc).strftime("%Y-%m-%d")
    recap_html = get_daily_recap_html(
        target_date_utc=target_str,
        history_path=history_path,
        sync_github=True,
    )
    msg_id = send_telegram_html(recap_html, bot_token=bot_token, chat_id=chat_id)
    logger.info("Sent Daily Recap for %s (msg_id=%s)", target_str, msg_id)
    if now_utc.hour >= RECAP_SEND_HOUR_UTC and target_str == now_utc.strftime("%Y-%m-%d"):
        state = load_state(state_path)
        if state.get("last_daily_recap_date") != target_str:
            state["last_daily_recap_date"] = target_str
            save_state(state, state_path)
    return 0


def run_weekly_recap(
    reference_date_utc: Optional[str] = None,
    state_path: Path = STATE_PATH,
    history_path: Path = TRADE_HISTORY_PATH,
) -> int:
    """Send Weekly Recap HTML (Mon-Fri UTC) to Telegram."""
    now_utc = datetime.now(timezone.utc)
    bot_token, chat_id = _get_telegram_config()
    if not bot_token or not chat_id:
        logger.error("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is missing.")
        return 1
    ref_str = _parse_target_utc_date(reference_date_utc).strftime("%Y-%m-%d")
    recap_html = get_weekly_recap_html(
        reference_date_utc=ref_str,
        history_path=history_path,
        sync_github=True,
    )
    msg_id = send_telegram_html(recap_html, bot_token=bot_token, chat_id=chat_id)
    logger.info("Sent Weekly Recap for %s (msg_id=%s)", ref_str, msg_id)
    if now_utc.hour >= RECAP_SEND_HOUR_UTC and ref_str == now_utc.strftime("%Y-%m-%d"):
        state = load_state(state_path)
        if state.get("last_weekly_recap_date") != ref_str:
            state["last_weekly_recap_date"] = ref_str
            save_state(state, state_path)
    return 0


def run_once(
    state_path: Path = STATE_PATH,
    history_path: Path = TRADE_HISTORY_PATH,
    now_utc: Optional[datetime] = None,
) -> int:
    """Single-pass execution for GitHub Actions cron / manual dispatch."""
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    elif now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    else:
        now_utc = now_utc.astimezone(timezone.utc)
    bot_token, chat_id = _get_telegram_config()
    if not bot_token or not chat_id:
        logger.error("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is missing.")
        return 1

    df_raw, active_ticker = fetch_closed_m5_candles(now_utc=now_utc)
    df = prepare_indicators_and_ranges(df_raw)
    state = load_state(state_path)
    history = load_trade_history(history_path)

    prev_active: Optional[dict[str, Any]] = (
        dict(state["active_trade"])
        if isinstance(state.get("active_trade"), dict)
        else None
    )
    prev_entry_ts = (
        _parse_utc_timestamp(prev_active.get("bar_time") or prev_active.get("entry_time"))
        if prev_active is not None
        else None
    )

    signals, closed_trades, state_changed = evaluate_session_bars(
        df, state, now_utc=now_utc, full_history=False
    )

    running_history, newly_closed = append_closed_trades(history, closed_trades)
    if newly_closed:
        progressive_history = list(history)
        for closed_trade in newly_closed:
            progressive_history.append(closed_trade)

            matched_prev: Optional[dict[str, Any]] = None
            reply_msg_id: Optional[int] = None
            reply_chat_id: str = chat_id
            if (
                prev_active is not None
                and prev_entry_ts is not None
                and closed_trade.get("entry_time") == prev_entry_ts.isoformat()
                and closed_trade.get("session") == prev_active.get("session")
                and closed_trade.get("direction") == str(prev_active.get("direction", "")).upper()
            ):
                matched_prev = prev_active
                raw_msg_id = prev_active.get("signal_message_id")
                if raw_msg_id is not None:
                    reply_msg_id = int(raw_msg_id)
                if prev_active.get("signal_chat_id"):
                    reply_chat_id = str(prev_active["signal_chat_id"])

            if reply_msg_id is not None:
                closed_edit_html = format_closed_signal_edit_html(closed_trade, matched_prev)
                edited = edit_telegram_html(
                    reply_msg_id,
                    closed_edit_html,
                    chat_id=reply_chat_id,
                    bot_token=bot_token,
                )
                logger.info(
                    "Edited original signal msg_id=%s with outcome %s (ok=%s)",
                    reply_msg_id,
                    closed_trade["result"],
                    edited,
                )

            exit_html = format_exit_telegram_html(closed_trade, progressive_history)
            exit_msg_id = send_telegram_html(
                exit_html,
                bot_token=bot_token,
                chat_id=reply_chat_id,
                reply_to_message_id=reply_msg_id,
            )
            logger.info(
                "Sent exit Telegram alert [%s %s %s] ticker=%s msg_id=%s reply_to=%s",
                closed_trade["result"],
                closed_trade["session"],
                closed_trade["direction"],
                active_ticker,
                exit_msg_id,
                reply_msg_id,
            )

    opened_new_active = False
    for sig in signals:
        entry_html = sig.format_telegram_html()
        msg_id = send_telegram_html(entry_html, bot_token=bot_token, chat_id=chat_id)
        logger.info("Sent Telegram alert [%s] ticker=%s msg_id=%s", sig.key, active_ticker, msg_id)

        cur_active = state.get("active_trade")
        if (
            isinstance(cur_active, dict)
            and cur_active.get("bar_time") == sig.bar_time.isoformat()
            and cur_active.get("direction") == sig.direction
            and cur_active.get("session") == sig.session
        ):
            cur_active["signal_message_id"] = msg_id
            cur_active["signal_chat_id"] = chat_id
            cur_active["base_html"] = entry_html
            state_changed = True
            opened_new_active = True

    cur_active = state.get("active_trade")
    if isinstance(cur_active, dict) and not opened_new_active:
        raw_msg_id = cur_active.get("signal_message_id")
        if raw_msg_id is not None:
            try:
                live_price, _ = fetch_live_spot_price(now_utc=now_utc)
            except Exception as exc:
                logger.warning("Live spot price fetch failed (%s); using latest bar close", exc)
                live_price = float(df["Close"].iloc[-1])

            open_edit_html = format_open_signal_edit_html(cur_active, live_price)
            edit_chat_id = str(cur_active.get("signal_chat_id") or chat_id)
            edited = edit_telegram_html(
                int(raw_msg_id),
                open_edit_html,
                chat_id=edit_chat_id,
                bot_token=bot_token,
            )
            logger.info(
                "Updated open signal msg_id=%s live=%.2f (ok=%s)",
                raw_msg_id,
                live_price,
                edited,
            )

    if _maybe_send_scheduled_recaps(state, running_history, now_utc, bot_token, chat_id):
        state_changed = True

    state["last_scan_utc"] = now_utc.isoformat()
    state_changed = True

    if newly_closed:
        hist_written = save_trade_history(running_history, history_path)
        logger.info("Trade history updated in %s (written=%s)", history_path.name, hist_written)

    if state_changed:
        written = save_state(state, state_path)
        logger.info("State updated in %s (written=%s)", state_path.name, written)
    elif not newly_closed:
        logger.info(
            "Scan complete | ticker=%s | session=%s | latest_closed=%s | signals=0 | state_unchanged=True",
            active_ticker,
            _describe_current_session_status(now_utc),
            df.index[-1].strftime("%Y-%m-%d %H:%M UTC"),
        )
    return 0


def _seconds_until_next_wake(offset_sec: int = WAKE_OFFSET_SECONDS) -> float:
    """Compute seconds until next 5-minute close + offset (:00:03, :05:03, ... UTC)."""
    now_epoch = time.time()
    next_slot = (math.floor((now_epoch - offset_sec) / 300.0) + 1) * 300.0 + offset_sec
    return max(0.5, next_slot - now_epoch)


def run_loop(state_path: Path = STATE_PATH) -> int:
    """Continuous local loop aligned to 5m bar closes (+3s UTC)."""
    signal.signal(signal.SIGINT, _handle_stop_signal)
    signal.signal(signal.SIGTERM, _handle_stop_signal)

    while not _STOP_REQUESTED:
        try:
            rc = run_once(state_path)
            if rc != 0:
                return rc
        except Exception:
            logger.exception("Error during --loop scan cycle")

        sleep_sec = _seconds_until_next_wake(WAKE_OFFSET_SECONDS)
        next_wake = datetime.now(timezone.utc) + timedelta(seconds=sleep_sec)
        logger.info("Sleeping %.1fs until %s", sleep_sec, next_wake.strftime("%H:%M:%S UTC"))

        deadline = time.monotonic() + sleep_sec
        while not _STOP_REQUESTED and time.monotonic() < deadline:
            time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))

    logger.info("Cloud scanner loop stopped cleanly.")
    return 0


def main() -> int:
    """CLI entrypoint supporting --once, --loop, and --dry-run modes."""
    parser = argparse.ArgumentParser(description="Cloud XAUUSD 5m Multi-Session ORB Scanner")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--once",
        action="store_true",
        help="Single-pass evaluation for GitHub Actions cron and exit.",
    )
    mode_group.add_argument(
        "--loop",
        action="store_true",
        help="Run continuously every 5 minutes (+3s UTC) for local operation.",
    )
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify live feed and print session status, ORB/ATR, and sample Telegram HTML without sending.",
    )
    mode_group.add_argument(
        "--daily-recap",
        action="store_true",
        help="Send today's UTC Daily Recap HTML to Telegram and exit.",
    )
    mode_group.add_argument(
        "--weekly-recap",
        action="store_true",
        help="Send this week's Mon-Fri UTC Weekly Recap HTML to Telegram and exit.",
    )
    args = parser.parse_args()

    if args.dry_run:
        return run_dry_run()
    if args.daily_recap:
        return run_daily_recap()
    if args.weekly_recap:
        return run_weekly_recap()
    if args.loop:
        return run_loop()
    return run_once()


if __name__ == "__main__":
    raise SystemExit(main())

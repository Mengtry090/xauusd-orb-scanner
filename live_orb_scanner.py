"""24/7 XAUUSD 5-Minute Multi-Session ORB Live Signal Scanner.

Polls live 5-minute Gold OHLC candles via yfinance (`GC=F`, falling back to
`MGC=F`), evaluates non-repainting London and New York Opening Range Breakout
rules right after each 5-minute candle close (:00:03, :05:03, ... UTC), and
forwards confirmed BUY/SELL alerts to the local Telegram webhook bridge.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import signal
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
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

DEFAULT_WEBHOOK_URL = "http://127.0.0.1:8000/webhook"
TICKER_CANDIDATES = ("GC=F", "MGC=F")
YF_PERIOD = "5d"
YF_INTERVAL = "5m"
WAKE_OFFSET_SECONDS = 3

# Strategy constants matching backtest_multisession_orb.py & xauusd_5m_scalper.pine
ATR_PERIOD = 14
SL_ATR_MULT = 1.25
TP_ATR_MULT = 2.50
MAX_SPIKE_ATR_MULT = 3.0
MIN_ORB_BARS = 4
HARD_FLAT_MINUTES = 20 * 60 + 55  # 20:55 UTC

# Active sessions (skipping Asian session by default):
# (name, orb_start_min, orb_end_min, trade_start_min, trade_end_min) in UTC
ACTIVE_SESSIONS = (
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
logger = logging.getLogger("live_orb_scanner")

_STOP_REQUESTED = False


def _handle_stop_signal(signum: int, _frame: Any) -> None:
    """Handle SIGINT/SIGTERM for graceful shutdown."""
    global _STOP_REQUESTED
    logger.info("Received signal %s; shutting down scanner...", signum)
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
        """Unique idempotency key for deduplication across restarts."""
        return f"{self.bar_time.strftime('%Y-%m-%dT%H:%M:%SZ')}|{self.session}|{self.direction}"

    def format_payload(self) -> str:
        """Format alert payload compatible with telegram_bridge.format_alert_html()."""
        ts_str = self.bar_time.strftime("%Y-%m-%d %H:%M UTC")
        return (
            f"XAUUSD 5m ORB {self.direction} | "
            f"Session: {self.session} | "
            f"Entry: {self.entry:.2f} | "
            f"SL: {self.sl:.2f} | "
            f"TP: {self.tp:.2f} | "
            f"ORB High: {self.orb_high:.2f} | "
            f"ORB Low: {self.orb_low:.2f} | "
            f"ATR: {self.atr14:.2f} | "
            f"Time: {ts_str}"
        )


def _load_webhook_secret() -> str:
    """Load WEBHOOK_SECRET from .env."""
    load_dotenv(dotenv_path=ENV_PATH, override=False)
    return os.getenv("WEBHOOK_SECRET", "").strip()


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
            raise ValueError(f"Missing column {col} in feed")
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
    """Fetch 5-minute OHLCV candles and exclude any unclosed/forming final bar."""
    now_ts = pd.Timestamp(now_utc or datetime.now(timezone.utc))
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    else:
        now_ts = now_ts.tz_convert("UTC")

    last_error: Optional[Exception] = None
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

            # Exclude any bar whose 5m window has not closed yet
            df = df[(df.index + pd.Timedelta(minutes=5)) <= now_ts]
            if df.empty:
                continue

            # CME futures on Yahoo Finance (GC=F / MGC=F) have a ~10-minute delay, so
            # the newest candle with age < 15m (or Volume == 0) can still receive ticks.
            # Drop any such bar to guarantee zero repainting on confirmed closes.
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
                return df, ticker
        except Exception as exc:
            last_error = exc
            logger.warning("Feed fetch failed for %s: %s", ticker, exc)

    raise RuntimeError(f"All 5m Gold feeds failed ({tickers}): {last_error}")


def prepare_indicators_and_ranges(df: pd.DataFrame) -> pd.DataFrame:
    """Compute 14-period Wilder ATR and London/NY ORB ranges."""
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


def _empty_state() -> dict[str, Any]:
    """Return a clean default scanner state dictionary."""
    return {
        "sent_signals": [],
        "session_directions": {},
        "active_trade": None,
        "last_evaluated_bar": None,
    }


def load_state(path: Path = STATE_PATH) -> dict[str, Any]:
    """Load persisted scanner state from JSON, or return empty defaults."""
    if not path.exists():
        return _empty_state()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return _empty_state()
        base = _empty_state()
        base.update(data)
        return base
    except Exception as exc:
        logger.warning("Could not load %s (%s); starting fresh state", path, exc)
        return _empty_state()


def save_state(state: dict[str, Any], path: Path = STATE_PATH) -> None:
    """Atomically persist scanner state to disk."""
    # Keep bounded history of sent keys and session direction flags
    if len(state.get("sent_signals", [])) > 500:
        state["sent_signals"] = state["sent_signals"][-500:]
    sess_dirs = state.get("session_directions", {})
    if len(sess_dirs) > 60:
        recent_keys = sorted(sess_dirs.keys())[-60:]
        state["session_directions"] = {k: sess_dirs[k] for k in recent_keys}

    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def _update_active_trade(
    active_trade: Optional[dict[str, Any]],
    bar_ts: pd.Timestamp,
    bar_open: float,
    bar_high: float,
    bar_low: float,
    mins: int,
) -> Optional[dict[str, Any]]:
    """Advance virtual trade state using worst-case SL-first bar checks."""
    if active_trade is None:
        return None
    entry_ts = pd.Timestamp(active_trade["bar_time"])
    if bar_ts <= entry_ts:
        return active_trade

    direction = active_trade["direction"]
    sl = float(active_trade["sl"])
    tp = float(active_trade["tp"])
    entry_date = active_trade["entry_date"]
    bar_date = bar_ts.strftime("%Y-%m-%d")

    if mins >= HARD_FLAT_MINUTES or bar_date > entry_date:
        logger.info("Virtual trade closed (HARD_FLAT_2055 at %.2f)", bar_open)
        return None
    if (bar_low <= sl) if direction == "BUY" else (bar_high >= sl):
        logger.info("Virtual trade closed (SL %.2f hit)", sl)
        return None
    if (bar_high >= tp) if direction == "BUY" else (bar_low <= tp):
        logger.info("Virtual trade closed (TP %.2f hit)", tp)
        return None
    return active_trade


def evaluate_bars(
    df: pd.DataFrame,
    state: dict[str, Any],
    evaluate_latest_only: bool = True,
) -> list[ORBSignal]:
    """Evaluate closed M5 bars against London & NY ORB rules, mutating state."""
    if len(df) < 2:
        return []

    signals: list[ORBSignal] = []
    sent_set = set(state.get("sent_signals", []))
    sess_dirs: dict[str, list[str]] = state.get("session_directions", {})
    active_trade: Optional[dict[str, Any]] = state.get("active_trade")

    last_eval_str = state.get("last_evaluated_bar")
    last_eval_ts = pd.Timestamp(last_eval_str) if last_eval_str else None

    if evaluate_latest_only and last_eval_ts is None:
        start_idx = len(df) - 1
    elif evaluate_latest_only and last_eval_ts is not None:
        unseen_mask = df.index > last_eval_ts
        if not unseen_mask.any():
            return []
        start_idx = max(1, int(np.argmax(unseen_mask)))
    else:
        start_idx = 1

    for k in range(max(1, start_idx), len(df)):
        bar_ts = df.index[k]
        bar_open = float(df["Open"].iloc[k])
        bar_high = float(df["High"].iloc[k])
        bar_low = float(df["Low"].iloc[k])
        bar_close = float(df["Close"].iloc[k])
        prev_close = float(df["Close"].iloc[k - 1])
        atr_val = float(df["atr14"].iloc[k])
        mins = int(df["mins"].iloc[k])
        is_wk = bool(df["is_weekday"].iloc[k])
        day_str = bar_ts.strftime("%Y-%m-%d")

        # 1. Manage existing virtual trade before checking new entries
        active_trade = _update_active_trade(
            active_trade, bar_ts, bar_open, bar_high, bar_low, mins
        )

        # 2. Check active session breakout conditions on closed bar k
        bar_range = bar_high - bar_low
        if (
            active_trade is None
            and is_wk
            and mins < HARD_FLAT_MINUTES
            and math.isfinite(atr_val)
            and atr_val > 0.0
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
                used_dirs = set(sess_dirs.get(sess_key, []))

                raw_long = (
                    (bar_close > orh)
                    and (prev_close <= orh)
                    and (bar_close > bar_open)
                )
                raw_short = (
                    (bar_close < orl)
                    and (prev_close >= orl)
                    and (bar_close < bar_open)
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
                        signals.append(sig)
                        sent_set.add(sig.key)
                        sess_dirs.setdefault(sess_key, []).append(direction)
                        active_trade = {
                            "session": sess_name,
                            "direction": direction,
                            "bar_time": bar_ts.isoformat(),
                            "entry_date": day_str,
                            "entry": bar_close,
                            "sl": sl_px,
                            "tp": tp_px,
                        }
                break

        state["last_evaluated_bar"] = bar_ts.isoformat()

    state["sent_signals"] = sorted(sent_set)
    state["session_directions"] = sess_dirs
    state["active_trade"] = active_trade
    return signals


def post_webhook(payload: str, webhook_url: str, webhook_secret: str) -> dict[str, Any]:
    """POST formatted alert string to the local Telegram bridge webhook."""
    if not webhook_secret:
        raise RuntimeError(f"WEBHOOK_SECRET missing in {ENV_PATH}")
    with httpx.Client(timeout=10.0) as client:
        resp = client.post(
            webhook_url,
            params={"token": webhook_secret},
            content=payload.encode("utf-8"),
            headers={"Content-Type": "text/plain; charset=utf-8"},
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"Webhook HTTP {resp.status_code}: {resp.text}")
        return resp.json()


def _seconds_until_next_wake(offset_sec: int = WAKE_OFFSET_SECONDS) -> float:
    """Compute sleep seconds until the next 5m close + offset (:00:03, :05:03, ... UTC)."""
    now_epoch = time.time()
    next_slot = (math.floor((now_epoch - offset_sec) / 300.0) + 1) * 300.0 + offset_sec
    return max(0.5, next_slot - now_epoch)


def run_dry_run(webhook_url: str) -> int:
    """Evaluate historical session bars and print ORB metrics + sample alert payload."""
    df_raw, active_ticker = fetch_closed_m5_candles()
    df = prepare_indicators_and_ranges(df_raw)

    logger.info(
        "Active data feed: yfinance ticker=%s | closed_bars=%d | latest_bar=%s",
        active_ticker,
        len(df),
        df.index[-1].isoformat(),
    )

    # Simulate across all fetched bars on an ephemeral state (does not touch disk)
    sim_state = _empty_state()
    hist_signals = evaluate_bars(df, sim_state, evaluate_latest_only=False)

    # Locate the latest bar belonging to an active London or NY session with valid ORB
    latest_sess_row = None
    latest_sess_name = None
    latest_sess_ts = None
    for k in range(len(df) - 1, -1, -1):
        mins = int(df["mins"].iloc[k])
        is_wk = bool(df["is_weekday"].iloc[k])
        if not is_wk:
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

    print("=== XAUUSD 5m ORB Scanner Dry Run ===")
    print(f"Active Ticker        : {active_ticker} (yfinance)")
    print(f"Latest Closed Bar    : {df.index[-1].strftime('%Y-%m-%d %H:%M UTC')} (Close={df['Close'].iloc[-1]:.2f})")
    print(f"Latest ATR(14)       : {df['atr14'].iloc[-1]:.2f}")

    if latest_sess_row is not None and latest_sess_name is not None and latest_sess_ts is not None:
        orh = float(latest_sess_row[f"{latest_sess_name}_or_high"])
        orl = float(latest_sess_row[f"{latest_sess_name}_or_low"])
        atr_val = float(latest_sess_row["atr14"])
        close_px = float(latest_sess_row["Close"])
        print(f"Latest Session Bar   : {latest_sess_ts.strftime('%Y-%m-%d %H:%M UTC')} ({latest_sess_name})")
        print(f"Session ORB High/Low : {orh:.2f} / {orl:.2f} (ATR={atr_val:.2f})")

        if hist_signals:
            sample = hist_signals[-1]
            print(f"Latest Historical Hit: {sample.key} (of {len(hist_signals)} signals in 5d window)")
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
            print("Latest Historical Hit: None in 5d window (showing sample payload from latest session bar)")

        print(f"Target Webhook       : {webhook_url}?token=<WEBHOOK_SECRET>")
        print(f"Sample Payload       :\n{sample.format_payload()}")
    else:
        print("No valid London/NY session bar with complete ORB range found in fetched 5d window.")

    return 0


def run_live_loop(webhook_url: str) -> int:
    """Run continuous 24/7 loop aligned to 5m bar closes (+3s UTC)."""
    signal.signal(signal.SIGINT, _handle_stop_signal)
    signal.signal(signal.SIGTERM, _handle_stop_signal)

    webhook_secret = _load_webhook_secret()
    if not webhook_secret:
        logger.error("WEBHOOK_SECRET is missing in %s; cannot start scanner.", ENV_PATH)
        return 1

    # Probe active feed on startup so the active ticker is logged immediately
    active_ticker = "unknown"
    try:
        df_init, active_ticker = fetch_closed_m5_candles()
        logger.info(
            "Startup feed check OK | Active ticker=%s | closed_bars=%d | latest_closed=%s",
            active_ticker,
            len(df_init),
            df_init.index[-1].strftime("%Y-%m-%d %H:%M UTC"),
        )
    except Exception as exc:
        logger.warning("Startup feed probe failed (will retry in loop): %s", exc)

    while not _STOP_REQUESTED:
        try:
            df_raw, active_ticker = fetch_closed_m5_candles()
            df = prepare_indicators_and_ranges(df_raw)
            state = load_state()
            new_signals = evaluate_bars(df, state, evaluate_latest_only=True)

            if new_signals:
                now_ts = pd.Timestamp(datetime.now(timezone.utc))
                for sig in new_signals:
                    age = now_ts - sig.bar_time
                    if age > pd.Timedelta(minutes=45):
                        logger.warning(
                            "Skipping stale signal [%s] (age=%s > 45m)",
                            sig.key,
                            age,
                        )
                        continue
                    payload = sig.format_payload()
                    resp = post_webhook(payload, webhook_url, webhook_secret)
                    logger.info(
                        "Alert sent [%s] ticker=%s msg_id=%s",
                        sig.key,
                        active_ticker,
                        resp.get("telegram_message_id"),
                    )
            else:
                latest_ts = df.index[-1].strftime("%Y-%m-%d %H:%M UTC")
                logger.info(
                    "Scan complete | ticker=%s | latest_closed=%s | close=%.2f | atr14=%.2f | signals=0",
                    active_ticker,
                    latest_ts,
                    float(df["Close"].iloc[-1]),
                    float(df["atr14"].iloc[-1]),
                )

            save_state(state)
        except Exception:
            logger.exception("Error during scan cycle")

        sleep_sec = _seconds_until_next_wake(WAKE_OFFSET_SECONDS)
        next_wake_utc = datetime.now(timezone.utc) + timedelta(seconds=sleep_sec)
        logger.info("Sleeping %.1fs until %s", sleep_sec, next_wake_utc.strftime("%H:%M:%S UTC"))

        # Sleep in 1s slices so SIGTERM exits promptly
        deadline = time.monotonic() + sleep_sec
        while not _STOP_REQUESTED and time.monotonic() < deadline:
            time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))

    logger.info("Scanner stopped cleanly.")
    return 0


def main() -> int:
    """CLI entrypoint for live 24/7 scanning or single-shot --dry-run verification."""
    parser = argparse.ArgumentParser(description="XAUUSD 5m Multi-Session ORB Live Scanner")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate latest historical session bar and print ORB/ATR + sample payload without sending alerts.",
    )
    parser.add_argument(
        "--webhook-url",
        default=DEFAULT_WEBHOOK_URL,
        help=f"Target webhook endpoint (default: {DEFAULT_WEBHOOK_URL})",
    )
    args = parser.parse_args()

    if args.dry_run:
        return run_dry_run(args.webhook_url)
    return run_live_loop(args.webhook_url)


if __name__ == "__main__":
    raise SystemExit(main())

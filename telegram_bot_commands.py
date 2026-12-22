"""Telegram Long-Polling Command Listener for the XAUUSD 5m ORB Scanner.

Listens via Telegram Bot API `getUpdates` (restricted strictly to
`TELEGRAM_CHAT_ID` from `.env`) and responds on demand to:
- `/signal`, `/position` -> live `get_current_signal_html()` active trade / FLAT report
- `/status`, `/analyze`, `/orb` -> live `get_market_analysis_html()` report
- `/stats`, `/perf` -> live `get_stats_html()` closed-trade performance report
- `/today` -> live `get_daily_recap_html()` today's UTC recap report
- `/history` -> live `get_recent_history_html()` last 8 closed trades report
- `/pause`, `/resume` -> toggle `manual_paused` in `scanner_state.json`
- `/help` -> brief command reference
"""

from __future__ import annotations

import html
import json
import logging
import math
import os
import signal
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx

from cloud_orb_scanner import (
    STATE_PATH,
    TELEGRAM_API_BASE,
    TRADE_HISTORY_PATH,
    _fetch_github_state,
    _fetch_github_trade_history,
    _get_github_token,
    _get_telegram_config,
    _parse_history_freshness,
    _parse_state_freshness,
    _push_github_file,
    get_current_signal_html,
    get_daily_recap_html,
    get_market_analysis_html,
    get_recent_history_html,
    get_stats_html,
    load_state,
    load_trade_history,
    run_once,
    save_state,
    save_trade_history,
    set_manual_paused,
)

POLL_TIMEOUT_SECONDS = 30
RETRY_SLEEP_SECONDS = 5
EMBEDDED_SCAN_INTERVAL_SECONDS = 300
EMBEDDED_SCAN_OFFSET_SECONDS = 60  # :01, :06, :11, ... UTC

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("telegram_bot_commands")

_STOP_REQUESTED = False
_STOP_EVENT = threading.Event()
_SCANNER_LOCK = threading.Lock()


class _HealthCheckHandler(BaseHTTPRequestHandler):
    """Minimal HTTP health-check handler for cloud container platforms."""

    def _write_json(self, status_code: int, payload: dict[str, str], send_body: bool) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if send_body:
            self.wfile.write(body)

    def _handle(self, send_body: bool) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/health"):
            self._write_json(200, {"status": "ok"}, send_body=send_body)
        else:
            self._write_json(404, {"status": "not_found"}, send_body=send_body)

    def do_GET(self) -> None:  # noqa: N802
        """Respond to GET / and /health checks."""
        self._handle(send_body=True)

    def do_HEAD(self) -> None:  # noqa: N802
        """Respond to HEAD / and /health probes."""
        self._handle(send_body=False)

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress noisy per-probe access logs."""
        return


def _start_health_server() -> ThreadingHTTPServer:
    """Start background HTTP health-check server on 0.0.0.0:$PORT (default 8080)."""
    port_str = os.environ.get("PORT", "8080").strip() or "8080"
    port = int(port_str)
    server = ThreadingHTTPServer(("0.0.0.0", port), _HealthCheckHandler)
    thread = threading.Thread(
        target=server.serve_forever,
        name="health-check-server",
        daemon=True,
    )
    thread.start()
    logger.info("Health-check HTTP server listening on 0.0.0.0:%s", port)
    return server


def _handle_stop_signal(signum: int, _frame: Any) -> None:
    """Handle SIGINT/SIGTERM for graceful daemon shutdown."""
    global _STOP_REQUESTED
    logger.info("Received signal %s; stopping Telegram command listener...", signum)
    _STOP_REQUESTED = True
    _STOP_EVENT.set()


def _is_embedded_scanner_enabled() -> bool:
    """Return True when ENABLE_EMBEDDED_SCANNER is enabled (defaults to on)."""
    raw = os.environ.get("ENABLE_EMBEDDED_SCANNER", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _is_in_scan_window(now_utc: datetime) -> bool:
    """Return True during Mon-Fri 00:00-21:59 UTC."""
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    else:
        now_utc = now_utc.astimezone(timezone.utc)
    return now_utc.weekday() < 5 and 0 <= now_utc.hour <= 21


def _seconds_until_next_aligned_scan(
    now_epoch: float | None = None,
    interval_sec: int = EMBEDDED_SCAN_INTERVAL_SECONDS,
    offset_sec: int = EMBEDDED_SCAN_OFFSET_SECONDS,
) -> float:
    """Compute seconds until the next aligned scan slot (:01, :06, :11, ... UTC)."""
    if now_epoch is None:
        now_epoch = time.time()
    next_slot = (
        math.floor((now_epoch - offset_sec) / float(interval_sec)) + 1
    ) * float(interval_sec) + offset_sec
    return max(0.5, next_slot - now_epoch)


def _read_bytes_or_none(path: Path) -> bytes | None:
    """Return raw file bytes if present, else None."""
    try:
        return path.read_bytes() if path.exists() else None
    except OSError:
        return None


def _hydrate_state_from_github() -> None:
    """Pull fresher scanner_state.json / trade_history.json from GitHub on startup."""
    if not _get_github_token():
        return
    with _SCANNER_LOCK:
        try:
            local_state = load_state(STATE_PATH)
            remote_state = _fetch_github_state()
            if remote_state is not None and _parse_state_freshness(remote_state) > _parse_state_freshness(local_state):
                save_state(remote_state, STATE_PATH)
                logger.info("Hydrated fresher scanner_state.json from GitHub")
        except Exception as exc:
            logger.warning("Startup GitHub state hydration failed: %s", exc)

        try:
            local_history = load_trade_history(TRADE_HISTORY_PATH)
            remote_history = _fetch_github_trade_history()
            if remote_history is not None and _parse_history_freshness(remote_history) > _parse_history_freshness(local_history):
                save_trade_history(remote_history, TRADE_HISTORY_PATH)
                logger.info("Hydrated fresher trade_history.json from GitHub")
        except Exception as exc:
            logger.warning("Startup GitHub trade history hydration failed: %s", exc)


def _sync_state_files_to_github(
    prev_state_bytes: bytes | None,
    prev_history_bytes: bytes | None,
) -> None:
    """Push changed state/history files to GitHub when GITHUB_TOKEN is configured."""
    if not _get_github_token():
        return
    cur_history_bytes = _read_bytes_or_none(TRADE_HISTORY_PATH)
    if cur_history_bytes is not None and cur_history_bytes != prev_history_bytes:
        _push_github_file(
            "trade_history.json",
            TRADE_HISTORY_PATH,
            "chore: update trade history [skip ci]",
        )
    cur_state_bytes = _read_bytes_or_none(STATE_PATH)
    if cur_state_bytes is not None and cur_state_bytes != prev_state_bytes:
        _push_github_file(
            "scanner_state.json",
            STATE_PATH,
            "chore: update scanner state [skip ci]",
        )


def _embedded_scanner_loop() -> None:
    """Run cloud_orb_scanner.run_once() every 5m aligned to :01/:06/:11 UTC (Mon-Fri 00-21)."""
    _hydrate_state_from_github()
    logger.info(
        "Embedded 5m ORB scanner thread started (Mon-Fri 00:00-21:59 UTC, aligned +%ss)",
        EMBEDDED_SCAN_OFFSET_SECONDS,
    )
    while not _STOP_EVENT.is_set():
        sleep_sec = _seconds_until_next_aligned_scan()
        next_wake = datetime.now(timezone.utc) + timedelta(seconds=sleep_sec)
        logger.debug("Embedded scanner sleeping %.1fs until %s", sleep_sec, next_wake.strftime("%H:%M:%S UTC"))
        if _STOP_EVENT.wait(timeout=sleep_sec):
            break

        now_utc = datetime.now(timezone.utc)
        if not _is_in_scan_window(now_utc):
            continue

        if not _SCANNER_LOCK.acquire(blocking=False):
            logger.info("Skipping embedded scan cycle; scanner lock is busy")
            continue

        try:
            prev_state_bytes = _read_bytes_or_none(STATE_PATH)
            prev_history_bytes = _read_bytes_or_none(TRADE_HISTORY_PATH)
            rc = run_once(
                state_path=STATE_PATH,
                history_path=TRADE_HISTORY_PATH,
                now_utc=now_utc,
            )
            if rc == 0:
                _sync_state_files_to_github(prev_state_bytes, prev_history_bytes)
            else:
                logger.warning("Embedded scan cycle exited with code %s", rc)
        except Exception:
            logger.exception("Embedded scan cycle failed")
        finally:
            _SCANNER_LOCK.release()

    logger.info("Embedded 5m ORB scanner thread stopped cleanly.")


def _start_embedded_scanner() -> threading.Thread | None:
    """Start background 5m ORB scanner daemon thread if ENABLE_EMBEDDED_SCANNER is on."""
    if not _is_embedded_scanner_enabled():
        logger.info("Embedded 5m ORB scanner disabled (ENABLE_EMBEDDED_SCANNER=%r)", os.environ.get("ENABLE_EMBEDDED_SCANNER"))
        return None
    thread = threading.Thread(
        target=_embedded_scanner_loop,
        name="embedded-orb-scanner",
        daemon=True,
    )
    thread.start()
    return thread


def _help_html() -> str:
    """Return formatted HTML help text for supported bot commands."""
    return "\n".join(
        [
            "🤖 <b>XAUUSD 5m ORB Bot Commands</b>",
            "",
            "• /status — Live market, ORB range, breakout distances, and session slots",
            "• /signal — Active holding signal (entry, PnL, SL/TP) or FLAT status",
            "• /stats — Performance summary (Win Rate, Profit Factor, Net PnL, last 5 trades)",
            "• /today — Today's UTC closed-trade recap & session breakdown",
            "• /history — Last 8 closed trades (UTC time, outcome, R)",
            "• /pause — Pause new breakout entries (open trade still managed)",
            "• /resume — Resume scanning for new breakout entries",
            "• /orb — Quick alias for live ORB status report",
            "• /help — Show this command list",
        ]
    )


def _build_inline_keyboard(current_view: str) -> dict[str, Any]:
    """Build 2x2 Telegram InlineKeyboardMarkup for interactive views."""
    return {
        "inline_keyboard": [
            [
                {"text": "🔄 Refresh", "callback_data": f"view:{current_view}"},
                {"text": "📡 Status", "callback_data": "view:status"},
            ],
            [
                {"text": "📅 Today", "callback_data": "view:today"},
                {"text": "📊 Stats", "callback_data": "view:stats"},
            ],
        ]
    }


def _render_view_html(view_name: str) -> tuple[str, str]:
    """Render HTML for a named interactive view; returns `(canonical_view, html)`."""
    if view_name == "signal":
        return "signal", get_current_signal_html()
    if view_name == "today":
        return "today", get_daily_recap_html()
    if view_name == "stats":
        return "stats", get_stats_html()
    if view_name == "history":
        return "history", get_recent_history_html()
    return "status", get_market_analysis_html()


def _send_html_message(
    client: httpx.Client,
    bot_token: str,
    chat_id: str,
    html_text: str,
    reply_markup: dict[str, Any] | None = None,
) -> None:
    """Send an HTML message via Telegram Bot API using the shared HTTP client."""
    url = f"{TELEGRAM_API_BASE}/bot{bot_token}/sendMessage"
    payload: dict[str, Any] = {
        "chat_id": chat_id,
        "text": html_text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup
    resp = client.post(url, json=payload, timeout=15.0)
    data = resp.json()
    if resp.status_code >= 400 or not data.get("ok", False):
        raise RuntimeError(
            f"Telegram sendMessage failed ({resp.status_code}): "
            f"{data.get('description', resp.text)}"
        )


def _edit_html_message(
    client: httpx.Client,
    bot_token: str,
    chat_id: str,
    message_id: int,
    html_text: str,
    reply_markup: dict[str, Any] | None = None,
) -> None:
    """Edit an existing Telegram HTML message in place, ignoring unmodified 400s."""
    url = f"{TELEGRAM_API_BASE}/bot{bot_token}/editMessageText"
    payload: dict[str, Any] = {
        "chat_id": chat_id,
        "message_id": int(message_id),
        "text": html_text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup
    resp = client.post(url, json=payload, timeout=15.0)
    data = resp.json()
    if data.get("ok", False):
        return
    desc = str(data.get("description", ""))
    if resp.status_code == 400 and "message is not modified" in desc.lower():
        return
    raise RuntimeError(
        f"Telegram editMessageText failed ({resp.status_code}): {desc or resp.text}"
    )


def _answer_callback_query(
    client: httpx.Client,
    bot_token: str,
    callback_query_id: str,
    text: str | None = None,
) -> None:
    """Acknowledge a Telegram inline button press (best-effort)."""
    if not callback_query_id:
        return
    payload: dict[str, Any] = {"callback_query_id": callback_query_id}
    if text:
        payload["text"] = text
    try:
        client.post(
            f"{TELEGRAM_API_BASE}/bot{bot_token}/answerCallbackQuery",
            json=payload,
            timeout=10.0,
        )
    except Exception as exc:
        logger.warning("answerCallbackQuery failed: %s", exc)


def _send_typing(client: httpx.Client, bot_token: str, chat_id: str) -> None:
    """Send 'typing' chat action while fetching market data (best-effort)."""
    try:
        client.post(
            f"{TELEGRAM_API_BASE}/bot{bot_token}/sendChatAction",
            json={"chat_id": chat_id, "action": "typing"},
            timeout=5.0,
        )
    except Exception:
        pass


def _register_bot_menu(client: httpx.Client, bot_token: str) -> None:
    """Ensure polling is unblocked and register command hints in Telegram UI."""
    try:
        client.post(
            f"{TELEGRAM_API_BASE}/bot{bot_token}/deleteWebhook",
            json={"drop_pending_updates": False},
            timeout=10.0,
        )
        client.post(
            f"{TELEGRAM_API_BASE}/bot{bot_token}/setMyCommands",
            json={
                "commands": [
                    {"command": "status", "description": "Live ORB & market status"},
                    {"command": "signal", "description": "Active trade or FLAT status"},
                    {"command": "stats", "description": "Performance stats & recent trades"},
                    {"command": "perf", "description": "Alias for /stats"},
                    {"command": "today", "description": "Today's UTC trade recap"},
                    {"command": "history", "description": "Last 8 closed trades"},
                    {"command": "pause", "description": "Pause new breakout entries"},
                    {"command": "resume", "description": "Resume breakout entries"},
                    {"command": "orb", "description": "Current Opening Range details"},
                    {"command": "help", "description": "List available commands"},
                ]
            },
            timeout=10.0,
        )
    except Exception as exc:
        logger.warning("Startup bot menu/webhook setup warning: %s", exc)


def _extract_command(text: str) -> str:
    """Normalize slash command token (handles '/status@BotName args')."""
    stripped = text.strip()
    if not stripped.startswith("/"):
        return ""
    return stripped.split()[0].split("@")[0].lower()


def _handle_callback_query(
    client: httpx.Client,
    bot_token: str,
    allowed_chat_id: str,
    callback_query: dict[str, Any],
) -> None:
    """Handle an inline keyboard callback_query for the authorized chat."""
    cb_id = str(callback_query.get("id") or "")
    msg = callback_query.get("message")
    if not isinstance(msg, dict):
        _answer_callback_query(client, bot_token, cb_id)
        return
    chat_id = str(msg.get("chat", {}).get("id", "")).strip()
    if chat_id != allowed_chat_id:
        return

    raw_data = str(callback_query.get("data") or "").strip()
    view_name = raw_data.split(":", 1)[1] if raw_data.startswith("view:") else "status"
    logger.info("Handling callback_query %r for authorized chat", raw_data)

    try:
        canonical_view, body_html = _render_view_html(view_name)
    except Exception as exc:
        logger.exception("Callback view %r failed", view_name)
        canonical_view = view_name if view_name in ("signal", "today", "stats", "history") else "status"
        body_html = (
            f"⚠️ <b>View Refresh Error</b>\n"
            f"<code>{html.escape(str(exc))}</code>"
        )

    msg_id = msg.get("message_id")
    kb = _build_inline_keyboard(canonical_view)
    try:
        if isinstance(msg_id, int):
            _edit_html_message(client, bot_token, allowed_chat_id, msg_id, body_html, reply_markup=kb)
        else:
            _send_html_message(client, bot_token, allowed_chat_id, body_html, reply_markup=kb)
    finally:
        _answer_callback_query(client, bot_token, cb_id)


def _handle_update(
    client: httpx.Client,
    bot_token: str,
    allowed_chat_id: str,
    update: dict[str, Any],
) -> None:
    """Process one Telegram update (message or callback_query) from the authorized chat."""
    cb = update.get("callback_query")
    if isinstance(cb, dict):
        _handle_callback_query(client, bot_token, allowed_chat_id, cb)
        return

    msg = update.get("message")
    if not isinstance(msg, dict):
        return
    chat_id = str(msg.get("chat", {}).get("id", "")).strip()
    if chat_id != allowed_chat_id:
        return

    cmd = _extract_command(str(msg.get("text") or ""))
    if cmd in ("/signal", "/position"):
        logger.info("Handling %s for authorized chat", cmd)
        _send_typing(client, bot_token, allowed_chat_id)
        try:
            signal_html = get_current_signal_html()
        except Exception as exc:
            logger.exception("Signal status check failed for %s", cmd)
            signal_html = (
                f"⚠️ <b>Signal Status Error</b>\n"
                f"<code>{html.escape(str(exc))}</code>"
            )
        _send_html_message(
            client,
            bot_token,
            allowed_chat_id,
            signal_html,
            reply_markup=_build_inline_keyboard("signal"),
        )
    elif cmd in ("/status", "/analyze", "/orb"):
        logger.info("Handling %s for authorized chat", cmd)
        _send_typing(client, bot_token, allowed_chat_id)
        try:
            report_html = get_market_analysis_html()
        except Exception as exc:
            logger.exception("Market analysis failed for %s", cmd)
            report_html = (
                f"⚠️ <b>Market Analysis Error</b>\n"
                f"<code>{html.escape(str(exc))}</code>"
            )
        _send_html_message(
            client,
            bot_token,
            allowed_chat_id,
            report_html,
            reply_markup=_build_inline_keyboard("status"),
        )
    elif cmd in ("/stats", "/perf"):
        logger.info("Handling %s for authorized chat", cmd)
        _send_typing(client, bot_token, allowed_chat_id)
        try:
            stats_html = get_stats_html()
        except Exception as exc:
            logger.exception("Stats report failed for %s", cmd)
            stats_html = (
                f"⚠️ <b>Stats Error</b>\n"
                f"<code>{html.escape(str(exc))}</code>"
            )
        _send_html_message(
            client,
            bot_token,
            allowed_chat_id,
            stats_html,
            reply_markup=_build_inline_keyboard("stats"),
        )
    elif cmd == "/today":
        logger.info("Handling %s for authorized chat", cmd)
        _send_typing(client, bot_token, allowed_chat_id)
        try:
            recap_html = get_daily_recap_html()
        except Exception as exc:
            logger.exception("Daily recap failed for %s", cmd)
            recap_html = (
                f"⚠️ <b>Daily Recap Error</b>\n"
                f"<code>{html.escape(str(exc))}</code>"
            )
        _send_html_message(
            client,
            bot_token,
            allowed_chat_id,
            recap_html,
            reply_markup=_build_inline_keyboard("today"),
        )
    elif cmd == "/history":
        logger.info("Handling %s for authorized chat", cmd)
        _send_typing(client, bot_token, allowed_chat_id)
        try:
            hist_html = get_recent_history_html()
        except Exception as exc:
            logger.exception("Trade history failed for %s", cmd)
            hist_html = (
                f"⚠️ <b>Trade History Error</b>\n"
                f"<code>{html.escape(str(exc))}</code>"
            )
        _send_html_message(
            client,
            bot_token,
            allowed_chat_id,
            hist_html,
            reply_markup=_build_inline_keyboard("history"),
        )
    elif cmd == "/pause":
        logger.info("Handling %s for authorized chat", cmd)
        try:
            with _SCANNER_LOCK:
                prev_state_bytes = _read_bytes_or_none(STATE_PATH)
                st = set_manual_paused(True)
                _sync_state_files_to_github(prev_state_bytes, _read_bytes_or_none(TRADE_HISTORY_PATH))
            active_note = (
                "\n• <b>Open Position:</b> Existing active trade will still be managed to SL/TP/BE/Hard Flat."
                if isinstance(st.get("active_trade"), dict)
                else ""
            )
            pause_html = (
                "⏸ <b>Scanner Paused (manual)</b>\n\n"
                "• New breakout entries are paused until you send /resume."
                f"{active_note}"
            )
        except Exception as exc:
            logger.exception("Pause command failed")
            pause_html = f"⚠️ <b>Pause Error</b>\n<code>{html.escape(str(exc))}</code>"
        _send_html_message(client, bot_token, allowed_chat_id, pause_html)
    elif cmd == "/resume":
        logger.info("Handling %s for authorized chat", cmd)
        try:
            with _SCANNER_LOCK:
                prev_state_bytes = _read_bytes_or_none(STATE_PATH)
                set_manual_paused(False)
                _sync_state_files_to_github(prev_state_bytes, _read_bytes_or_none(TRADE_HISTORY_PATH))
            resume_html = (
                "▶️ <b>Scanner Resumed</b>\n\n"
                "• Breakout entry scanning is active again."
            )
        except Exception as exc:
            logger.exception("Resume command failed")
            resume_html = f"⚠️ <b>Resume Error</b>\n<code>{html.escape(str(exc))}</code>"
        _send_html_message(client, bot_token, allowed_chat_id, resume_html)
    elif cmd in ("/help", "/start"):
        logger.info("Handling %s for authorized chat", cmd)
        _send_html_message(client, bot_token, allowed_chat_id, _help_html())


def run_polling() -> int:
    """Run blocking Telegram long-polling loop until SIGINT/SIGTERM."""
    signal.signal(signal.SIGINT, _handle_stop_signal)
    signal.signal(signal.SIGTERM, _handle_stop_signal)

    bot_token, chat_id = _get_telegram_config()
    if not bot_token or not chat_id:
        logger.error("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID in environment/.env")
        return 1

    health_server = _start_health_server()
    scanner_thread = _start_embedded_scanner()
    offset: int | None = None
    timeout_cfg = httpx.Timeout(POLL_TIMEOUT_SECONDS + 15.0, connect=10.0)
    try:
        with httpx.Client(timeout=timeout_cfg) as client:
            _register_bot_menu(client, bot_token)
            logger.info("Telegram command listener started (authorized chat_id=%s)", chat_id)

            while not _STOP_REQUESTED:
                try:
                    params: dict[str, Any] = {
                        "timeout": POLL_TIMEOUT_SECONDS,
                        "allowed_updates": ["message", "callback_query"],
                    }
                    if offset is not None:
                        params["offset"] = offset

                    resp = client.post(
                        f"{TELEGRAM_API_BASE}/bot{bot_token}/getUpdates",
                        json=params,
                    )
                    data = resp.json()
                    if resp.status_code >= 400 or not data.get("ok", False):
                        raise RuntimeError(
                            f"getUpdates error ({resp.status_code}): "
                            f"{data.get('description', resp.text)}"
                        )

                    for upd in data.get("result", []):
                        upd_id = upd.get("update_id")
                        if isinstance(upd_id, int):
                            offset = upd_id + 1
                        _handle_update(client, bot_token, chat_id, upd)

                except Exception as exc:
                    if _STOP_REQUESTED:
                        break
                    logger.warning("Polling error (%s); retrying in %ss...", exc, RETRY_SLEEP_SECONDS)
                    time.sleep(RETRY_SLEEP_SECONDS)
    finally:
        _STOP_EVENT.set()
        if scanner_thread is not None:
            scanner_thread.join(timeout=5.0)
        health_server.shutdown()
        health_server.server_close()

    logger.info("Telegram command listener stopped cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_polling())

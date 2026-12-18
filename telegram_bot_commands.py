"""Telegram Long-Polling Command Listener for the XAUUSD 5m ORB Scanner.

Listens via Telegram Bot API `getUpdates` (restricted strictly to
`TELEGRAM_CHAT_ID` from `.env`) and responds on demand to:
- `/signal`, `/position` -> live `get_current_signal_html()` active trade / FLAT report
- `/status`, `/analyze`, `/orb` -> live `get_market_analysis_html()` report
- `/stats`, `/perf` -> live `get_stats_html()` closed-trade performance report
- `/today` -> live `get_daily_recap_html()` today's UTC recap report
- `/help` -> brief command reference
"""

from __future__ import annotations

import html
import json
import logging
import os
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx

from cloud_orb_scanner import (
    TELEGRAM_API_BASE,
    _get_telegram_config,
    get_current_signal_html,
    get_daily_recap_html,
    get_market_analysis_html,
    get_stats_html,
)

POLL_TIMEOUT_SECONDS = 30
RETRY_SLEEP_SECONDS = 5

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("telegram_bot_commands")

_STOP_REQUESTED = False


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
            "• /orb — Quick alias for live ORB status report",
            "• /help — Show this command list",
        ]
    )


def _send_html_message(
    client: httpx.Client,
    bot_token: str,
    chat_id: str,
    html_text: str,
) -> None:
    """Send an HTML message via Telegram Bot API using the shared HTTP client."""
    url = f"{TELEGRAM_API_BASE}/bot{bot_token}/sendMessage"
    resp = client.post(
        url,
        json={
            "chat_id": chat_id,
            "text": html_text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        },
        timeout=15.0,
    )
    data = resp.json()
    if resp.status_code >= 400 or not data.get("ok", False):
        raise RuntimeError(
            f"Telegram sendMessage failed ({resp.status_code}): "
            f"{data.get('description', resp.text)}"
        )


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


def _handle_update(
    client: httpx.Client,
    bot_token: str,
    allowed_chat_id: str,
    update: dict[str, Any],
) -> None:
    """Process one Telegram update if it originates from the authorized chat."""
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
        _send_html_message(client, bot_token, allowed_chat_id, signal_html)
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
        _send_html_message(client, bot_token, allowed_chat_id, report_html)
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
        _send_html_message(client, bot_token, allowed_chat_id, stats_html)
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
        _send_html_message(client, bot_token, allowed_chat_id, recap_html)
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
                        "allowed_updates": ["message"],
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
        health_server.shutdown()
        health_server.server_close()

    logger.info("Telegram command listener stopped cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_polling())

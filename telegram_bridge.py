"""Lightweight FastAPI webhook bridge forwarding TradingView alerts to Telegram."""

from __future__ import annotations

import argparse
import asyncio
import email
import email.header
import hmac
import html
import imaplib
import json
import logging
import os
import re
import sys
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any, Optional

import httpx
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request, status

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_PATH)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("telegram_bridge")

TELEGRAM_API_BASE = "https://api.telegram.org"
TEST_MESSAGE = "✅ XAUUSD ORB Telegram Bridge Connected!"
SESSION_MAP = {"1": "ASIAN", "2": "LONDON", "3": "NY"}
TELEGRAM_MAX_LEN = 4096
GMAIL_IMAP_HOST = "imap.gmail.com"
TRADINGVIEW_SENDER = "noreply@tradingview.com"
IMAP_POLL_INTERVAL_SECONDS = 5


def _get_config() -> tuple[str, str, str]:
    """Load Telegram and webhook settings from environment (reloading .env)."""
    load_dotenv(dotenv_path=ENV_PATH, override=False)
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    webhook_secret = os.getenv("WEBHOOK_SECRET", "").strip()
    return bot_token, chat_id, webhook_secret


def _get_gmail_config() -> tuple[str, str]:
    """Load optional Gmail IMAP credentials from environment."""
    load_dotenv(dotenv_path=ENV_PATH, override=False)
    gmail_address = os.getenv("GMAIL_ADDRESS", "").strip()
    gmail_app_password = os.getenv("GMAIL_APP_PASSWORD", "").strip()
    return gmail_address, gmail_app_password


def _pick_emoji(text: str) -> str:
    """Choose status emoji for TradingView alert payloads."""
    upper = text.upper()
    if re.search(r"\b(TP\s*HIT|TAKE\s*PROFIT)\b", upper):
        return "🎯"
    if re.search(r"\b(SL\s*HIT|STOP\s*LOSS|BE\s*STOP)\b", upper):
        return "🛑"
    if re.search(r"\bFLAT\b", upper):
        return "⏱"
    if re.search(r"\b(BUY|LONG)\b", upper):
        return "🟢"
    if re.search(r"\b(SELL|SHORT)\b", upper):
        return "🔴"
    return "📣"


def _normalize_session_segment(key: str, val: str) -> tuple[str, str]:
    """Convert numeric session plot codes (1/2/3) into readable session names."""
    if key.lower().startswith("session"):
        mapped = SESSION_MAP.get(val.strip())
        if mapped:
            return "Session", mapped
    return key, val


def _extract_payload_text(raw_text: str) -> tuple[str, Optional[dict[str, Any]]]:
    """Parse raw TradingView webhook body as JSON (if applicable) or plain text."""
    stripped = raw_text.strip()
    if not stripped:
        return "", None

    if stripped[0] in ("{", "["):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                for key in ("message", "text", "alert", "body", "content"):
                    val = parsed.get(key)
                    if isinstance(val, str) and val.strip():
                        return val.strip(), parsed
                parts = [f"{k}: {v}" for k, v in parsed.items() if v is not None]
                return " | ".join(parts), parsed
            return json.dumps(parsed, ensure_ascii=False), None
        except json.JSONDecodeError:
            pass

    return stripped, None


def _inject_inferred_direction(text: str) -> str:
    """Infer BUY/SELL from Entry vs SL when explicit direction text is absent."""
    upper = text.upper()
    if re.search(
        r"\b(BUY|LONG|SELL|SHORT|TP\s*HIT|TAKE\s*PROFIT|SL\s*HIT|STOP\s*LOSS|BE\s*STOP|FLAT)\b",
        upper,
    ):
        return text

    entry_match = re.search(r"\bEntry\s*:\s*(-?\d+(?:\.\d+)?)", text, re.IGNORECASE)
    if not entry_match:
        entry_match = re.search(r"\bORB\s+(-?\d+(?:\.\d+)?)", text, re.IGNORECASE)
    sl_match = re.search(r"\bSL\s*:\s*(-?\d+(?:\.\d+)?)", text, re.IGNORECASE)

    if not entry_match or not sl_match:
        return text

    try:
        entry_val = float(entry_match.group(1))
        sl_val = float(sl_match.group(1))
    except ValueError:
        return text

    if entry_val > sl_val:
        inferred_dir = "BUY"
    elif entry_val < sl_val:
        inferred_dir = "SELL"
    else:
        return text

    updated = re.sub(
        r"^([^\n|]*?\bORB)\s+(-?\d+(?:\.\d+)?)",
        rf"\1 {inferred_dir} | Entry: \2",
        text,
        count=1,
        flags=re.IGNORECASE,
    )
    if updated != text:
        return updated

    if "|" in text:
        head, rest = text.split("|", 1)
        return f"{head.strip()} {inferred_dir} | {rest.lstrip()}"
    return f"{inferred_dir} | {text}"


def format_alert_html(raw_text: str) -> str:
    """Format a TradingView plain-text or JSON alert into clean Telegram HTML."""
    text, json_obj = _extract_payload_text(raw_text)
    if not text:
        return "📣 <b>TradingView Alert</b>\n<i>(empty payload)</i>"

    text = _inject_inferred_direction(text)
    emoji = _pick_emoji(text)

    if "|" in text:
        segments = [seg.strip() for seg in text.split("|") if seg.strip()]
        header = html.escape(segments[0], quote=False)
        lines = [f"{emoji} <b>{header}</b>", ""]
        for seg in segments[1:]:
            if ":" in seg:
                key, val = seg.split(":", 1)
                key_clean, val_clean = _normalize_session_segment(key.strip(), val.strip())
                lines.append(
                    f"• <b>{html.escape(key_clean, quote=False)}:</b> "
                    f"<code>{html.escape(val_clean, quote=False)}</code>"
                )
            else:
                lines.append(f"• <code>{html.escape(seg, quote=False)}</code>")
        formatted = "\n".join(lines)
    elif json_obj is not None and len(json_obj) > 1 and not any(
        k in json_obj for k in ("message", "text", "alert", "body", "content")
    ):
        lines = [f"{emoji} <b>TradingView Alert</b>", ""]
        for k, v in json_obj.items():
            if v is not None:
                lines.append(
                    f"• <b>{html.escape(str(k), quote=False)}:</b> "
                    f"<code>{html.escape(str(v), quote=False)}</code>"
                )
        formatted = "\n".join(lines)
    else:
        raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        title = html.escape(raw_lines[0], quote=False)
        body = "\n".join(html.escape(ln, quote=False) for ln in raw_lines[1:])
        formatted = f"{emoji} <b>{title}</b>" + (f"\n\n{body}" if body else "")

    if len(formatted) > TELEGRAM_MAX_LEN:
        formatted = formatted[: TELEGRAM_MAX_LEN - 3] + "..."
    return formatted


async def send_telegram_message(
    client: httpx.AsyncClient,
    bot_token: str,
    chat_id: str,
    text: str,
    parse_mode: str = "HTML",
) -> dict[str, Any]:
    """POST a message to the Telegram Bot API sendMessage endpoint."""
    url = f"{TELEGRAM_API_BASE}/bot{bot_token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": parse_mode,
        "disable_web_page_preview": True,
    }
    response = await client.post(url, json=payload, timeout=10.0)
    try:
        data = response.json()
    except ValueError:
        data = {"ok": False, "description": response.text}

    if response.status_code >= 400 or not data.get("ok", False):
        desc = data.get("description", response.text)
        raise RuntimeError(f"Telegram API error ({response.status_code}): {desc}")
    return data


def send_test_message_sync() -> None:
    """Send the startup verification test message synchronously via Telegram Bot API."""
    bot_token, chat_id, _ = _get_config()
    if not bot_token or not chat_id:
        raise RuntimeError(
            f"Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID in {ENV_PATH}"
        )

    url = f"{TELEGRAM_API_BASE}/bot{bot_token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": TEST_MESSAGE,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    with httpx.Client(timeout=10.0) as client:
        response = client.post(url, json=payload)
        data = response.json()
        if response.status_code >= 400 or not data.get("ok", False):
            raise RuntimeError(
                f"Telegram API error ({response.status_code}): {data.get('description', response.text)}"
            )


def _decode_mime_header(value: Optional[str]) -> str:
    """Decode RFC 2047 encoded email header strings safely."""
    if not value:
        return ""
    parts: list[str] = []
    for chunk, charset in email.header.decode_header(value):
        if isinstance(chunk, bytes):
            parts.append(chunk.decode(charset or "utf-8", errors="replace"))
        else:
            parts.append(chunk)
    return "".join(parts).strip()


def _extract_email_alert_text(raw_email_bytes: bytes) -> str:
    """Extract TradingView alert payload text from a raw RFC822 email."""
    msg = email.message_from_bytes(raw_email_bytes)
    subject = _decode_mime_header(msg.get("Subject"))

    plain_parts: list[str] = []
    html_parts: list[str] = []

    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_maintype() == "multipart":
                continue
            if "attachment" in (part.get("Content-Disposition") or "").lower():
                continue
            payload = part.get_payload(decode=True)
            if payload is None:
                continue
            charset = part.get_content_charset() or "utf-8"
            decoded = payload.decode(charset, errors="replace")
            ctype = part.get_content_type()
            if ctype == "text/plain":
                plain_parts.append(decoded)
            elif ctype == "text/html":
                html_parts.append(decoded)
    else:
        payload = msg.get_payload(decode=True)
        if payload is not None:
            charset = msg.get_content_charset() or "utf-8"
            decoded = payload.decode(charset, errors="replace")
            if msg.get_content_type() == "text/html":
                html_parts.append(decoded)
            else:
                plain_parts.append(decoded)

    body_text = "\n".join(plain_parts).strip()
    if not body_text and html_parts:
        raw_html = "\n".join(html_parts)
        cleaned = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.I | re.S)
        cleaned = re.sub(r"<br\s*/?>", "\n", cleaned, flags=re.I)
        cleaned = re.sub(r"</(p|div|tr|li|h[1-6])>", "\n", cleaned, flags=re.I)
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        body_text = html.unescape(cleaned)

    lines = [re.sub(r"\s+", " ", ln).strip() for ln in body_text.splitlines()]
    lines = [ln for ln in lines if ln]

    pipe_lines = [ln for ln in lines if "|" in ln]
    if pipe_lines:
        return "\n".join(pipe_lines)

    filtered: list[str] = []
    footer_markers = (
        "this email was sent",
        "manage your alerts",
        "unsubscribe",
        "tradingview.com",
        "open chart",
    )
    for ln in lines:
        low = ln.lower()
        if low.startswith(("http://", "https://")) or any(m in low for m in footer_markers):
            continue
        filtered.append(ln)

    if filtered:
        return "\n".join(filtered)
    return subject


def _fetch_unseen_tv_emails_sync(gmail_address: str, gmail_app_password: str) -> list[str]:
    """Connect to Gmail IMAP, fetch unseen TradingView alert emails, and mark as Seen."""
    alerts: list[str] = []
    mail = imaplib.IMAP4_SSL(GMAIL_IMAP_HOST, timeout=15)
    try:
        mail.login(gmail_address, gmail_app_password)
        select_status, _ = mail.select("INBOX")
        if select_status != "OK":
            raise RuntimeError(f"IMAP select INBOX failed: {select_status}")

        search_status, data = mail.search(
            None, f'(UNSEEN FROM "{TRADINGVIEW_SENDER}")'
        )
        if search_status != "OK" or not data or not data[0]:
            return alerts

        for msg_num in data[0].split():
            fetch_status, msg_data = mail.fetch(msg_num, "(RFC822)")
            if fetch_status != "OK" or not msg_data:
                continue
            raw_bytes: Optional[bytes] = None
            for item in msg_data:
                if isinstance(item, tuple) and len(item) >= 2 and isinstance(item[1], bytes):
                    raw_bytes = item[1]
                    break
            if raw_bytes is None:
                continue

            mail.store(msg_num, "+FLAGS", "\\Seen")
            extracted = _extract_email_alert_text(raw_bytes)
            if extracted:
                alerts.append(extracted)
    finally:
        with suppress(Exception):
            mail.close()
        with suppress(Exception):
            mail.logout()
    return alerts


async def gmail_imap_poller(application: FastAPI) -> None:
    """Poll Gmail IMAP every 5 seconds for unseen TradingView alerts and forward to Telegram."""
    logger.info("Started gmail_imap_poller background task (interval=%ss)", IMAP_POLL_INTERVAL_SECONDS)
    while True:
        try:
            gmail_address, gmail_app_password = _get_gmail_config()
            if gmail_address and gmail_app_password:
                alerts = await asyncio.to_thread(
                    _fetch_unseen_tv_emails_sync,
                    gmail_address,
                    gmail_app_password,
                )
                if alerts:
                    bot_token, chat_id, _ = _get_config()
                    if not bot_token or not chat_id:
                        logger.error("Cannot forward Gmail alerts: Telegram credentials missing")
                    else:
                        client: httpx.AsyncClient = application.state.http_client
                        for raw_alert in alerts:
                            formatted_html = format_alert_html(raw_alert)
                            tg_resp = await send_telegram_message(
                                client=client,
                                bot_token=bot_token,
                                chat_id=chat_id,
                                text=formatted_html,
                                parse_mode="HTML",
                            )
                            message_id = tg_resp.get("result", {}).get("message_id")
                            logger.info(
                                "Forwarded Gmail TradingView alert to Telegram (message_id=%s)",
                                message_id,
                            )
        except asyncio.CancelledError:
            logger.info("Stopping gmail_imap_poller background task")
            raise
        except Exception:
            logger.exception("Error in gmail_imap_poller iteration")

        await asyncio.sleep(IMAP_POLL_INTERVAL_SECONDS)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Manage shared AsyncClient and optional Gmail IMAP poller across app lifecycle."""
    application.state.http_client = httpx.AsyncClient(timeout=10.0)
    gmail_address, gmail_app_password = _get_gmail_config()
    poller_task: Optional[asyncio.Task[None]] = None
    if gmail_address and gmail_app_password:
        poller_task = asyncio.create_task(
            gmail_imap_poller(application),
            name="gmail_imap_poller",
        )
    else:
        logger.info("Gmail IMAP poller disabled (GMAIL_ADDRESS / GMAIL_APP_PASSWORD not set)")

    application.state.gmail_poller_task = poller_task
    try:
        yield
    finally:
        if poller_task is not None:
            poller_task.cancel()
            with suppress(asyncio.CancelledError):
                await poller_task
        await application.state.http_client.aclose()


app = FastAPI(
    title="XAUUSD ORB Telegram Webhook Bridge",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, Any]:
    """Liveness and configuration readiness endpoint."""
    bot_token, chat_id, webhook_secret = _get_config()
    gmail_address, gmail_app_password = _get_gmail_config()
    return {
        "status": "ok",
        "service": "telegram_bridge",
        "telegram_configured": bool(bot_token and chat_id),
        "webhook_secret_configured": bool(webhook_secret),
        "gmail_poller_configured": bool(gmail_address and gmail_app_password),
    }


@app.post("/webhook")
async def webhook(
    request: Request,
    token: Optional[str] = Query(default=None),
) -> dict[str, Any]:
    """Receive TradingView webhook alerts and forward formatted HTML to Telegram."""
    bot_token, chat_id, webhook_secret = _get_config()

    if not webhook_secret or not token or not hmac.compare_digest(token, webhook_secret):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: invalid or missing webhook token.",
        )

    if not bot_token or not chat_id:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server misconfigured: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing.",
        )

    raw_bytes = await request.body()
    raw_text = raw_bytes.decode("utf-8", errors="replace").strip()
    if not raw_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty webhook payload.",
        )

    formatted_html = format_alert_html(raw_text)
    client: httpx.AsyncClient = request.app.state.http_client
    try:
        tg_resp = await send_telegram_message(
            client=client,
            bot_token=bot_token,
            chat_id=chat_id,
            text=formatted_html,
            parse_mode="HTML",
        )
    except Exception as exc:
        logger.exception("Failed to forward alert to Telegram")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Telegram delivery failed: {exc}",
        ) from exc

    message_id = tg_resp.get("result", {}).get("message_id")
    logger.info("Forwarded alert to Telegram (message_id=%s)", message_id)
    return {"status": "sent", "telegram_message_id": message_id}


def main() -> int:
    """CLI entrypoint supporting --test connectivity check and uvicorn startup."""
    parser = argparse.ArgumentParser(description="TradingView -> Telegram Webhook Bridge")
    parser.add_argument(
        "--test",
        action="store_true",
        help="Send a startup test message to Telegram and exit.",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    args = parser.parse_args()

    if args.test:
        try:
            send_test_message_sync()
            print(f"Sent test message to Telegram: {TEST_MESSAGE}")
            return 0
        except Exception as exc:
            print(f"Telegram test failed: {exc}", file=sys.stderr)
            return 1

    uvicorn.run("telegram_bridge:app", host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

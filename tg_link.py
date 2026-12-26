"""One shared Forestly Telegram bot for everyone.

A user taps "Connect Telegram" in the dashboard. We make a one-time code and a link to the bot with
that code. When they press Start, Telegram sends "/start <code>" to our webhook, and this module
links that chat to their account. Alerts then go out from the same bot to every linked chat.

Needs three server secrets: TELEGRAM_BOT_TOKEN, TELEGRAM_BOT_USERNAME, TELEGRAM_WEBHOOK_SECRET.
Plain logic only (no web framework), so it can be tested without a server."""
import hashlib
import hmac
import os
import secrets
from datetime import datetime, timedelta, timezone

from common import log, sb

CODE_MINUTES = 15

CONNECTED = ("✅ <b>Forestly is connected</b>\nYou will get forest loss and fire alerts for your areas here.\n\n"
             "Send /status to check, or /stop to disconnect.")
EXPIRED = ("⚠️ That link has expired or was already used.\n"
           "Open the Forestly dashboard and tap <b>Connect Telegram</b> to get a new one.")
HOWTO = ("🌳 <b>Forestly</b>\nTo connect, open the Forestly dashboard and tap <b>Connect Telegram</b>. "
         "It opens this chat with a link that connects you.")
STOPPED = "Disconnected. You will no longer get alerts here. You can reconnect any time from the dashboard."
NOT_LINKED = "This chat is not connected to a Forestly account. Open the dashboard and tap <b>Connect Telegram</b>."
PRIVATE_ONLY = "Please message me directly (not in a group) to connect Forestly."
HELP = ("🌳 <b>Forestly alerts</b>\n/start - connect this chat (use the link from the dashboard)\n"
        "/status - check the connection\n/stop - disconnect")
ERROR = "Something went wrong on our side. Please try again in a minute."


def bot_token():
    return os.getenv("TELEGRAM_BOT_TOKEN", "").strip()


def bot_username():
    return os.getenv("TELEGRAM_BOT_USERNAME", "").strip().lstrip("@")


def configured():
    return bool(bot_token() and bot_username())


def secret_ok(header):
    """Is this request really from Telegram? Telegram repeats the secret we gave it in a header."""
    s = os.getenv("TELEGRAM_WEBHOOK_SECRET", "").strip()
    return bool(s) and hmac.compare_digest((header or "").encode(), s.encode())


def _hash(code):
    return hashlib.sha256(code.encode()).hexdigest()


def _when(value):
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00").replace(" ", "T"))
    except ValueError:
        return None


def create_link(user_id):
    """A link that opens the bot with a one-time code. Only a hash of the code is stored."""
    sb("DELETE", "telegram_link_codes", {"user_id": f"eq.{user_id}"})       # one open code per person
    code = secrets.token_urlsafe(18)
    sb("POST", "telegram_link_codes", body={
        "code_hash": _hash(code), "user_id": user_id,
        "expires_at": (datetime.now(timezone.utc) + timedelta(minutes=CODE_MINUTES)).isoformat()},
       prefer="return=minimal")
    return f"https://t.me/{bot_username()}?start={code}"


def _claim(code):
    """The user a valid code belongs to. The code is used up either way."""
    rows = sb("GET", "telegram_link_codes", {"code_hash": f"eq.{_hash(code)}", "select": "user_id,expires_at"})
    if not rows:
        return None
    sb("DELETE", "telegram_link_codes", {"code_hash": f"eq.{_hash(code)}"})
    exp = _when(rows[0]["expires_at"])
    return rows[0]["user_id"] if exp and exp > datetime.now(timezone.utc) else None


def _link(user_id, chat_id, name):
    row = {"user_id": user_id, "chat_id": str(chat_id), "bot_token_enc": None,
           "chat_type": "private", "display_name": (name or "")[:60] or None}
    try:
        sb("POST", "telegram_connections", {"on_conflict": "user_id"}, row,
           prefer="resolution=merge-duplicates,return=minimal")
    except RuntimeError:                       # the newer columns are not created yet
        sb("POST", "telegram_connections", {"on_conflict": "user_id"},
           {"user_id": user_id, "chat_id": str(chat_id), "bot_token_enc": None},
           prefer="resolution=merge-duplicates,return=minimal")


def handle_update(update):
    """Acts on one Telegram update. Returns (chat_id, html_text) to send back, or None."""
    msg = (update or {}).get("message")
    if not msg or not msg.get("text"):
        return None
    chat = msg.get("chat") or {}
    chat_id = chat.get("id")
    if chat_id is None:
        return None
    cmd, _, arg = msg["text"].strip().partition(" ")
    cmd, arg = cmd.split("@")[0].lower(), arg.strip()
    if cmd not in ("/start", "/stop", "/status", "/help"):
        return None
    if chat.get("type") != "private":
        return chat_id, PRIVATE_ONLY
    try:
        if cmd == "/help":
            return chat_id, HELP
        if cmd == "/start":
            if not arg:
                return chat_id, HOWTO
            user_id = _claim(arg)
            if not user_id:
                return chat_id, EXPIRED
            sender = msg.get("from") or {}
            _link(user_id, chat_id, sender.get("first_name") or sender.get("username") or chat.get("first_name"))
            return chat_id, CONNECTED
        rows = sb("GET", "telegram_connections", {"chat_id": f"eq.{chat_id}", "select": "user_id"}) or []
        if cmd == "/stop":
            if not rows:
                return chat_id, NOT_LINKED
            sb("DELETE", "telegram_connections", {"chat_id": f"eq.{chat_id}"})
            return chat_id, STOPPED
        if not rows:                                                            # /status
            return chat_id, NOT_LINKED
        ids = ",".join(r["user_id"] for r in rows)
        n = len(sb("GET", "watch_areas", {"user_id": f"in.({ids})", "select": "id"}) or [])
        return chat_id, f"✅ This chat is connected to Forestly. You are watching {n} area{'' if n == 1 else 's'}."
    except Exception:
        log.exception("Telegram command failed")
        return chat_id, ERROR
        

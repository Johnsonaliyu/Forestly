import base64
import hashlib
import html
import logging
import os
import re
from datetime import datetime

import httpx
from cryptography.fernet import Fernet

logging.basicConfig(level=logging.INFO)
# httpx logs full URLs at INFO level, and Telegram URLs contain the bot token.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
log = logging.getLogger("forestwatch")

SUPABASE_URL = os.environ["SUPABASE_URL"].rstrip("/")
SUPABASE_SERVICE_KEY = os.environ["SUPABASE_SERVICE_KEY"]
ENC_SECRET = os.environ["ENC_SECRET"]  # must be identical on Vercel and GitHub

fernet = Fernet(base64.urlsafe_b64encode(hashlib.sha256(ENC_SECRET.encode()).digest()))


def _headers(key, extra=None):
    h = {"apikey": key, "Content-Type": "application/json"}
    if not key.startswith("sb_"):
        h["Authorization"] = f"Bearer {key}"
    if extra:
        h.update(extra)
    return h


def sb(method, table, params=None, body=None, prefer="return=representation"):
    r = httpx.request(
        method,
        f"{SUPABASE_URL}/rest/v1/{table}",
        headers=_headers(SUPABASE_SERVICE_KEY, {"Prefer": prefer}),
        params=params,
        json=body,
        timeout=30,
    )
    if r.status_code >= 400:
        log.error("Supabase %s %s failed: %s %s", method, table, r.status_code, r.text[:300])
        raise RuntimeError(f"Database error on {table}")
    return r.json() if r.content else None


# ---------------- Supabase Storage (private bucket for alert pictures) ----------------
IMAGE_BUCKET = "alert-images"
MAP_BUCKET = "map-layers"


def _storage_headers(extra=None):
    h = {"apikey": SUPABASE_SERVICE_KEY}
    if not SUPABASE_SERVICE_KEY.startswith("sb_"):
        h["Authorization"] = f"Bearer {SUPABASE_SERVICE_KEY}"
    if extra:
        h.update(extra)
    return h


def storage_upload(path, data, content_type="image/png", bucket=IMAGE_BUCKET):
    r = httpx.post(f"{SUPABASE_URL}/storage/v1/object/{bucket}/{path}", content=data, timeout=60,
                   headers=_storage_headers({"Content-Type": content_type, "x-upsert": "true"}))
    if r.status_code >= 400:
        log.error("Storage upload failed: %s %s", r.status_code, r.text[:200])
        raise RuntimeError("Storage upload failed")


def storage_sign(path, seconds=3600, bucket=IMAGE_BUCKET):
    """A temporary link to a private picture, or None."""
    r = httpx.post(f"{SUPABASE_URL}/storage/v1/object/sign/{bucket}/{path}", timeout=30,
                   headers=_storage_headers({"Content-Type": "application/json"}),
                   json={"expiresIn": seconds})
    if r.status_code >= 400:
        log.warning("Could not sign picture link: %s", r.status_code)
        return None
    url = r.json().get("signedURL") or r.json().get("signedUrl")
    if not url:
        return None
    return url if url.startswith("http") else f"{SUPABASE_URL}/storage/v1{url if url.startswith('/') else '/' + url}"


def storage_delete(paths, bucket=IMAGE_BUCKET):
    if not paths:
        return
    r = httpx.request("DELETE", f"{SUPABASE_URL}/storage/v1/object/{bucket}", timeout=30,
                      headers=_storage_headers({"Content-Type": "application/json"}),
                      json={"prefixes": list(paths)})
    if r.status_code >= 400:
        log.warning("Could not delete stored pictures: %s", r.status_code)


def parse_ts(s):
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def update_area(area_id, **fields):
    sb("PATCH", "watch_areas", {"id": f"eq.{area_id}"}, fields)


def tg(token, method, **payload):
    try:
        r = httpx.post(f"https://api.telegram.org/bot{token}/{method}", json=payload, timeout=20)
        return r.json()
    except Exception:
        # Generic error so the token-bearing URL never reaches the logs.
        raise RuntimeError("Telegram request failed") from None


def _connection(user_id):
    """The user's Telegram row (bot token and chat id), or None."""
    rows = sb("GET", "telegram_connections", {"user_id": f"eq.{user_id}", "select": "bot_token_enc,chat_id"})
    return rows[0] if rows else None


def _strip_tags(text):
    return html.unescape(re.sub(r"<[^>]+>", "", text))


def notify(user_id, text):
    """Sends an HTML-formatted message (bold, italics and links), with no link preview card.
    If Telegram rejects the formatting, the same text is sent again as plain text."""
    conn = _connection(user_id)
    if not conn:
        return False
    try:
        token = fernet.decrypt(conn["bot_token_enc"].encode()).decode()
        base = {"chat_id": conn["chat_id"], "link_preview_options": {"is_disabled": True}}
        res = tg(token, "sendMessage", text=text, parse_mode="HTML", **base)
        if not res.get("ok") and "parse" in str(res.get("description", "")).lower():
            res = tg(token, "sendMessage", text=_strip_tags(text), **base)
        return bool(res.get("ok"))
    except Exception:
        log.warning("Could not send Telegram message for user %s", user_id)
        return False


def notify_photo(user_id, png, caption=""):
    conn = _connection(user_id)
    if not conn:
        return False
    try:
        token = fernet.decrypt(conn["bot_token_enc"].encode()).decode()
        r = httpx.post(f"https://api.telegram.org/bot{token}/sendPhoto", timeout=60,
                       data={"chat_id": conn["chat_id"], "caption": caption[:1000],
                             "parse_mode": "HTML"},
                       files={"photo": ("before_after.png", png, "image/png")})
        return bool(r.json().get("ok"))
    except Exception:
        log.warning("Could not send Telegram photo for user %s", user_id)
        return False

    

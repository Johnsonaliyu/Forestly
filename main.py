import hashlib
import hmac
import math
import os
import uuid
from datetime import datetime, timedelta, timezone
from typing import List, Optional

import httpx
from fastapi import Body, Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from common import ENC_SECRET, SUPABASE_URL, fernet, log, parse_ts, sb, tg, update_area

SUPABASE_ANON_KEY = os.environ["SUPABASE_ANON_KEY"]
GH_REPO = os.getenv("GH_REPO", "")          # e.g. Johnsonaliyu/Forestly
GH_TOKEN = os.getenv("GH_TOKEN", "")        # fine-grained token, Actions: read and write
GH_BRANCH = os.getenv("GH_BRANCH", "main")
PUBLIC_URL = os.getenv("PUBLIC_URL", "").rstrip("/")   # e.g. https://forest-six-plum.vercel.app
MAX_AREAS_PER_USER = 3
MAX_RADIUS_KM = 50
MAX_POLY_POINTS = 200
NIGERIA = (2.6, 4.2, 14.7, 13.9)   # west, south, east, north (rough)

app = FastAPI()


def current_user(authorization: str = Header(None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Please sign in")
    r = httpx.get(f"{SUPABASE_URL}/auth/v1/user",
                  headers={"apikey": SUPABASE_ANON_KEY, "Authorization": authorization},
                  timeout=15)
    if r.status_code != 200:
        raise HTTPException(401, "Session expired, please sign in again")
    return r.json()["id"]


def get_area(area_id, user_id):
    try:
        uuid.UUID(area_id)
    except ValueError:
        raise HTTPException(400, "Bad area id")
    rows = sb("GET", "watch_areas",
              {"id": f"eq.{area_id}", "user_id": f"eq.{user_id}", "select": "*"})
    if not rows:
        raise HTTPException(404, "Area not found")
    return rows[0]


def require_github():
    if not GH_REPO or not GH_TOKEN:
        raise HTTPException(500, "Background jobs are not configured on the server")


def dispatch_workflow(workflow, area_id):
    r = httpx.post(
        f"https://api.github.com/repos/{GH_REPO}/actions/workflows/{workflow}/dispatches",
        headers={"Authorization": f"Bearer {GH_TOKEN}",
                 "Accept": "application/vnd.github+json",
                 "X-GitHub-Api-Version": "2022-11-28"},
        json={"ref": GH_BRANCH, "inputs": {"area_id": area_id}},
        timeout=15)
    if r.status_code != 204:
        log.error("GitHub dispatch failed: %s %s", r.status_code, r.text[:200])
        return False
    return True


# ---------------- areas (pin + radius, or a drawn boundary) ----------------
class AreaIn(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    lat: Optional[float] = Field(default=None, ge=NIGERIA[1], le=NIGERIA[3])
    lng: Optional[float] = Field(default=None, ge=NIGERIA[0], le=NIGERIA[2])
    radius_km: Optional[float] = Field(default=None, ge=0.5, le=MAX_RADIUS_KM)
    polygon: Optional[List[List[float]]] = None      # [[lng, lat], ...] drawn by the user


class TokenIn(BaseModel):
    token: str = Field(min_length=20, max_length=120)


class FeedbackIn(BaseModel):
    feedback: Optional[str] = None                    # "real", "false_alarm" or null to clear


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _segments_cross(p1, p2, p3, p4):
    d1, d2 = _cross(p3, p4, p1), _cross(p3, p4, p2)
    d3, d4 = _cross(p1, p2, p3), _cross(p1, p2, p4)
    return d1 * d2 < 0 and d3 * d4 < 0


def polygon_to_area(points):
    """Checks a drawn boundary and works out the centre and radius used by the satellite code."""
    if not isinstance(points, list) or not (3 <= len(points) <= MAX_POLY_POINTS + 1):
        raise HTTPException(400, f"A boundary needs 3 to {MAX_POLY_POINTS} corners")
    ring = []
    for p in points:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise HTTPException(400, "Each corner must be [longitude, latitude]")
        lng, lat = float(p[0]), float(p[1])
        if not (NIGERIA[0] <= lng <= NIGERIA[2] and NIGERIA[1] <= lat <= NIGERIA[3]):
            raise HTTPException(400, "Every corner must be inside Nigeria")
        ring.append([round(lng, 6), round(lat, 6)])
    if ring[0] == ring[-1]:
        ring = ring[:-1]
    if len(ring) < 3:
        raise HTTPException(400, "A boundary needs at least 3 different corners")
    n = len(ring)
    for i in range(n):                      # reject boundaries that cross themselves
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue
            if _segments_cross(ring[i], ring[(i + 1) % n], ring[j], ring[(j + 1) % n]):
                raise HTTPException(400, "The boundary crosses itself. Undo a point and redraw it.")
    lngs, lats = [p[0] for p in ring], [p[1] for p in ring]
    lat0, lng0 = (min(lats) + max(lats)) / 2, (min(lngs) + max(lngs)) / 2
    kx = 111.32 * math.cos(math.radians(lat0))
    half_km = max((max(lats) - min(lats)) * 110.57, (max(lngs) - min(lngs)) * kx) / 2
    area_km2 = abs(sum(ring[i][0] * ring[(i + 1) % n][1] - ring[(i + 1) % n][0] * ring[i][1]
                       for i in range(n))) / 2 * kx * 110.57
    if area_km2 < 0.05:
        raise HTTPException(400, "That boundary is too small (under 5 hectares)")
    radius = max(0.5, round(half_km + 0.05, 1))
    if radius > MAX_RADIUS_KM:
        raise HTTPException(400, f"That boundary is too large (up to {MAX_RADIUS_KM * 2} km across)")
    return {"polygon": ring + [ring[0]], "lat": round(lat0, 6), "lng": round(lng0, 6),
            "radius_km": radius}


@app.get("/api/config")
def config():
    return {"url": SUPABASE_URL, "anon": SUPABASE_ANON_KEY}


@app.get("/api/areas")
def list_areas(user_id=Depends(current_user)):
    return sb("GET", "watch_areas", {
        "user_id": f"eq.{user_id}", "order": "created_at.desc",
        "select": "id,name,lat,lng,radius_km,polygon,status,last_checked"}) or []


@app.post("/api/areas")
def add_area(a: AreaIn, user_id=Depends(current_user)):
    existing = sb("GET", "watch_areas", {"user_id": f"eq.{user_id}", "select": "id"}) or []
    if len(existing) >= MAX_AREAS_PER_USER:
        raise HTTPException(400, f"Limit is {MAX_AREAS_PER_USER} areas per user")
    if a.polygon:
        geo_fields = polygon_to_area(a.polygon)
    elif a.lat is not None and a.lng is not None and a.radius_km is not None:
        geo_fields = {"lat": a.lat, "lng": a.lng, "radius_km": a.radius_km}
    else:
        raise HTTPException(400, "Choose a place on the map first")
    row = sb("POST", "watch_areas", body={"user_id": user_id, "name": a.name.strip(), **geo_fields})
    return row[0]


@app.delete("/api/areas/{area_id}")
def delete_area(area_id: str, user_id=Depends(current_user)):
    get_area(area_id, user_id)
    sb("DELETE", "watch_areas", {"id": f"eq.{area_id}", "user_id": f"eq.{user_id}"})
    return {"ok": True}


@app.post("/api/areas/{area_id}/check")
def manual_check(area_id: str, user_id=Depends(current_user)):
    area = get_area(area_id, user_id)
    last = parse_ts(area.get("last_checked"))
    if (area.get("status") == "Checking..." and last
            and datetime.now(timezone.utc) - last < timedelta(minutes=20)):
        raise HTTPException(409, "A check is already running")
    require_github()
    update_area(area_id, status="Checking...",
                last_checked=datetime.now(timezone.utc).isoformat())
    if not dispatch_workflow("check.yml", area_id):
        update_area(area_id, status="Could not start the check")
        raise HTTPException(502, "Could not start the check, try again later")
    return {"started": True}


@app.get("/api/areas/{area_id}/history")
def get_history(area_id: str, user_id=Depends(current_user)):
    area = get_area(area_id, user_id)
    rows = sb("GET", "area_history", {
        "area_id": f"eq.{area_id}", "order": "year.asc", "limit": "200",
        "select": "source,year,forest_ha,forest_pct,loss_ha,valid_pct,scenes,note"}) or []
    return {"status": area.get("history_status"), "rows": rows}


@app.post("/api/areas/{area_id}/history")
def start_history(area_id: str, user_id=Depends(current_user)):
    area = get_area(area_id, user_id)
    started = parse_ts(area.get("history_updated"))
    if (area.get("history_status") == "Analyzing..." and started
            and datetime.now(timezone.utc) - started < timedelta(minutes=90)):
        raise HTTPException(409, "An analysis is already running")
    require_github()
    update_area(area_id, history_status="Analyzing...",
                history_updated=datetime.now(timezone.utc).isoformat())
    if not dispatch_workflow("history.yml", area_id):
        update_area(area_id, history_status="Could not start the analysis")
        raise HTTPException(502, "Could not start the analysis, try again later")
    return {"started": True}


# ---------------- loss patches on the map, and real / false alarm feedback ----------------
@app.get("/api/areas/{area_id}/patches")
def area_patches(area_id: str, user_id=Depends(current_user)):
    get_area(area_id, user_id)
    latest = sb("GET", "loss_patches", {"area_id": f"eq.{area_id}", "select": "scene_date",
                                        "order": "scene_date.desc", "limit": "1"}) or []
    if not latest:
        return {"scene_date": None, "patches": []}
    scene_date = latest[0]["scene_date"]
    rows = sb("GET", "loss_patches", {
        "area_id": f"eq.{area_id}", "scene_date": f"eq.{scene_date}", "order": "patch_no.asc",
        "select": "id,patch_no,area_ha,lat,lng,cause,confidence,reasons,geometry,"
                  "protected_area,feedback,vision_opinion"}) or []
    return {"scene_date": scene_date, "patches": rows}


def set_feedback(patch_id, user_id, value):
    """Stores 'real' / 'false_alarm' (or clears it) if the patch belongs to this user."""
    if value not in (None, "real", "false_alarm"):
        return False
    try:
        uuid.UUID(patch_id)
    except ValueError:
        return False
    rows = sb("GET", "loss_patches", {"id": f"eq.{patch_id}", "select": "id,area_id"})
    if not rows:
        return False
    owner = sb("GET", "watch_areas", {"id": f"eq.{rows[0]['area_id']}", "user_id": f"eq.{user_id}",
                                      "select": "id"})
    if not owner:
        return False
    sb("PATCH", "loss_patches", {"id": f"eq.{patch_id}"},
       {"feedback": value, "feedback_at": datetime.now(timezone.utc).isoformat() if value else None})
    return True


@app.post("/api/patches/{patch_id}/feedback")
def patch_feedback(patch_id: str, body: FeedbackIn, user_id=Depends(current_user)):
    if not set_feedback(patch_id, user_id, body.feedback):
        raise HTTPException(404, "Patch not found")
    return {"ok": True}


@app.get("/api/alerts")
def list_alerts(user_id=Depends(current_user)):
    areas = sb("GET", "watch_areas", {"user_id": f"eq.{user_id}", "select": "id,name"}) or []
    if not areas:
        return []
    names = {a["id"]: a["name"] for a in areas}
    rows = sb("GET", "alerts", {
        "area_id": f"in.({','.join(names)})",
        "select": "id,area_id,loss_ha,detected_at,sent,cause,protected_area",
        "order": "detected_at.desc", "limit": "20"}) or []
    for r in rows:
        r["area_name"] = names.get(r["area_id"], "")
    return rows


# ---------------- Telegram ----------------
def webhook_secret(user_id):
    return hmac.new(ENC_SECRET.encode(), f"tg-webhook:{user_id}".encode(), hashlib.sha256).hexdigest()[:48]


def public_base(request):
    if PUBLIC_URL:
        return PUBLIC_URL
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or ""
    return f"https://{host}"


def enable_webhook(token, user_id, request):
    """Points the user's bot at this site so taps on Real / False alarm buttons arrive here."""
    res = tg(token, "setWebhook", url=f"{public_base(request)}/api/telegram/webhook/{user_id}",
             secret_token=webhook_secret(user_id), allowed_updates=["callback_query"])
    ok = bool(res.get("ok"))
    try:
        sb("PATCH", "telegram_connections", {"user_id": f"eq.{user_id}"}, {"webhook_enabled": ok})
    except RuntimeError:
        pass      # the webhook_enabled column is missing: run the new SQL
    return ok


def stored_token(user_id):
    rows = sb("GET", "telegram_connections", {"user_id": f"eq.{user_id}", "select": "bot_token_enc,chat_id"})
    if not rows:
        return None, None
    return fernet.decrypt(rows[0]["bot_token_enc"].encode()).decode(), rows[0]["chat_id"]


@app.get("/api/telegram")
def telegram_status(user_id=Depends(current_user)):
    try:
        rows = sb("GET", "telegram_connections",
                  {"user_id": f"eq.{user_id}", "select": "user_id,webhook_enabled"})
    except RuntimeError:
        rows = sb("GET", "telegram_connections", {"user_id": f"eq.{user_id}", "select": "user_id"})
    return {"connected": bool(rows), "buttons": bool(rows and rows[0].get("webhook_enabled"))}


@app.post("/api/telegram/connect")
def telegram_connect(t: TokenIn, request: Request, user_id=Depends(current_user)):
    token = t.token.strip()
    me = tg(token, "getMe")
    if not me.get("ok"):
        raise HTTPException(400, "That bot token is not valid")
    tg(token, "deleteWebhook")        # a webhook would block getUpdates below
    updates = tg(token, "getUpdates")
    chat_id = None
    for u in reversed(updates.get("result", [])):
        chat = (u.get("message") or {}).get("chat")
        if chat and chat.get("type") == "private":
            chat_id = str(chat["id"])
            break
    if not chat_id:
        raise HTTPException(
            400, "Open your bot in Telegram, press Start, send it any message, then try again")
    sb("POST", "telegram_connections", {"on_conflict": "user_id"},
       {"user_id": user_id, "bot_token_enc": fernet.encrypt(token.encode()).decode(),
        "chat_id": chat_id},
       prefer="resolution=merge-duplicates,return=representation")
    buttons = enable_webhook(token, user_id, request)
    tg(token, "sendMessage", chat_id=chat_id,
       text="Forest Watch is connected. You will receive forest loss alerts here.")
    return {"connected": True, "buttons": buttons}


@app.post("/api/telegram/enable-buttons")
def telegram_enable_buttons(request: Request, user_id=Depends(current_user)):
    token, _ = stored_token(user_id)
    if not token:
        raise HTTPException(400, "Connect Telegram first")
    if not enable_webhook(token, user_id, request):
        raise HTTPException(502, "Telegram would not accept the button link. Try again later.")
    return {"buttons": True}


@app.delete("/api/telegram")
def telegram_disconnect(user_id=Depends(current_user)):
    try:
        token, _ = stored_token(user_id)
        if token:
            tg(token, "deleteWebhook")
    except Exception:
        log.warning("Could not remove the Telegram webhook for user %s", user_id)
    sb("DELETE", "telegram_connections", {"user_id": f"eq.{user_id}"})
    return {"connected": False}


@app.post("/api/telegram/webhook/{user_id}")
def telegram_webhook(user_id: str, payload: dict = Body(...),
                     x_telegram_bot_api_secret_token: str = Header(None)):
    """Receives taps on the Real / False alarm buttons from Telegram."""
    try:
        uuid.UUID(user_id)
    except ValueError:
        raise HTTPException(404, "Not found")
    if not hmac.compare_digest(x_telegram_bot_api_secret_token or "", webhook_secret(user_id)):
        raise HTTPException(403, "Forbidden")
    cb = payload.get("callback_query")
    if not cb:
        return {"ok": True}
    token, chat_id = stored_token(user_id)
    if not token:
        return {"ok": True}
    data = str(cb.get("data") or "")
    answer = "Sorry, that could not be saved."
    if str((cb.get("from") or {}).get("id")) == str(chat_id) and data[:2] in ("r:", "f:"):
        value = "real" if data[0] == "r" else "false_alarm"
        if set_feedback(data[2:], user_id, value):
            answer = "Saved: marked as " + ("real" if value == "real" else "a false alarm")
    try:
        tg(token, "answerCallbackQuery", callback_query_id=cb.get("id"), text=answer)
    except Exception:
        log.warning("Could not answer a Telegram button tap")
    return {"ok": True}

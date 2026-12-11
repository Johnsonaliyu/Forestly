import os
import uuid
from datetime import datetime, timedelta, timezone

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from common import SUPABASE_URL, fernet, log, parse_ts, sb, tg, update_area

SUPABASE_ANON_KEY = os.environ["SUPABASE_ANON_KEY"]
GH_REPO = os.getenv("GH_REPO", "")          # e.g. Johnsonaliyu/Forestly
GH_TOKEN = os.getenv("GH_TOKEN", "")        # fine-grained token, Actions: read and write
GH_BRANCH = os.getenv("GH_BRANCH", "main")
MAX_AREAS_PER_USER = 3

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


class AreaIn(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    lat: float = Field(ge=4.2, le=13.9)     # rough Nigeria bounding box
    lng: float = Field(ge=2.6, le=14.7)
    radius_km: float = Field(ge=0.5, le=5)


class TokenIn(BaseModel):
    token: str = Field(min_length=20, max_length=120)


@app.get("/api/config")
def config():
    return {"url": SUPABASE_URL, "anon": SUPABASE_ANON_KEY}


@app.get("/api/areas")
def list_areas(user_id=Depends(current_user)):
    return sb("GET", "watch_areas", {
        "user_id": f"eq.{user_id}", "order": "created_at.desc",
        "select": "id,name,lat,lng,radius_km,status,last_checked"}) or []


@app.post("/api/areas")
def add_area(a: AreaIn, user_id=Depends(current_user)):
    existing = sb("GET", "watch_areas", {"user_id": f"eq.{user_id}", "select": "id"}) or []
    if len(existing) >= MAX_AREAS_PER_USER:
        raise HTTPException(400, f"Limit is {MAX_AREAS_PER_USER} areas per user")
    row = sb("POST", "watch_areas", body={
        "user_id": user_id, "name": a.name.strip(), "lat": a.lat,
        "lng": a.lng, "radius_km": a.radius_km})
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


@app.get("/api/alerts")
def list_alerts(user_id=Depends(current_user)):
    areas = sb("GET", "watch_areas", {"user_id": f"eq.{user_id}", "select": "id,name"}) or []
    if not areas:
        return []
    names = {a["id"]: a["name"] for a in areas}
    rows = sb("GET", "alerts", {
        "area_id": f"in.({','.join(names)})",
        "select": "id,area_id,loss_ha,detected_at,sent,cause",
        "order": "detected_at.desc", "limit": "20"}) or []
    for r in rows:
        r["area_name"] = names.get(r["area_id"], "")
    return rows


@app.get("/api/telegram")
def telegram_status(user_id=Depends(current_user)):
    rows = sb("GET", "telegram_connections", {"user_id": f"eq.{user_id}", "select": "user_id"})
    return {"connected": bool(rows)}


@app.post("/api/telegram/connect")
def telegram_connect(t: TokenIn, user_id=Depends(current_user)):
    token = t.token.strip()
    me = tg(token, "getMe")
    if not me.get("ok"):
        raise HTTPException(400, "That bot token is not valid")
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
    tg(token, "sendMessage", chat_id=chat_id,
       text="Forest Watch is connected. You will receive forest loss alerts here.")
    return {"connected": True}


@app.delete("/api/telegram")
def telegram_disconnect(user_id=Depends(current_user)):
    sb("DELETE", "telegram_connections", {"user_id": f"eq.{user_id}"})
    return {"connected": False}

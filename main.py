import math
import os
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import List, Optional

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field

import insights
import tg_link
from common import (MAP_BUCKET, SUPABASE_URL, log, parse_ts, sb, storage_delete, storage_sign, tg,
                    update_area)

SUPABASE_ANON_KEY = os.environ["SUPABASE_ANON_KEY"]
GH_REPO = os.getenv("GH_REPO", "")          # e.g. Johnsonaliyu/Forestly
GH_TOKEN = os.getenv("GH_TOKEN", "")        # fine-grained token, Actions: read and write
GH_BRANCH = os.getenv("GH_BRANCH", "main")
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
    reserve_id: Optional[str] = Field(default=None, max_length=40)   # a protected area picked by name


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


# ---------------- protected areas people can pick by name ----------------
RESERVE_ID = re.compile(r"^[A-Za-z0-9_.-]{1,40}$")


def get_reserve(reserve_id):
    if not RESERVE_ID.match(reserve_id or ""):
        raise HTTPException(400, "Bad protected area id")
    try:
        rows = sb("GET", "protected_areas", {"id": f"eq.{reserve_id}", "select": "*"})
    except RuntimeError:
        raise HTTPException(500, "The protected area list is not set up yet")
    if not rows:
        raise HTTPException(404, "Protected area not found")
    return rows[0]


@app.get("/api/reserves")
def list_reserves(response: Response, user_id=Depends(current_user)):
    """Light list (no boundaries) so the dashboard can search it instantly."""
    out, offset = [], 0
    try:
        while True:
            page = sb("GET", "protected_areas", {
                "select": "id,name,designation,iucn,state,area_km2,lat,lng,radius_km",
                "order": "name.asc", "limit": "1000", "offset": str(offset)}) or []
            out += page
            if len(page) < 1000:
                break
            offset += 1000
    except RuntimeError:
        raise HTTPException(500, "Could not read the protected area list. Check that the "
                                 "protected_areas table exists and the server key is correct.")
    for r in out:
        r["available"] = (r["radius_km"] or 0) <= MAX_RADIUS_KM
    # only a real list is cached, so an empty answer is never stuck in the browser
    response.headers["Cache-Control"] = "private, max-age=3600" if out else "no-store"
    return out


@app.get("/api/reserves/{reserve_id}")
def reserve_detail(reserve_id: str, user_id=Depends(current_user)):
    return get_reserve(reserve_id)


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
    if a.reserve_id:
        r = get_reserve(a.reserve_id)
        if (r["radius_km"] or 0) > MAX_RADIUS_KM:
            raise HTTPException(400, f"{r['name']} is too large to watch as one area (about "
                                     f"{2 * r['radius_km']:.0f} km across, the limit is {2 * MAX_RADIUS_KM} km). "
                                     "Draw a section of it instead.")
        geo_fields = {"polygon": r["polygon"], "lat": r["lat"], "lng": r["lng"],
                      "radius_km": r["radius_km"]}
    elif a.polygon:
        geo_fields = polygon_to_area(a.polygon)
    elif a.lat is not None and a.lng is not None and a.radius_km is not None:
        geo_fields = {"lat": a.lat, "lng": a.lng, "radius_km": a.radius_km}
    else:
        raise HTTPException(400, "Choose a place on the map first")
    body = {"user_id": user_id, "name": a.name.strip(), **geo_fields}
    if a.reserve_id:
        body["reserve_id"] = a.reserve_id            # lets the history compare with the official size
    try:
        row = sb("POST", "watch_areas", body=body)
    except RuntimeError:
        if "reserve_id" not in body:
            raise
        body.pop("reserve_id")                         # the column is not created yet: save without it
        row = sb("POST", "watch_areas", body=body)
    return row[0]


@app.delete("/api/areas/{area_id}")
def delete_area(area_id: str, user_id=Depends(current_user)):
    get_area(area_id, user_id)
    try:                                 # the saved pictures go too (their rows follow the area)
        pages = sb("GET", "alert_pages", {"area_id": f"eq.{area_id}", "select": "image_path"}) or []
        storage_delete([p["image_path"] for p in pages if p.get("image_path")])
        layers = sb("GET", "area_layers", {"area_id": f"eq.{area_id}", "select": "path"}) or []
        storage_delete([x["path"] for x in layers if x.get("path")], MAP_BUCKET)
    except Exception:
        log.warning("Could not clear stored pictures for area %s", area_id)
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
        "area_id": f"eq.{area_id}", "source": "eq.hansen", "order": "year.asc", "limit": "200",
        "select": "year,forest_ha,forest_pct,loss_ha,note"}) or []
    facts = insights.facts_from_rows(rows, insights.reserve_context(area))
    summary, by_ai = area.get("history_summary"), bool(area.get("history_summary_ai"))
    if facts and not summary:           # never an empty card
        summary, by_ai = insights.rule_summary(facts), False
    return {"status": area.get("history_status"), "rows": rows, "facts": facts,
            "summary": summary or "", "summary_ai": by_ai}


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


# ---------------- loss patches on the map ----------------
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
                  "protected_area,vision_opinion"}) or []
    return {"scene_date": scene_date, "patches": rows}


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


# ---------------- map layers (loss by year, risk, reserve pressure) ----------------
@app.get("/api/areas/{area_id}/layers")
def area_layers(area_id: str, user_id=Depends(current_user)):
    get_area(area_id, user_id)
    try:
        rows = sb("GET", "area_layers", {"area_id": f"eq.{area_id}",
                                         "select": "kind,path,west,south,east,north,meta,updated_at"}) or []
    except RuntimeError:
        return []                          # table not created yet
    out = []
    for r in rows:
        url = storage_sign(r["path"], 3600, MAP_BUCKET) if r.get("path") else None
        out.append({"kind": r["kind"], "url": url, "bounds": [r["west"], r["south"], r["east"], r["north"]],
                    "meta": r.get("meta"), "updated_at": r.get("updated_at")})
    return out


@app.get("/api/map/layers")
def map_layers(user_id=Depends(current_user)):
    """A temporary link to the reserve ranking file, or null if it has not been made yet."""
    try:
        return {"reserves": storage_sign("reserves.geojson", 3600, MAP_BUCKET)}
    except Exception:
        return {"reserves": None}


# ---------------- saved alert pages (picture + details) ----------------
@app.get("/api/alert-pages")
def list_alert_pages(user_id=Depends(current_user)):
    areas = sb("GET", "watch_areas", {"user_id": f"eq.{user_id}", "select": "id,name"}) or []
    if not areas:
        return []
    names = {a["id"]: a["name"] for a in areas}
    try:
        rows = sb("GET", "alert_pages", {
            "area_id": f"in.({','.join(names)})", "order": "detected_at.desc", "limit": "30",
            "select": "id,area_id,kind,detected_at,loss_ha,sent,report,image_path"}) or []
    except RuntimeError:
        return []                        # table not created yet
    out = []
    for r in rows:
        rep = r.pop("report", None) or {}
        r["area_name"] = names.get(r["area_id"], "")
        r["top"] = rep.get("top_label")
        r["has_image"] = bool(r.pop("image_path", None))
        out.append(r)
    return out


@app.get("/api/alert-pages/{page_id}")
def alert_page(page_id: str, user_id=Depends(current_user)):
    try:
        uuid.UUID(page_id)
    except ValueError:
        raise HTTPException(400, "Bad alert id")
    rows = sb("GET", "alert_pages", {"id": f"eq.{page_id}", "select": "*"})
    if not rows:
        raise HTTPException(404, "Alert not found")
    page = rows[0]
    area = get_area(page["area_id"], user_id)          # also checks that it is the user's own
    page["image_url"] = storage_sign(page["image_path"]) if page.get("image_path") else None
    page.pop("image_path", None)
    page["area"] = {"id": area["id"], "name": area["name"], "lat": area["lat"], "lng": area["lng"]}
    return page


# ---------------- Telegram: one shared Forestly bot ----------------
@app.get("/api/telegram")
def telegram_status(user_id=Depends(current_user)):
    try:
        rows = sb("GET", "telegram_connections", {"user_id": f"eq.{user_id}",
                                                  "select": "chat_id,bot_token_enc,display_name"})
    except RuntimeError:                                  # the newer column is not created yet
        rows = sb("GET", "telegram_connections", {"user_id": f"eq.{user_id}", "select": "chat_id,bot_token_enc"})
    row = rows[0] if rows else {}
    return {"connected": bool(rows), "name": row.get("display_name"),
            "legacy": bool(row.get("bot_token_enc")), "ready": tg_link.configured()}


@app.post("/api/telegram/link")
def telegram_link(user_id=Depends(current_user)):
    """A one-time link that opens the Forestly bot and connects this account when they press Start."""
    if not tg_link.configured():
        raise HTTPException(503, "Telegram alerts are not set up on the server yet")
    return {"url": tg_link.create_link(user_id), "minutes": tg_link.CODE_MINUTES}


@app.post("/api/telegram/webhook")
async def telegram_webhook(request: Request, x_telegram_bot_api_secret_token: str = Header(None)):
    """Telegram calls this when someone messages the bot. Only requests carrying our secret are accepted."""
    if not tg_link.secret_ok(x_telegram_bot_api_secret_token):
        raise HTTPException(403, "Forbidden")
    try:
        reply = tg_link.handle_update(await request.json())
        if reply:
            tg(tg_link.bot_token(), "sendMessage", chat_id=reply[0], text=reply[1], parse_mode="HTML",
               link_preview_options={"is_disabled": True})
    except Exception:
        log.exception("Telegram webhook failed")          # always answer 200 so Telegram does not retry forever
    return {"ok": True}


@app.delete("/api/telegram")
def telegram_disconnect(user_id=Depends(current_user)):
    sb("DELETE", "telegram_connections", {"user_id": f"eq.{user_id}"})
    return {"connected": False}
    

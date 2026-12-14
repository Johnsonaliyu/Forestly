"""Near-real-time fire alerts from NASA FIRMS. Runs every few hours on GitHub Actions."""
import os

import firms
import geo
import messages
from common import log, notify, sb

MAP_KEY = os.getenv("FIRMS_MAP_KEY", "").strip()
LOOKBACK_DAYS = 2        # each run looks at the last two days; hotspots already seen are skipped


def connected_users():
    return {r["user_id"] for r in (sb("GET", "telegram_connections", {"select": "user_id"}) or [])}


def fire_message(area, new):
    clusters = {}
    for h in new:
        key = (round(h["latitude"], 2), round(h["longitude"], 2))   # about 1 km cells
        c = clusters.setdefault(key, {"lat": h["latitude"], "lng": h["longitude"], "frp": 0.0, "last": ""})
        c["frp"] = max(c["frp"], h.get("frp") or 0.0)
        stamp = f"{h['acq_date']} {str(h['acq_time'])[:2]}:{str(h['acq_time'])[2:]}"
        c["last"] = max(c["last"], stamp)
    ranked = sorted(clusters.values(), key=lambda c: -c["frp"])

    pas = None
    try:
        pas = geo.fetch_protected(geo.area_bbox(area))
    except Exception as ex:
        log.warning("Protected areas unavailable for the fire message (%s)", str(ex)[:80])

    places = []
    for c in ranked[:3]:
        pa = geo.describe_protected(geo.locate_protected(c["lng"], c["lat"], pas)) if pas else None
        places.append({"lat": c["lat"], "lng": c["lng"], "frp": c["frp"], "last": c["last"] + "",
                       "pa": pa})
    return messages.fire_alert(area["name"], len(new), places, LOOKBACK_DAYS,
                               hidden=max(0, len(ranked) - 3))


def check_area(area):
    rows, errors = firms.fetch_hotspots(MAP_KEY, geo.area_bbox(area), days=LOOKBACK_DAYS)
    hits = {}
    for h in rows:
        if geo.in_area(area, h["longitude"], h["latitude"]):
            hits[(h["source"], h["acq_date"], h["acq_time"], h["latitude"], h["longitude"])] = h
    if not hits:
        if errors:
            log.warning("Area %s: %d FIRMS request(s) failed", area["id"], errors)
        return 0
    payload = [{"area_id": area["id"], "source": h["source"], "acq_date": h["acq_date"],
                "acq_time": h["acq_time"], "latitude": h["latitude"], "longitude": h["longitude"],
                "confidence": h["confidence"], "frp": h["frp"]} for h in hits.values()]
    # only detections that were not stored before come back, so each one is announced once
    new = sb("POST", "fire_hotspots",
             {"on_conflict": "area_id,source,acq_date,acq_time,latitude,longitude"}, payload,
             prefer="resolution=ignore-duplicates,return=representation") or []
    if new:
        notify(area["user_id"], fire_message(area, new))
    return len(new)


def main():
    if not MAP_KEY:
        log.error("FIRMS_MAP_KEY is not set, so there is nothing to check")
        return
    users = connected_users()
    areas = [a for a in (sb("GET", "watch_areas", {"select": "*"}) or []) if a["user_id"] in users]
    total = 0
    for area in areas:
        try:
            total += check_area(area)
        except Exception as ex:
            log.warning("Fire check failed for area %s (%s)", area["id"], type(ex).__name__)
    log.info("Fire check finished: %d area(s), %d new detection(s)", len(areas), total)


if __name__ == "__main__":
    main()

    

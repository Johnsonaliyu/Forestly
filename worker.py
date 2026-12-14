import os
import uuid
from datetime import datetime, timedelta, timezone

import gee
from common import log, notify, notify_photo, parse_ts, sb, update_area

# ---------- Settings (the detection rules themselves are at the top of gee.py) ----------
RECENT_DAYS = 40          # "recent" window = last 40 days
BASE_START_DAYS = 405     # baseline window = 405 to 325 days ago (same season last year)
BASE_END_DAYS = 325
MIN_HA = 0.5              # minimum loss to count as a detection
CONFIRM_SCENES = 2        # detection must repeat on this many new scene dates
MIN_VALID_FRACTION = 0.5  # need clear pixels over at least half the area
ALERT_COOLDOWN_DAYS = 21


def maps_link(area):
    return f"https://www.google.com/maps?q={area['lat']},{area['lng']}"


def run_cause_analysis(area, aoi, det, base, recent, res, newest):
    """Never lets a failure here block the normal loss alert."""
    try:
        from cause import analyze_patches

        info = analyze_patches(area, aoi, det["big"], base, recent, res)
    except Exception:
        log.exception("Cause analysis failed (alerts still work)")
        return None
    if not info["patches"]:
        return None
    info["ids"] = {}
    try:
        from cause import save_patches

        info["ids"] = save_patches(area["id"], newest.date().isoformat(), info["patches"], info["vision"])
    except Exception:
        log.warning("Could not save patches (are the new Supabase columns created?)")
    return info


def send_alert(area, text, cause):
    """Sends the text (with Real / False alarm buttons) and then the before/after picture."""
    buttons = None
    if cause and cause.get("ids"):
        from cause import feedback_buttons

        buttons = feedback_buttons(cause["patches"], cause["ids"])
    sent = notify(area["user_id"], text, buttons)
    if sent and cause and cause.get("image"):
        notify_photo(area["user_id"], cause["image"],
                     "BEFORE (left) and AFTER (right). The red outline is the detected loss.")
    return sent


def check_area(area, manual=False):
    gee.init()
    now = datetime.now(timezone.utc)
    aid = area["id"]
    aoi = gee.aoi_geometry(area)
    res = gee.pick_resolution(area["radius_km"])
    day = lambda n: (now - timedelta(days=n)).strftime("%Y-%m-%d")

    recent_col = gee.s2_collection(aoi, day(RECENT_DAYS), day(-1))
    base_col = gee.s2_collection(aoi, day(BASE_START_DAYS), day(BASE_END_DAYS))
    (n_recent, newest_ms), (n_base, _) = gee.counts(recent_col, base_col)

    if not n_recent:
        msg = f"No clear Sentinel-2 imagery in the last {RECENT_DAYS} days"
        update_area(aid, status=msg, last_checked=now.isoformat())
        if manual:
            notify(area["user_id"], f"Check for {area['name']}: {msg}.")
        return
    newest = datetime.fromtimestamp(newest_ms / 1000.0, timezone.utc)

    last_scene = parse_ts(area.get("last_scene_date"))
    if not manual and last_scene and newest <= last_scene:
        update_area(aid, status="No new imagery since last check", last_checked=now.isoformat())
        return

    if not n_base:
        msg = "No clear baseline imagery found"
        update_area(aid, status=msg, last_checked=now.isoformat())
        if manual:
            notify(area["user_id"], f"Check for {area['name']}: {msg}.")
        return

    base, recent = gee.composite(base_col), gee.composite(recent_col)
    det = gee.detect(base, recent, aoi, res, MIN_HA)

    if det["valid"] < MIN_VALID_FRACTION:
        msg = "Too much cloud to judge (not enough clear pixels)"
        update_area(aid, status=msg, last_checked=now.isoformat())
        if manual:
            notify(area["user_id"], f"Check for {area['name']}: {msg}.")
        return

    loss_ha = det["loss_ha"]
    cause = None
    if loss_ha >= MIN_HA:
        cause = run_cause_analysis(area, aoi, det, base, recent, res, newest)
    extra = f"\n{cause['summary']}" if cause else "\nLikely cause: Unclear"

    if manual:
        status = f"Manual check: about {loss_ha:.1f} ha possible loss"
        update_area(aid, status=status, last_checked=now.isoformat())
        send_alert(area,
                   f"Manual check for {area['name']}: about {loss_ha:.1f} ha of possible "
                   f"forest loss detected (not yet confirmed). Analysed at {res} m pixels. "
                   f"{maps_link(area)}{extra}", cause)
        return

    pending = int(area.get("pending_count") or 0)
    status = f"OK, no significant loss (checked {newest:%d %b %Y} imagery)"
    if loss_ha >= MIN_HA:
        pending += 1
        status = f"Possible loss {loss_ha:.1f} ha, awaiting confirmation ({pending}/{CONFIRM_SCENES})"
        if pending >= CONFIRM_SCENES:
            recent_alert = sb("GET", "alerts", {
                "area_id": f"eq.{aid}",
                "detected_at": f"gte.{(now - timedelta(days=ALERT_COOLDOWN_DAYS)).isoformat()}",
                "select": "id", "limit": "1"})
            if not recent_alert:
                sent = send_alert(
                    area,
                    f"Forest loss alert: {area['name']}\n"
                    f"About {loss_ha:.1f} ha of possible forest loss, seen on "
                    f"{CONFIRM_SCENES} recent Sentinel-2 passes.\n{maps_link(area)}{extra}"
                    + ("" if cause else "\nThis is an early warning from satellite data, "
                       "so please verify on the ground."),
                    cause)
                row = {"area_id": aid, "loss_ha": loss_ha, "sent": sent,
                       "cause": cause["top"] if cause else "Unclear"}
                if cause and cause.get("protected"):
                    row["protected_area"] = cause["protected"]
                sb("POST", "alerts", body=row)
                status = f"ALERT: about {loss_ha:.1f} ha confirmed"
            pending = 0
    else:
        pending = 0

    update_area(aid, status=status, last_checked=now.isoformat(),
                last_scene_date=newest.isoformat(), pending_count=pending,
                pending_loss_ha=loss_ha)


def safe_check(area, manual=False):
    try:
        check_area(area, manual)
    except Exception as ex:
        log.exception("Check failed for area %s", area.get("id"))
        try:
            update_area(area["id"], status=f"Check failed ({type(ex).__name__}), will retry",
                        last_checked=datetime.now(timezone.utc).isoformat())
        except Exception:
            pass


def main():
    area_id = os.getenv("AREA_ID", "").strip()
    if area_id:
        uuid.UUID(area_id)  # raises if it is not a valid id
        areas = sb("GET", "watch_areas", {"id": f"eq.{area_id}", "select": "*"}) or []
        for a in areas:
            safe_check(a, manual=True)
        log.info("Manual check finished")
    else:
        areas = sb("GET", "watch_areas", {"select": "*"}) or []
        for a in areas:
            safe_check(a, manual=False)
        log.info("Scheduled check finished (%d areas)", len(areas))


if __name__ == "__main__":
    main()

import os
import re
import uuid
from datetime import datetime, timedelta, timezone

import numpy as np

import geo
import messages
from s2 import log_items, refl_stack
import json

from common import log, notify, notify_photo, parse_ts, sb, storage_upload, update_area

# ---------- Detection settings (tune these) ----------
STAC_URL = "https://earth-search.aws.element84.com/v1"
MAX_CLOUD = 40            # skip scenes with more than this % cloud
RECENT_DAYS = 40          # "recent" window = last 40 days
BASE_START_DAYS = 405     # baseline window = 405 to 325 days ago (same season last year)
BASE_END_DAYS = 325
FOREST_NDVI = 0.6         # pixel counts as forest in baseline if NDVI above this
NDVI_DROP = -0.25         # NDVI must fall by more than this
NBR_DROP = -0.20          # NBR must also fall by more than this
RECENT_NDVI_MAX = 0.5     # recent NDVI must be below this (a still-green patch is not a clearing)
MIN_HA = 0.5              # minimum loss to count as a detection
CONFIRM_SCENES = 2        # detection must repeat on this many new scene dates
MIN_VALID_FRACTION = 0.5  # need clear pixels over at least half the area
ALERT_COOLDOWN_DAYS = 21


def pick_resolution(radius_km):
    """Bigger areas use coarser pixels so memory and run time stay manageable."""
    if radius_km <= 5:
        return 20
    if radius_km <= 15:
        return 40
    if radius_km <= 30:
        return 60
    return 100


def max_scenes_for(radius_km):
    return 10 if radius_km <= 5 else 30


def bbox_from_point(lat, lng, radius_km):
    dlat = radius_km / 111.0
    dlng = radius_km / (111.0 * np.cos(np.radians(lat)))
    return [lng - dlng, lat - dlat, lng + dlng, lat + dlat]


def utm_crs(lng):
    zone = int((lng + 180) // 6) + 1
    return f"EPSG:{32600 + zone}"  # Nigeria is entirely in the northern hemisphere


def search_items(catalog, bbox, start, end, max_scenes):
    s = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=f"{start:%Y-%m-%dT%H:%M:%SZ}/{end:%Y-%m-%dT%H:%M:%SZ}",
        query={"eo:cloud_cover": {"lt": MAX_CLOUD}},
        max_items=250,
    )
    items = list(s.items())
    if not items:
        return [], None
    newest = max(i.datetime for i in items)
    items.sort(key=lambda i: i.properties.get("eo:cloud_cover", 100))
    return items[:max_scenes], newest


def build_composite(items, bbox, crs, res, label="composite"):
    """Median indices and colours over cloud-free pixels of the given scenes."""
    from odc.stac import configure_rio, load

    configure_rio(cloud_defaults=True, aws={"aws_unsigned": True})
    ds = load(items, bands=["red", "green", "blue", "nir", "swir22", "scl"], bbox=bbox,
              resolution=res, crs=crs, groupby="solar_day")

    # SCL classes removed: 0 no data, 1 saturated, 3 cloud shadow, 8/9 cloud, 10 cirrus
    clear = ~ds.scl.isin([0, 1, 3, 8, 9, 10])
    log_items(items, label)
    r = refl_stack(ds, clear, label, ["red", "green", "blue", "nir", "swir22"])
    red, green, blue, nir, swir = r["red"], r["green"], r["blue"], r["nir"], r["swir22"]

    def med(a):
        return a.median("time", skipna=True).values

    ndvi = ((nir - red) / (nir + red)).where((nir + red) > 0)
    nbr = ((nir - swir) / (nir + swir)).where((nir + swir) > 0)
    out = {"ndvi": med(ndvi), "nbr": med(nbr), "red": med(red), "green": med(green),
           "blue": med(blue), "swir": med(swir), "x": ds.x.values, "y": ds.y.values}
    log.info("%s: %.0f%% of pixels have a usable view", label,
             100.0 * float(np.isfinite(out["ndvi"]).mean()))
    return out


def polygon_mask(area, x, y, crs):
    """True for pixels inside the user's drawn boundary; None for pin-and-radius areas."""
    ring = geo.area_ring(area)
    if not ring:
        return None
    from rasterio.warp import transform

    xs, ys = transform("EPSG:4326", crs, [p[0] for p in ring], [p[1] for p in ring])
    px = np.asarray(x, dtype="float64")[None, :]
    py = np.asarray(y, dtype="float64")[:, None]
    inside = np.zeros((len(y), len(x)), dtype=bool)
    j = len(xs) - 1
    for i in range(len(xs)):
        xi, yi, xj, yj = xs[i], ys[i], xs[j], ys[j]
        if yi != yj:
            inside ^= ((yi > py) != (yj > py)) & (px < (xj - xi) * (py - yi) / (yj - yi) + xi)
        j = i
    return inside


def detect_loss(base, recent, res, inside=None):
    """Returns {"ha", "mask", "pixel_ha"}, or None if too little clear imagery."""
    from scipy import ndimage

    pixel_ha = res * res / 10000.0
    min_patch = max(3, int(MIN_HA / pixel_ha))   # 12 pixels at 20 m, 3 pixels at 100 m

    b_ndvi, b_nbr, r_ndvi, r_nbr = base["ndvi"], base["nbr"], recent["ndvi"], recent["nbr"]
    if b_ndvi.shape != r_ndvi.shape:
        return None
    both = (np.isfinite(b_ndvi) & np.isfinite(r_ndvi)
            & np.isfinite(b_nbr) & np.isfinite(r_nbr))
    total = both.size
    if inside is not None and inside.shape == both.shape:
        both &= inside
        total = int(inside.sum())
    if total == 0 or both.sum() / total < MIN_VALID_FRACTION:
        return None
    loss = (both & (b_ndvi > FOREST_NDVI)
            & ((r_ndvi - b_ndvi) < NDVI_DROP)
            & ((r_nbr - b_nbr) < NBR_DROP)
            & (r_ndvi < RECENT_NDVI_MAX))
    labels, n = ndimage.label(loss)
    if n == 0:
        return {"ha": 0.0, "mask": None, "pixel_ha": pixel_ha}
    sizes = ndimage.sum(loss, labels, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = sizes >= min_patch
    return {"ha": float(sizes[sizes >= min_patch].sum()) * pixel_ha,
            "mask": keep[labels], "pixel_ha": pixel_ha}


def focus_point(area, cause=None):
    """Where the pin goes: the largest loss patch when there is one, else the centre of the area."""
    patches = (cause or {}).get("patches") or []
    if patches and patches[0].get("lat") is not None and patches[0].get("lng") is not None:
        return float(patches[0]["lat"]), float(patches[0]["lng"])
    return float(area["lat"]), float(area["lng"])


def maps_link(area, cause=None):
    lat, lng = focus_point(area, cause)
    return f"https://www.google.com/maps?q={lat:.6f},{lng:.6f}"


def run_cause_analysis(area, result, base, recent, catalog, bbox, crs, res, newest,
                       base_items=None, recent_items=None):
    """Never lets a failure here block the normal loss alert."""
    try:
        from cause import analyze_patches

        info = analyze_patches(area, result["mask"], result["pixel_ha"], base, recent,
                               catalog, bbox, crs, res, base_items, recent_items)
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
    """Sends the message and then the before/after picture."""
    sent = notify(area["user_id"], text)
    if sent and cause and cause.get("image"):
        notify_photo(area["user_id"], cause["image"],
                     "<b>Before</b> (left) and <b>after</b> (right). The red outline is the detected loss.")
    return sent


def _platform(p):
    m = re.match(r"sentinel-2([abc])", str(p or "").lower())
    return f"Sentinel-2{m.group(1).upper()}" if m else None


def describe_imagery(items, comp, inside):
    """Which satellite pictures one side of the comparison was built from."""
    dates = sorted({i.datetime.date().isoformat() for i in items})
    clouds = [i.properties.get("eo:cloud_cover") for i in items if i.properties.get("eo:cloud_cover") is not None]
    seen = np.isfinite(comp["ndvi"])
    if inside is not None and inside.shape == seen.shape:
        seen = seen[inside]
    return {
        "from": dates[0], "to": dates[-1], "dates": dates[:12], "scenes": len(items),
        "satellites": sorted({s for s in (_platform(i.properties.get("platform")) for i in items) if s}),
        "cloud_mean": round(sum(clouds) / len(clouds), 1) if clouds else None,
        "cloud_max": round(max(clouds), 1) if clouds else None,
        "clear_pct": round(100.0 * float(seen.mean()), 1) if seen.size else None}


def imagery_summary(base_items, base, recent_items, recent, inside, res):
    return {"source": "Copernicus Sentinel-2 L2A (ESA), via Earth Search", "detect_res_m": res, "picture_res_m": 10,
            "before": describe_imagery(base_items, base, inside),
            "after": describe_imagery(recent_items, recent, inside)}


def save_alert_page(area, kind, loss_ha, report, cause, scene_date, res, passes, sent, imagery=None):
    """Keeps the before/after picture and the details so the dashboard can show them later.
    Never raises: a failure here must not stop the alert itself."""
    try:
        page_id = str(uuid.uuid4())
        image = cause.get("image") if cause else None
        path = None
        if image:
            path = f"{area['id']}/{page_id}.png"
            storage_upload(path, image)
        report = dict(report or {})
        if imagery:
            report["imagery"] = imagery
        patches = (cause or {}).get("patches") or []
        if patches and patches[0].get("lat") is not None:          # where the biggest loss patch is
            report["focus"] = {"lat": float(patches[0]["lat"]), "lng": float(patches[0]["lng"]),
                               "ha": float(patches[0]["area_ha"])}
        sb("POST", "alert_pages", body={
            "id": page_id, "area_id": area["id"], "kind": kind, "loss_ha": float(loss_ha),
            "scene_date": scene_date.isoformat(), "res_m": res, "passes": passes, "sent": bool(sent),
            "report": json.loads(json.dumps(report, default=float)) if report else None,
            "image_path": path})
    except Exception as ex:
        log.warning("Could not save the alert page (%s). Run migration.sql in Supabase?", type(ex).__name__)


def check_area(area, manual=False):
    from pystac_client import Client

    now = datetime.now(timezone.utc)
    aid = area["id"]
    name = area["name"]
    bbox = geo.area_bbox(area)
    crs = utm_crs(area["lng"])
    res = pick_resolution(area["radius_km"])
    cap = max_scenes_for(area["radius_km"])
    catalog = Client.open(STAC_URL)

    recent_items, newest = search_items(
        catalog, bbox, now - timedelta(days=RECENT_DAYS), now, cap)
    if not recent_items:
        update_area(aid, status=f"No clear Sentinel-2 imagery in the last {RECENT_DAYS} days",
                    last_checked=now.isoformat())
        if manual:
            notify(area["user_id"], messages.notice(
                name, f"No clear satellite imagery in the last {RECENT_DAYS} days."))
        return

    last_scene = parse_ts(area.get("last_scene_date"))
    if not manual and last_scene and newest <= last_scene:
        update_area(aid, status="No new imagery since last check", last_checked=now.isoformat())
        return

    base_items, _ = search_items(
        catalog, bbox,
        now - timedelta(days=BASE_START_DAYS), now - timedelta(days=BASE_END_DAYS), cap)
    if not base_items:
        update_area(aid, status="No clear baseline imagery found", last_checked=now.isoformat())
        if manual:
            notify(area["user_id"], messages.notice(name, "No clear baseline imagery found."))
        return

    base = build_composite(base_items, bbox, crs, res, "baseline")
    recent = build_composite(recent_items, bbox, crs, res, "recent")
    inside = polygon_mask(area, recent["x"], recent["y"], crs)
    result = detect_loss(base, recent, res, inside)
    try:
        imagery = imagery_summary(base_items, base, recent_items, recent, inside, res)
    except Exception:
        log.warning("Could not describe the imagery used")
        imagery = None

    if result is None:
        update_area(aid, status="Too much cloud to judge (not enough clear pixels)",
                    last_checked=now.isoformat())
        if manual:
            notify(area["user_id"], messages.notice(
                name, "Too much cloud to judge this time (not enough clear pixels)."))
        return

    loss_ha = result["ha"]
    cause = None
    if loss_ha >= MIN_HA and result["mask"] is not None:
        cause = run_cause_analysis(area, result, base, recent, catalog, bbox, crs, res, newest,
                                   base_items, recent_items)
    report = cause["report"] if cause else None

    if manual:
        update_area(aid, status=f"Manual check: about {loss_ha:.1f} ha possible loss",
                    last_checked=now.isoformat())
        if loss_ha >= MIN_HA:
            text = messages.loss_alert(name, loss_ha, maps_link(area, cause), res, report, manual=True,
                                       imagery=imagery)
        else:
            text = messages.all_clear(name, loss_ha)
        sent = send_alert(area, text, cause)
        if loss_ha >= MIN_HA:
            save_alert_page(area, "check", loss_ha, report, cause, newest, res, None, sent, imagery)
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
                text = messages.loss_alert(name, loss_ha, maps_link(area, cause), res, report,
                                           passes=CONFIRM_SCENES, imagery=imagery)
                sent = send_alert(area, text, cause)
                save_alert_page(area, "alert", loss_ha, report, cause, newest, res, CONFIRM_SCENES, sent, imagery)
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
    except Exception:
        log.exception("Check failed for area %s", area.get("id"))
        try:
            update_area(area["id"], status="Check failed, will retry",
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



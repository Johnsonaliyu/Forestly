import os
import uuid
from datetime import datetime, timedelta, timezone

import numpy as np

from classify import likely_cause

from common import log, notify, parse_ts, sb, update_area

# ---------- Detection settings (tune these) ----------
STAC_URL = "https://earth-search.aws.element84.com/v1"
MAX_CLOUD = 40            # skip scenes with more than this % cloud
MAX_SCENES = 10           # use the clearest N scenes per window
RECENT_DAYS = 40          # "recent" window = last 40 days
BASE_START_DAYS = 405     # baseline window = 160 to 70 days ago
BASE_END_DAYS = 325
FOREST_NDVI = 0.6         # pixel counts as forest in baseline if NDVI above this
NDVI_DROP = -0.25         # NDVI must fall by more than this
NBR_DROP = -0.20          # NBR must also fall by more than this
MIN_PATCH_PIXELS = 12     # 12 pixels x 0.04 ha = about 0.5 ha
PIXEL_HA = 0.04           # 20 m x 20 m = 400 m2 = 0.04 ha
MIN_HA = 0.5              # minimum loss to count as a detection
CONFIRM_SCENES = 2        # detection must repeat on this many new scene dates
MIN_VALID_FRACTION = 0.5  # need clear pixels over at least half the area
ALERT_COOLDOWN_DAYS = 21


def bbox_from_point(lat, lng, radius_km):
    dlat = radius_km / 111.0
    dlng = radius_km / (111.0 * np.cos(np.radians(lat)))
    return [lng - dlng, lat - dlat, lng + dlng, lat + dlat]


def utm_crs(lng):
    zone = int((lng + 180) // 6) + 1
    return f"EPSG:{32600 + zone}"  # Nigeria is entirely in the northern hemisphere


def search_items(catalog, bbox, start, end):
    s = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=f"{start:%Y-%m-%dT%H:%M:%SZ}/{end:%Y-%m-%dT%H:%M:%SZ}",
        query={"eo:cloud_cover": {"lt": MAX_CLOUD}},
        max_items=80,
    )
    items = list(s.items())
    if not items:
        return [], None
    newest = max(i.datetime for i in items)
    items.sort(key=lambda i: i.properties.get("eo:cloud_cover", 100))
    return items[:MAX_SCENES], newest


def build_composite(items, bbox, crs):
    """Median NDVI and NBR over cloud-free pixels of the given scenes."""
    from odc.stac import configure_rio, load

    configure_rio(cloud_defaults=True, aws={"aws_unsigned": True})
    ds = load(items, bands=["red", "nir", "swir22", "scl"], bbox=bbox,
              resolution=20, crs=crs, groupby="solar_day")

    # SCL classes removed: 0 no data, 1 saturated, 3 cloud shadow, 8/9 cloud, 10 cirrus
    clear = ~ds.scl.isin([0, 1, 3, 8, 9, 10])
    valid = clear & (ds.red > 0) & (ds.nir > 0) & (ds.swir22 > 0)

    def refl(band):
        # Scenes after Jan 2022 carry a -1000 offset: reflectance = (DN - 1000) / 10000
        return ((band.astype("float32") - 1000.0) / 10000.0).clip(min=0).where(valid)

    red, nir, swir = refl(ds.red), refl(ds.nir), refl(ds.swir22)
    ndvi = ((nir - red) / (nir + red)).where((nir + red) > 0).median("time", skipna=True).values
    nbr = ((nir - swir) / (nir + swir)).where((nir + swir) > 0).median("time", skipna=True).values
    return ndvi, nbr


def detect_loss(base, recent):
    """Returns hectares of loss, or None if too little clear imagery."""
    from scipy import ndimage

    b_ndvi, b_nbr = base
    r_ndvi, r_nbr = recent
    if b_ndvi.shape != r_ndvi.shape:
        return None
    both = (np.isfinite(b_ndvi) & np.isfinite(r_ndvi)
            & np.isfinite(b_nbr) & np.isfinite(r_nbr))
    if both.mean() < MIN_VALID_FRACTION:
        return None
    loss = (both & (b_ndvi > FOREST_NDVI)
            & ((r_ndvi - b_ndvi) < NDVI_DROP)
            & ((r_nbr - b_nbr) < NBR_DROP))
    labels, n = ndimage.label(loss)
    if n == 0:
        return 0.0
    sizes = ndimage.sum(loss, labels, index=np.arange(1, n + 1))
    return float(sizes[sizes >= MIN_PATCH_PIXELS].sum()) * PIXEL_HA


def maps_link(area):
    return f"https://www.google.com/maps?q={area['lat']},{area['lng']}"


def check_area(area, manual=False):
    from pystac_client import Client

    now = datetime.now(timezone.utc)
    aid = area["id"]
    bbox = bbox_from_point(area["lat"], area["lng"], area["radius_km"])
    crs = utm_crs(area["lng"])
    catalog = Client.open(STAC_URL)

    recent_items, newest = search_items(catalog, bbox, now - timedelta(days=RECENT_DAYS), now)
    if not recent_items:
        msg = f"No clear Sentinel-2 imagery in the last {RECENT_DAYS} days"
        update_area(aid, status=msg, last_checked=now.isoformat())
        if manual:
            notify(area["user_id"], f"Check for {area['name']}: {msg}.")
        return

    last_scene = parse_ts(area.get("last_scene_date"))
    if not manual and last_scene and newest <= last_scene:
        update_area(aid, status="No new imagery since last check", last_checked=now.isoformat())
        return

    base_items, _ = search_items(
        catalog, bbox,
        now - timedelta(days=BASE_START_DAYS), now - timedelta(days=BASE_END_DAYS))
    if not base_items:
        msg = "No clear baseline imagery found"
        update_area(aid, status=msg, last_checked=now.isoformat())
        if manual:
            notify(area["user_id"], f"Check for {area['name']}: {msg}.")
        return

    base = build_composite(base_items, bbox, crs)
    recent = build_composite(recent_items, bbox, crs)
    loss_ha = detect_loss(base, recent)

    if loss_ha is None:
        msg = "Too much cloud to judge (not enough clear pixels)"
        update_area(aid, status=msg, last_checked=now.isoformat())
        if manual:
            notify(area["user_id"], f"Check for {area['name']}: {msg}.")
        return

        cause = likely_cause(base, recent, bbox) if loss_ha >= MIN_HA else "Unclear"
        
    if manual:
        status = f"Manual check: about {loss_ha:.1f} ha possible loss"
        update_area(aid, status=status, last_checked=now.isoformat())
        notify(area["user_id"],
               f"Manual check for {area['name']}: about {loss_ha:.1f} ha of possible "
               f"forest loss detected (not yet confirmed). Likely cause: {cause}. {maps_link(area)}")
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
                sent = notify(
                    area["user_id"],
                    f"Forest loss alert: {area['name']}\n"
                    f"About {loss_ha:.1f} ha of possible forest loss, seen on "
                    f"{CONFIRM_SCENES} recent Sentinel-2 passes.\nLikely cause: {cause}\n{maps_link(area)}\n"
                    f"This is an early warning from satellite data, so please verify on the ground.")
             sb("POST", "alerts", body={"area_id": aid, "loss_ha": loss_ha, "sent": sent, "cause": cause})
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

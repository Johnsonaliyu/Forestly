import math
import os
import uuid
import warnings
from datetime import datetime, timezone

import numpy as np

from common import log, sb, update_area
from worker import FOREST_NDVI, PIXEL_HA, STAC_URL, bbox_from_point, utm_crs

HANSEN_VERSIONS = [v.strip() for v in
                   os.getenv("HANSEN_VERSIONS", "GFC-2025-v1.13,GFC-2024-v1.12").split(",")]
HANSEN_BASE = "https://storage.googleapis.com/earthenginepartners-hansen"
TREE_THRESHOLD = int(os.getenv("TREE_THRESHOLD", "30"))  # tree cover % counted as forest
UNITS = 4000          # Hansen pixel = 1/4000 degree (about 27.8 m)
S2_FIRST_YEAR = 2019
S2_MAX_CLOUD = 50
S2_MAX_SCENES = 12
S2_MIN_VALID_PCT = 60  # a season needs clear pixels over this % of the area


def clean(x):
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def save_rows(rows):
    for i in range(0, len(rows), 100):
        sb("POST", "area_history", {"on_conflict": "area_id,source,year"},
           rows[i:i + 100], prefer="resolution=merge-duplicates,return=minimal")


# ---------------- Hansen ----------------
def tile_name(lat_top, lng_left):
    ns = "N" if lat_top >= 0 else "S"
    ew = "E" if lng_left >= 0 else "W"
    return f"{abs(lat_top):02d}{ns}_{abs(lng_left):03d}{ew}"


def hansen_url(version, layer, lat_top, lng_left):
    return (f"{HANSEN_BASE}/{version}/Hansen_{version}_{layer}_"
            f"{tile_name(lat_top, lng_left)}.tif")


def read_hansen(version, layer, bbox):
    """Reads the part of the Hansen tiles inside bbox onto a 1/4000-degree grid."""
    import rasterio
    from rasterio.windows import Window

    w, s, e, n = bbox
    col0, col1 = math.floor(w * UNITS), math.ceil(e * UNITS)
    row_top, row_bot = math.ceil(n * UNITS), math.floor(s * UNITS)
    out = np.zeros((row_top - row_bot, col1 - col0), dtype="uint8")

    lat_tops = range(math.ceil(s / 10) * 10, math.ceil(n / 10) * 10 + 1, 10)
    lng_lefts = range(math.floor(w / 10) * 10, math.floor(e / 10) * 10 + 1, 10)
    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
               CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
               GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="2")
    with rasterio.Env(**env):
        for top in lat_tops:
            for left in lng_lefts:
                a = max(col0, left * UNITS)
                b = min(col1, (left + 10) * UNITS)
                top_u = min(row_top, top * UNITS)
                bot_u = max(row_bot, (top - 10) * UNITS)
                if a >= b or top_u <= bot_u:
                    continue
                with rasterio.open(hansen_url(version, layer, top, left)) as src:
                    win = Window(a - left * UNITS, top * UNITS - top_u, b - a, top_u - bot_u)
                    data = src.read(1, window=win)
                r0, c0 = row_top - top_u, a - col0
                out[r0:r0 + data.shape[0], c0:c0 + data.shape[1]] = data
    return out, col0, row_top


def hansen_history(area):
    bbox = bbox_from_point(area["lat"], area["lng"], area["radius_km"])
    version, tc, loss, col0, row_top = None, None, None, 0, 0
    for v in HANSEN_VERSIONS:
        try:
            tc, col0, row_top = read_hansen(v, "treecover2000", bbox)
            loss, _, _ = read_hansen(v, "lossyear", bbox)
            version = v
            break
        except Exception as ex:
            log.warning("Hansen %s failed: %s", v, type(ex).__name__)
    if version is None:
        raise RuntimeError("Hansen data could not be read")

    h, w = tc.shape
    lat_c = (row_top - np.arange(h) - 0.5) / UNITS
    lng_c = (col0 + np.arange(w) + 0.5) / UNITS
    west, south, east, north = bbox
    inside = ((lat_c[:, None] >= south) & (lat_c[:, None] <= north)
              & (lng_c[None, :] >= west) & (lng_c[None, :] <= east))
    # pixel area in hectares (width shrinks with latitude)
    px_ha = (110574.0 / UNITS) * (111320.0 * np.cos(np.radians(lat_c)) / UNITS) / 10000.0
    area_ha = np.broadcast_to(px_ha[:, None], tc.shape)

    forest0 = inside & (tc >= TREE_THRESHOLD)
    total_ha = float(area_ha[inside].sum())
    last_year = int(version.split("-")[1])

    rows = []
    for year in range(2000, last_year + 1):
        k = year - 2000
        lost_by = forest0 & (loss >= 1) & (loss <= k)
        forest_ha = float(area_ha[forest0 & ~lost_by].sum())
        loss_ha = float(area_ha[forest0 & (loss == k)].sum()) if k >= 1 else None
        rows.append({"area_id": area["id"], "source": "hansen", "year": year,
                     "forest_ha": clean(forest_ha),
                     "forest_pct": clean(100 * forest_ha / total_ha) if total_ha else None,
                     "loss_ha": clean(loss_ha), "valid_pct": None, "scenes": None,
                     "note": version})
    return rows, version, last_year


# ---------------- Sentinel-2 ----------------
def offset_of(item):
    # Scenes processed with baseline 04.00 or later (from Jan 2022) carry a -1000 offset
    try:
        return 1000.0 if float(item.properties.get("s2:processing_baseline", "04.00")) >= 4.0 else 0.0
    except ValueError:
        return 1000.0


def s2_year(catalog, area, bbox, crs, year):
    from odc.stac import configure_rio, load

    configure_rio(cloud_defaults=True, aws={"aws_unsigned": True})
    start = datetime(year - 1, 11, 1, tzinfo=timezone.utc)
    end = datetime(year, 3, 1, tzinfo=timezone.utc)
    search = catalog.search(
        collections=["sentinel-2-l2a"], bbox=bbox,
        datetime=f"{start:%Y-%m-%dT%H:%M:%SZ}/{end:%Y-%m-%dT%H:%M:%SZ}",
        query={"eo:cloud_cover": {"lt": S2_MAX_CLOUD}}, max_items=150)
    items = list(search.items())
    items.sort(key=lambda i: i.properties.get("eo:cloud_cover", 100))
    items = items[:S2_MAX_SCENES]

    base = {"area_id": area["id"], "source": "sentinel2", "year": year,
            "forest_ha": None, "forest_pct": None, "loss_ha": None,
            "valid_pct": None, "scenes": len(items), "note": None}
    if not items:
        base["note"] = "no clear scenes"
        return base

    groups = {0.0: [], 1000.0: []}
    for it in items:
        groups[offset_of(it)].append(it)

    stacks = []
    for off, grp in groups.items():
        if not grp:
            continue
        ds = load(grp, bands=["red", "nir", "scl"], bbox=bbox, resolution=20,
                  crs=crs, groupby="solar_day")
        # SCL classes removed: 0 no data, 1 saturated, 3 shadow, 8/9 cloud, 10 cirrus
        clear = ~ds.scl.isin([0, 1, 3, 8, 9, 10])
        valid = clear & (ds.red > 0) & (ds.nir > 0)
        red = ((ds.red.astype("float32") - off) / 10000.0).clip(min=0).where(valid)
        nir = ((ds.nir.astype("float32") - off) / 10000.0).clip(min=0).where(valid)
        ndvi = ((nir - red) / (nir + red)).where((nir + red) > 0)
        stacks.append(ndvi.values)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(np.concatenate(stacks, axis=0), axis=0)
        finite = np.isfinite(med)
        valid_pct = 100.0 * float(finite.mean())
        base["valid_pct"] = clean(valid_pct)
        if valid_pct < S2_MIN_VALID_PCT:
            base["note"] = f"only {valid_pct:.0f}% clear pixels"
            return base
        forest_pct = 100.0 * float((med[finite] > FOREST_NDVI).mean())
    base["forest_pct"] = clean(forest_pct)
    base["forest_ha"] = clean(forest_pct / 100.0 * med.size * PIXEL_HA)
    return base


def sentinel2_history(area):
    from pystac_client import Client

    bbox = bbox_from_point(area["lat"], area["lng"], area["radius_km"])
    crs = utm_crs(area["lng"])
    catalog = Client.open(STAC_URL)
    now = datetime.now(timezone.utc)
    rows, ok = [], 0
    for year in range(S2_FIRST_YEAR, now.year + 1):
        if datetime(year, 3, 1, tzinfo=timezone.utc) > now:
            break  # that season is not finished yet
        try:
            row = s2_year(catalog, area, bbox, crs, year)
        except Exception as ex:
            log.warning("Sentinel-2 %s failed: %s", year, type(ex).__name__)
            row = {"area_id": area["id"], "source": "sentinel2", "year": year,
                   "forest_ha": None, "forest_pct": None, "loss_ha": None,
                   "valid_pct": None, "scenes": None, "note": "error"}
        if row["forest_ha"] is not None:
            ok += 1
        rows.append(row)
        log.info("Sentinel-2 %s: %s", year, row["forest_ha"])
    return rows, ok


def main():
    area_id = os.environ["AREA_ID"].strip()
    uuid.UUID(area_id)
    found = sb("GET", "watch_areas", {"id": f"eq.{area_id}", "select": "*"})
    if not found:
        log.error("Area not found")
        return
    area = found[0]
    parts = []
    try:
        hrows, version, last_year = hansen_history(area)
        save_rows(hrows)
        parts.append(f"Hansen 2000-{last_year}")
    except Exception:
        log.exception("Hansen failed")
        parts.append("Hansen unavailable")
    try:
        srows, ok = sentinel2_history(area)
        save_rows(srows)
        parts.append(f"Sentinel-2 {ok} of {len(srows)} seasons usable")
    except Exception:
        log.exception("Sentinel-2 failed")
        parts.append("Sentinel-2 failed")
    failed = all("unavailable" in p or "failed" in p for p in parts)
    status = "Analysis failed, try again" if failed else "Ready: " + "; ".join(parts)
    update_area(area_id, history_status=status,
                history_updated=datetime.now(timezone.utc).isoformat())


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log.exception("History job crashed")
        try:
            update_area(os.environ["AREA_ID"].strip(), history_status="Analysis failed, try again",
                        history_updated=datetime.now(timezone.utc).isoformat())
        except Exception:
            pass

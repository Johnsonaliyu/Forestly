import math
import os
import uuid
from datetime import datetime, timezone

import numpy as np

from common import log, sb, update_area
from geo import area_bbox, area_ring
from insights import build_summary, facts_from_rows, reserve_context

HANSEN_VERSIONS = [v.strip() for v in
                   os.getenv("HANSEN_VERSIONS", "GFC-2025-v1.13,GFC-2024-v1.12").split(",")]
HANSEN_BASE = "https://storage.googleapis.com/earthenginepartners-hansen"
TREE_THRESHOLD = int(os.getenv("TREE_THRESHOLD", "30"))  # tree cover % counted as forest
UNITS = 4000          # Hansen pixel = 1/4000 degree (about 27.8 m)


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


def ring_mask(ring, lng_c, lat_c):
    """True for pixel centres inside the ring (even-odd rule), worked out one image row at a time."""
    xs = np.array([p[0] for p in ring], dtype="float64")
    ys = np.array([p[1] for p in ring], dtype="float64")
    x1, y1, x2, y2 = xs, ys, np.roll(xs, -1), np.roll(ys, -1)
    keep = y1 != y2
    x1, y1, x2, y2 = x1[keep], y1[keep], x2[keep], y2[keep]
    out = np.zeros((len(lat_c), len(lng_c)), dtype=bool)
    for r, y in enumerate(lat_c):
        if y < ys.min() or y > ys.max():
            continue
        cross = (y1 > y) != (y2 > y)
        if not cross.any():
            continue
        xi = np.sort(x1[cross] + (y - y1[cross]) * (x2[cross] - x1[cross]) / (y2[cross] - y1[cross]))
        for a, b in zip(xi[0::2], xi[1::2]):
            out[r, np.searchsorted(lng_c, a):np.searchsorted(lng_c, b)] = True
    return out


def hansen_history(area):
    bbox = area_bbox(area)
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
    ring = area_ring(area)
    if ring:                              # a boundary or protected area: only count land inside it
        inside &= ring_mask(ring, lng_c, lat_c)
    # pixel area in hectares (width shrinks with latitude)
    px_ha = (110574.0 / UNITS) * (111320.0 * np.cos(np.radians(lat_c)) / UNITS) / 10000.0
    area_ha = np.broadcast_to(px_ha[:, None], tc.shape)

    forest0 = inside & (tc >= TREE_THRESHOLD)
    total_ha = float(area_ha[inside].sum())
    log.info("Counting %.0f ha inside the %s", total_ha, "boundary" if ring else "square around the pin")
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
    data = {"tc": tc, "loss": loss, "inside": inside, "forest0": forest0, "col0": col0,
            "row_top": row_top, "last_year": last_year, "threshold": TREE_THRESHOLD}
    return rows, version, last_year, data


def main():
    area_id = os.environ["AREA_ID"].strip()
    uuid.UUID(area_id)
    found = sb("GET", "watch_areas", {"id": f"eq.{area_id}", "select": "*"})
    if not found:
        log.error("Area not found")
        return
    area = found[0]
    try:
        rows, version, last_year, data = hansen_history(area)
        save_rows(rows)
    except Exception:
        log.exception("Hansen failed")
        update_area(area_id, history_status="Analysis failed, try again",
                    history_updated=datetime.now(timezone.utc).isoformat())
        return

    # The summary is written once here and stored, so opening the card never calls the model.
    # It is always replaced (by the AI text or the rule-based one), so it never goes stale.
    try:
        text, by_ai = build_summary(facts_from_rows(rows, reserve_context(area)))
        update_area(area_id, history_summary=text or None, history_summary_ai=by_ai)
    except Exception:
        log.warning("Could not save the summary (run migration.sql in Supabase)")

    # Map layers (loss by year, risk). A failure here never spoils the history above.
    try:
        from layers import save_layers
        save_layers(area, data)
    except Exception:
        log.exception("Map layers failed (are scikit-learn, scipy and Pillow installed?)")

    update_area(area_id, history_status=f"Ready: Hansen 2000-{last_year}",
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

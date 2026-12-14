import json
import math
import os
import re
import uuid
from datetime import datetime, timezone

import httpx
import numpy as np

from common import log, sb, update_area
from cause import GROQ_URL
from worker import bbox_from_point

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


# ---------------- plain-language summary ----------------
def facts_of(rows):
    first, last = rows[0], rows[-1]
    big = max(rows[1:], key=lambda r: r["loss_ha"] or 0)
    a, b = first["forest_ha"], last["forest_ha"]
    return {"first_year": first["year"], "first_ha": round(a, 1), "last_year": last["year"],
            "last_ha": round(b, 1), "percent_lost": round(100 * (a - b) / a) if a else 0,
            "biggest_loss_year": big["year"], "biggest_loss_ha": round(big["loss_ha"] or 0, 1),
            "loss_last_5_years_ha": round(sum(r["loss_ha"] or 0 for r in rows[-5:]), 1)}


def summary_of(rows):
    f = facts_of(rows)
    key = os.getenv("GROQ_API_KEY", "").strip()
    model = (os.getenv("GROQ_TEXT_MODEL") or os.getenv("GROQ_VISION_MODEL") or "").strip()
    if key and model:
        prompt = ("Explain these forest cover figures in 3 or 4 plain sentences. Use only these numbers. "
                  "Say that the data alone cannot prove the cause. Mention that the Hansen dataset "
                  "counts plantations as forest. Reply with the sentences only.\n" + json.dumps(f))
        try:
            r = httpx.post(GROQ_URL, timeout=60, headers={"Authorization": f"Bearer {key}"},
                           json={"model": model, "temperature": 0, "max_tokens": 600,
                                 "messages": [{"role": "user", "content": prompt}]})
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"] or ""
            text = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.S).strip()
            if text:
                return text[:900]
        except Exception as ex:
            log.warning("Summary failed: %s", type(ex).__name__)
    return (f"Forest went from about {f['first_ha']} ha in {f['first_year']} to {f['last_ha']} ha in "
            f"{f['last_year']} ({f['percent_lost']}% lost). The biggest drop was in {f['biggest_loss_year']}, "
            f"about {f['biggest_loss_ha']} ha. The data alone cannot show the cause, "
            "and plantations count as forest.")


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
        try:
            update_area(area_id, history_summary=summary_of(hrows))
        except Exception:
            log.warning("Could not save the summary (is the history_summary column created?)")
    except Exception:
        log.exception("Hansen failed")
        parts.append("Hansen unavailable")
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
      

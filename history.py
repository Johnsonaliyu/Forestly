import os
import uuid
from datetime import datetime, timezone

import ee

import gee
from common import log, sb, update_area

TREE_THRESHOLD = int(os.getenv("TREE_THRESHOLD", "30"))   # Hansen tree cover % counted as forest
S2_FIRST_YEAR = 2019
S2_MIN_SCENES = 4          # a season needs at least this many scenes
S2_MIN_VALID_PCT = 60      # and clear pixels over this % of the area


def save_rows(rows):
    for i in range(0, len(rows), 100):
        sb("POST", "area_history", {"on_conflict": "area_id,source,year"},
           rows[i:i + 100], prefer="resolution=merge-duplicates,return=minimal")


def blank(area, source, year, note=None, scenes=None, valid_pct=None):
    return {"area_id": area["id"], "source": source, "year": year, "forest_ha": None,
            "forest_pct": None, "loss_ha": None, "valid_pct": valid_pct, "scenes": scenes, "note": note}


def hansen_history(area, aoi, total_ha):
    """Forest each year = tree cover of 30% or more in 2000 minus all loss up to that year."""
    h = ee.Image(gee.HANSEN)
    loss = h.select("lossyear")
    forest_ha = ee.Image.pixelArea().divide(10000).updateMask(h.select("treecover2000").gte(TREE_THRESHOLD))
    groups = (forest_ha.addBands(loss)
              .reduceRegion(reducer=ee.Reducer.sum().group(groupField=1, groupName="lossyear"),
                            geometry=aoi, scale=loss.projection().nominalScale(),
                            maxPixels=1e10, tileScale=4)
              .get("groups").getInfo())
    by = {int(g["lossyear"]): float(g["sum"]) for g in groups}
    total = sum(by.values())
    rows = []
    for year in range(2000, gee.HANSEN_LAST_YEAR + 1):
        k = year - 2000
        lost = sum(v for y, v in by.items() if 1 <= y <= k)
        ha = max(total - lost, 0.0)
        rows.append({"area_id": area["id"], "source": "hansen", "year": year,
                     "forest_ha": ha, "forest_pct": 100 * ha / total_ha if total_ha else None,
                     "loss_ha": by.get(k) if k >= 1 else None, "valid_pct": None,
                     "scenes": None, "note": gee.HANSEN.split("/")[-1]})
    return rows


def s2_year(area, aoi, year, res, total_ha):
    """Dry-season (Nov to Feb) forest cover: share of clear pixels with NDVI above 0.6."""
    col = gee.s2_collection(aoi, f"{year - 1}-11-01", f"{year}-03-01", max_cloud=50)
    n = col.size().getInfo()
    if n < S2_MIN_SCENES:
        return blank(area, "sentinel2", year, "too few clear scenes", n)
    ndvi = gee.composite(col).select("ndvi")
    kw = dict(geometry=aoi, scale=res, maxPixels=1e10, tileScale=4)
    out = ee.Dictionary({
        "valid": ndvi.mask().unmask(0).rename("v").reduceRegion(reducer=ee.Reducer.mean(), **kw).get("v"),
        "forest": ndvi.gt(gee.FOREST_NDVI).rename("f").reduceRegion(reducer=ee.Reducer.mean(), **kw).get("f"),
    }).getInfo()
    valid_pct = 100.0 * (out.get("valid") or 0.0)
    if valid_pct < S2_MIN_VALID_PCT or out.get("forest") is None:
        return blank(area, "sentinel2", year, f"only {valid_pct:.0f}% clear pixels", n, valid_pct)
    pct = 100.0 * out["forest"]
    row = blank(area, "sentinel2", year, None, n, valid_pct)
    row.update(forest_pct=pct, forest_ha=pct / 100.0 * total_ha)
    return row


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
        gee.init()
        aoi = gee.aoi_geometry(area)
        total_ha = aoi.area(1).divide(10000).getInfo()
        res = gee.pick_resolution(area["radius_km"])
        try:
            save_rows(hansen_history(area, aoi, total_ha))
            parts.append(f"Hansen 2000-{gee.HANSEN_LAST_YEAR}")
        except Exception as ex:
            log.warning("Hansen failed: %s %s", type(ex).__name__, str(ex)[:150])
            parts.append("Hansen unavailable")
        rows, ok = [], 0
        now = datetime.now(timezone.utc)
        for year in range(S2_FIRST_YEAR, now.year + 1):
            if datetime(year, 3, 1, tzinfo=timezone.utc) > now:
                break                                  # that season is not finished yet
            try:
                row = s2_year(area, aoi, year, res, total_ha)
            except Exception as ex:
                log.warning("Sentinel-2 %s failed: %s %s", year, type(ex).__name__, str(ex)[:100])
                row = blank(area, "sentinel2", year, "error")
            ok += row["forest_ha"] is not None
            rows.append(row)
        save_rows(rows)
        parts.append(f"Sentinel-2 {ok} of {len(rows)} seasons usable")
    except Exception as ex:
        log.exception("History job failed")
        parts.append(f"failed ({type(ex).__name__})")
    failed = all("unavailable" in p or "failed" in p for p in parts)
    update_area(area_id, history_status="Analysis failed, try again" if failed else "Ready: " + "; ".join(parts),
                history_updated=datetime.now(timezone.utc).isoformat())


if __name__ == "__main__":
    main()

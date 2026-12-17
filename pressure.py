"""Which protected areas are under the most pressure?

For every reserve in the protected_areas table this reads the Hansen forest data (Rasterio) and
measures forest loss in three zones: inside the boundary, in the 1 km ring just outside it, and in
the 1-5 km ring beyond that. Reserves are then ranked by how much of their forest they lost in the
last five years, and written as one GeoJSON file (GeoPandas) that the map page draws.

Run from GitHub: Actions > Reserve pressure > Run workflow. Takes a while (about a minute for a
big reserve, seconds for a small one).
Local test:  python pressure.py --name Okomu --dry-run"""
import argparse
import json
import math

import numpy as np

import reserves as reserves_mod
from common import MAP_BUCKET, log, sb, storage_upload
from history import HANSEN_VERSIONS, TREE_THRESHOLD, UNITS, read_hansen, ring_mask

NEAR_M, FAR_M = 1000, 5000          # the two rings outside the boundary
RECENT_YEARS = 5
MIN_FOREST_HA = 20                  # reserves with less forest than this are listed but not ranked
BIG_WINDOW = 20_000_000             # pixels; above this the ring distances are worked out at half detail


# ---------------- zones and numbers (plain numpy, no network) ----------------
def zone_masks(inside, lat_mid):
    """Boolean masks for 'inside', 'near' (0-1 km outside) and 'far' (1-5 km outside)."""
    from scipy import ndimage
    dy = 110574.0 / UNITS
    dx = 111320.0 * math.cos(math.radians(lat_mid)) / UNITS
    if inside.size > BIG_WINDOW:
        small = ndimage.distance_transform_edt(~inside[::2, ::2], sampling=(dy * 2, dx * 2))
        dist = np.repeat(np.repeat(small, 2, 0), 2, 1)[:inside.shape[0], :inside.shape[1]]
    else:
        dist = ndimage.distance_transform_edt(~inside, sampling=(dy, dx))
    near = ~inside & (dist <= NEAR_M)
    far = ~inside & (dist > NEAR_M) & (dist <= FAR_M)
    return {"inside": inside, "near": near, "far": far}


def zone_stats(tc, loss, masks, px_ha_row, last_year, threshold=TREE_THRESHOLD):
    """Hectares and percentages per zone. px_ha_row: hectares of one pixel in each image row."""
    f0 = tc >= threshold
    has = loss >= 1
    k_last = last_year - 2000
    k_start = k_last - RECENT_YEARS

    def ha(cond):
        return float((cond.sum(axis=1) * px_ha_row).sum())

    out = {}
    for name, m in masks.items():
        forest0 = ha(m & f0)
        lost_total = ha(m & f0 & has & (loss <= k_last))
        lost_before = ha(m & f0 & has & (loss <= k_start))
        lost_recent = ha(m & f0 & has & (loss > k_start) & (loss <= k_last))
        forest_start = forest0 - lost_before
        out[name] = {
            "forest_2000_ha": forest0, "forest_now_ha": forest0 - lost_total,
            "lost_total_ha": lost_total, "lost_recent_ha": lost_recent,
            "lost_pct": 100 * lost_total / forest0 if forest0 > 0 else None,
            "recent_pct": 100 * lost_recent / forest_start if forest_start > 0 else None,
            "forest_start_ha": forest_start}
    return out


def analyse(r):
    """Numbers for one reserve, or None if the Hansen data could not be read."""
    ring = r["polygon"]
    lngs, lats = [p[0] for p in ring], [p[1] for p in ring]
    lat0 = (min(lats) + max(lats)) / 2
    pad_lat = (FAR_M + 300) / 110574.0
    pad_lng = (FAR_M + 300) / (111320.0 * math.cos(math.radians(lat0)))
    bbox = (min(lngs) - pad_lng, min(lats) - pad_lat, max(lngs) + pad_lng, max(lats) + pad_lat)
    version = tc = loss = None
    for v in HANSEN_VERSIONS:
        try:
            tc, col0, row_top = read_hansen(v, "treecover2000", bbox)
            loss, _, _ = read_hansen(v, "lossyear", bbox)
            version = v
            break
        except Exception as ex:
            log.warning("Hansen %s failed for %s: %s", v, r["name"], type(ex).__name__)
    if version is None:
        return None
    h, w = tc.shape
    lat_c = (row_top - np.arange(h) - 0.5) / UNITS
    lng_c = (col0 + np.arange(w) + 0.5) / UNITS
    inside = ring_mask(ring, lng_c, lat_c)
    px_ha = (110574.0 / UNITS) * (111320.0 * np.cos(np.radians(lat_c)) / UNITS) / 10000.0
    masks = zone_masks(inside, lat0)
    stats = zone_stats(tc, loss, masks, px_ha, int(version.split("-")[1]))
    stats["as_of"] = int(version.split("-")[1])
    return stats


def rank_all(results):
    """Adds rank, of and level. Only reserves with enough forest are ranked."""
    ranked = [x for x in results if x.get("stats") and x["stats"]["inside"]["recent_pct"] is not None
              and x["stats"]["inside"]["forest_start_ha"] >= MIN_FOREST_HA]
    ranked.sort(key=lambda x: -x["stats"]["inside"]["recent_pct"])
    n = len(ranked)
    for i, x in enumerate(ranked, start=1):
        x["rank"], x["of"] = i, n
        share = i / n
        x["level"] = ("highest" if share <= 0.10 else "high" if share <= 0.30
                      else "moderate" if share <= 0.60 else "lower")
    for x in results:
        x.setdefault("rank", None)
        x.setdefault("of", n)
        x.setdefault("level", None)
    return results


def properties(x):
    s = x.get("stats")
    p = {"id": x["id"], "name": x["name"], "designation": x.get("designation"), "state": x.get("state"),
         "area_km2": x.get("area_km2"), "rank": x["rank"], "of": x["of"], "level": x["level"]}
    if s:
        ins, near, far = s["inside"], s["near"], s["far"]
        r = lambda v, d=1: None if v is None else round(float(v), d)
        p.update(as_of=s["as_of"], forest_2000_ha=r(ins["forest_2000_ha"], 0), forest_now_ha=r(ins["forest_now_ha"], 0),
                 lost_pct=r(ins["lost_pct"]), recent_pct=r(ins["recent_pct"]), recent_ha=r(ins["lost_recent_ha"], 0),
                 near_recent_pct=r(near["recent_pct"]), far_recent_pct=r(far["recent_pct"]))
        ratio = None
        if ins["recent_pct"] and near["recent_pct"] is not None and ins["recent_pct"] >= 0.05:
            ratio = near["recent_pct"] / ins["recent_pct"]
        p["outside_ratio"] = r(ratio, 2)
    return p


# ---------------- output ----------------
def to_geojson(results):
    """GeoJSON text. GeoPandas repairs and lightens the boundaries; a plain version is the fallback."""
    props = [properties(x) for x in results]
    try:
        import geopandas as gpd
        from shapely.geometry import Polygon
        gdf = gpd.GeoDataFrame(props, geometry=[Polygon(x["polygon"]) for x in results], crs="EPSG:4326")
        gdf["geometry"] = gdf.geometry.buffer(0).simplify(0.002, preserve_topology=True)
        return gdf.to_json(na="null")
    except ImportError:
        log.warning("GeoPandas is not installed: writing plain GeoJSON instead")
    feats = []
    for x, p in zip(results, props):
        ring = reserves_mod.douglas_peucker([tuple(q) for q in x["polygon"]], 0.002)
        feats.append({"type": "Feature", "properties": p,
                      "geometry": {"type": "Polygon", "coordinates": [[list(q) for q in ring]]}})
    return json.dumps({"type": "FeatureCollection", "features": feats})


def load_reserves():
    out, offset = [], 0
    while True:
        page = sb("GET", "protected_areas", {
            "select": "id,name,designation,state,area_km2,polygon", "order": "name.asc",
            "limit": "200", "offset": str(offset)}) or []
        out += page
        if len(page) < 200:
            return out
        offset += 200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", help="only reserves whose name contains this")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dry-run", action="store_true", help="write pressure.geojson here instead of uploading")
    args = ap.parse_args()
    rows = load_reserves()
    if args.name:
        rows = [r for r in rows if args.name.lower() in r["name"].lower()]
    if args.limit:
        rows = rows[:args.limit]
    log.info("Measuring %d protected areas", len(rows))
    results = []
    for i, r in enumerate(rows, start=1):
        try:
            r["stats"] = analyse(r)
        except Exception as ex:
            log.warning("Skipped %s: %s", r["name"], type(ex).__name__)
            r["stats"] = None
        s = r["stats"]
        log.info("[%d/%d] %s: %s", i, len(rows), r["name"],
                 "no data" if not s else f"lost {s['inside']['recent_pct'] or 0:.1f}% of its forest in the last {RECENT_YEARS} years")
        results.append(r)
    results = rank_all(results)
    text = to_geojson(results)
    if args.dry_run:
        open("pressure.geojson", "w", encoding="utf-8").write(text)
        log.info("Wrote pressure.geojson (%d KB)", len(text) // 1024)
    else:
        storage_upload("reserves.geojson", text.encode("utf-8"), "application/json", bucket=MAP_BUCKET)
        log.info("Uploaded reserves.geojson (%d KB)", len(text) // 1024)
    top = [x for x in results if x["rank"]][:10]
    log.info("Most pressured: %s", "; ".join(f"{x['rank']}. {x['name']} ({x['stats']['inside']['recent_pct']:.1f}%)" for x in top))


if __name__ == "__main__":
    main()

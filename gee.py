"""Everything that talks to Google Earth Engine lives here."""
import io
import json
import math
import os
from datetime import datetime, timedelta, timezone

import ee
import httpx

import geo
from common import log

S2 = "COPERNICUS/S2_SR_HARMONIZED"                 # newer scenes already shifted to match older ones
HANSEN = "UMD/hansen/global_forest_change_2025_v1_13"
HANSEN_LAST_YEAR = 2025
WORLDCOVER = "ESA/WorldCover/v200"
WDPA = "WCMC/WDPA/current/polygons"
VIIRS = [("NASA/LANCE/SNPP_VIIRS/C2", "SNPP"), ("NASA/LANCE/NOAA20_VIIRS/C2", "NOAA20")]

FOREST_NDVI = 0.6          # baseline pixel counts as forest above this
NDVI_DROP = -0.25          # NDVI must fall by more than this
NBR_DROP = -0.20           # NBR must also fall by more than this
RECENT_NDVI_MAX = 0.5      # and the recent NDVI must be below this
MAX_CLOUD = 40             # skip scenes with more than this % cloud
MAX_PATCHES = 25
_ready = False


def init():
    """Signs in with the service-account key stored in the GEE_KEY secret."""
    global _ready
    if _ready:
        return
    raw = os.environ.get("GEE_KEY", "").strip()
    if not raw:
        raise RuntimeError("GEE_KEY secret is missing")
    key = json.loads(raw)
    creds = ee.ServiceAccountCredentials(key["client_email"], key_data=raw)
    ee.Initialize(creds, project=key["project_id"])
    _ready = True


def pick_resolution(radius_km):
    """Bigger areas use coarser pixels so each Earth Engine request stays small."""
    return 20 if radius_km <= 5 else 40 if radius_km <= 15 else 60 if radius_km <= 30 else 100


def aoi_geometry(area):
    ring = geo.area_ring(area)
    if ring:
        return ee.Geometry.Polygon([[list(p) for p in ring]], geodesic=False)
    return ee.Geometry.Rectangle(geo.area_bbox(area), geodesic=False)


# ---------------- Sentinel-2 ----------------
def s2_collection(aoi, start, end, max_cloud=MAX_CLOUD):
    """Cloud-masked Sentinel-2 scenes with bands blue, green, red, nir, swir (0 to 1)."""
    def prep(img):
        scl = img.select("SCL")                    # 1 saturated, 3 shadow, 8/9 cloud, 10 cirrus
        clear = scl.neq(1).And(scl.neq(3)).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))
        out = (img.select(["B2", "B3", "B4", "B8", "B12"]).divide(10000)
               .rename(["blue", "green", "red", "nir", "swir"]).updateMask(clear))
        return out.copyProperties(img, ["system:time_start"])

    return (ee.ImageCollection(S2).filterBounds(aoi).filterDate(start, end)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud)).map(prep))


def composite(col):
    """Median of the scenes plus ndvi and nbr bands."""
    m = col.median()
    return m.addBands([m.normalizedDifference(["nir", "red"]).rename("ndvi"),
                       m.normalizedDifference(["nir", "swir"]).rename("nbr")])


def counts(*cols):
    """[[scene count, newest scene time in ms], ...] for each collection, in one request."""
    return ee.List([ee.List([c.size(), c.aggregate_max("system:time_start")]) for c in cols]).getInfo()


def detect(base, recent, aoi, res, min_ha):
    """Finds loss on Google's servers. Returns the share of clear pixels, the loss in hectares
    and the loss image (small specks removed)."""
    b_ndvi, r_ndvi = base.select("ndvi"), recent.select("ndvi")
    loss = (b_ndvi.gt(FOREST_NDVI)
            .And(r_ndvi.subtract(b_ndvi).lt(NDVI_DROP))
            .And(recent.select("nbr").subtract(base.select("nbr")).lt(NBR_DROP))
            .And(r_ndvi.lt(RECENT_NDVI_MAX))).selfMask()
    min_px = max(3, int(min_ha / (res * res / 10000.0)))
    big = loss.updateMask(loss.connectedPixelCount(min_px + 40, False).gte(min_px))
    valid = (b_ndvi.mask().And(r_ndvi.mask()).And(base.select("nbr").mask())
             .And(recent.select("nbr").mask())).unmask(0).rename("valid")
    kw = dict(geometry=aoi, scale=res, maxPixels=1e10, tileScale=4)
    stats = ee.Dictionary({
        "valid": valid.reduceRegion(reducer=ee.Reducer.mean(), **kw).get("valid"),
        "loss_ha": ee.Image.pixelArea().divide(10000).updateMask(big)
                   .reduceRegion(reducer=ee.Reducer.sum(), **kw).get("area")}).getInfo()
    return {"valid": stats.get("valid") or 0.0, "loss_ha": stats.get("loss_ha") or 0.0, "big": big}


def shape_features(geometry, area_ha):
    """Elongation (long thin = big), fill (blocky = near 1) and extent in metres, from the outline."""
    polys = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
    rings = [p[0] for p in polys]
    ring = max(rings, key=lambda r: (max(x for x, _ in r) - min(x for x, _ in r))
               * (max(y for _, y in r) - min(y for _, y in r)))[:-1] or [[0, 0]]
    lat0 = sum(p[1] for p in ring) / len(ring)
    kx, ky = 111320.0 * math.cos(math.radians(lat0)), 110574.0
    xs, ys = [p[0] * kx for p in ring], [p[1] * ky for p in ring]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs) / n
    syy = sum((y - my) ** 2 for y in ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / n
    half_tr = (sxx + syy) / 2
    disc = math.sqrt(max(half_tr ** 2 - (sxx * syy - sxy ** 2), 0.0))
    elong = min(50.0, math.sqrt(max(half_tr + disc, 1e-6) / max(half_tr - disc, 1e-6)))
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    fill = min(1.0, area_ha * 10000.0 / (w * h)) if w * h > 0 else 1.0
    return elong, fill, max(w, h)


def patch_data(big, base, recent, aoi, res):
    """The largest loss patches with their outlines and measurements. Returns (patches, fc)."""
    wc = ee.ImageCollection(WORLDCOVER).first().select("Map")
    vectors = big.reduceToVectors(geometry=aoi, scale=res, geometryType="polygon",
                                  eightConnected=False, maxPixels=1e10, tileScale=4)

    def props(f):
        g = f.geometry()
        c = g.centroid(1).coordinates()
        return f.set({"area_ha": g.area(1).divide(10000), "lng": c.get(0), "lat": c.get(1)})

    fc = vectors.map(props).sort("area_ha", False).limit(MAX_PATCHES)
    stack = ee.Image.cat([
        base.select("ndvi").rename("ndvi_before"), recent.select("ndvi").rename("ndvi_after"),
        recent.select("nbr").subtract(base.select("nbr")).rename("nbr_drop"),
        recent.select("swir").rename("swir_after"), recent.select("red").rename("red_after"),
        wc.eq(40).rename("prev_crop"), wc.eq(10).rename("prev_tree")])
    fc = stack.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=res, tileScale=4)
    ring_stack = ee.Image.cat([wc.eq(40).rename("crop_ring"), wc.eq(50).rename("built_ring"),
                               wc.eq(10).rename("tree_ring"), wc.eq(80).rename("water_ring")])
    rings = fc.map(lambda f: ee.Feature(f.geometry().buffer(300).difference(f.geometry(), 1))
                   .set("sid", f.id()))
    rings = ring_stack.reduceRegions(collection=rings, reducer=ee.Reducer.mean(),
                                     scale=max(res, 20), tileScale=4)
    data = ee.Dictionary({"patches": fc, "rings": rings}).getInfo()

    ring_by = {f["properties"].get("sid"): f["properties"] for f in data["rings"]["features"]}
    patches = []
    for rank, f in enumerate(data["patches"]["features"], start=1):
        p, r = f["properties"], ring_by.get(f["id"], {})
        elong, fill, extent = shape_features(f["geometry"], p["area_ha"])
        patches.append({
            "rank": rank, "area_ha": p["area_ha"], "pixels": round(p["area_ha"] * 10000 / (res * res)),
            "lat": p["lat"], "lng": p["lng"], "elong": elong, "fill": fill, "extent_m": extent,
            "ndvi_before": p.get("ndvi_before"), "ndvi_after": p.get("ndvi_after"),
            "nbr_drop": p.get("nbr_drop"), "swir_after": p.get("swir_after"),
            "red_after": p.get("red_after"), "prev_crop": p.get("prev_crop"),
            "prev_tree": p.get("prev_tree"), "crop_ring": r.get("crop_ring"),
            "built_ring": r.get("built_ring"), "tree_ring": r.get("tree_ring"),
            "water_ring": r.get("water_ring"), "geometry": f["geometry"]})
    return patches, fc


# ---------------- protected areas, fires, pictures ----------------
def protected_areas(aoi):
    """WDPA protected areas near the area, in the same shape geo.locate_protected expects."""
    clip = aoi.bounds(1).buffer(5000, 100)

    def cut(f):
        return f.setGeometry(f.geometry().intersection(clip, 100).simplify(50))

    fc = ee.FeatureCollection(WDPA).filterBounds(clip).filter(ee.Filter.neq("STATUS", "Proposed")).map(cut)
    feats = fc.getInfo()["features"]
    for f in feats:                                 # flatten GeometryCollections into polygons
        g = f.get("geometry") or {}
        if g.get("type") == "GeometryCollection":
            polys = [x["coordinates"] for x in g["geometries"] if x["type"] == "Polygon"]
            polys += [c for x in g["geometries"] if x["type"] == "MultiPolygon" for c in x["coordinates"]]
            f["geometry"] = {"type": "MultiPolygon", "coordinates": polys}
    return geo._parse_protected(feats)


def viirs_hotspots(aoi, days=2, min_conf=1):
    """Recent VIIRS fire detections (375 m) inside the area, from Earth Engine's NASA copy."""
    end = datetime.now(timezone.utc) + timedelta(days=1)
    start = end - timedelta(days=days + 1)
    out = []
    for coll_id, name in VIIRS:
        col = (ee.ImageCollection(coll_id).filterBounds(aoi)
               .filterDate(start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")))

        def per_image(img):
            keep = img.select("confidence").gte(min_conf)       # drops low confidence
            return (img.select(["frp", "confidence", "acq_epoch"]).updateMask(keep)
                    .sample(region=aoi, scale=375, geometries=True))

        for f in ee.FeatureCollection(col.map(per_image)).flatten().getInfo()["features"]:
            p, (lng, lat) = f["properties"], f["geometry"]["coordinates"]
            if p.get("acq_epoch") is None:
                continue
            t = datetime.fromtimestamp(float(p["acq_epoch"]), timezone.utc)
            out.append({"latitude": lat, "longitude": lng, "acq_date": t.strftime("%Y-%m-%d"),
                        "acq_time": t.strftime("%H%M"), "frp": p.get("frp"),
                        "confidence": "h" if p.get("confidence", 0) >= 2 else "n", "source": name})
    return out


def before_after_png(base, recent, fc, patch):
    """One PNG: BEFORE on the left, AFTER on the right, detected loss outlined in red."""
    from PIL import Image, ImageDraw, ImageFont

    region = ee.Geometry.Point([patch["lng"], patch["lat"]]).buffer(max(500.0, 3.0 * patch["extent_m"])).bounds()
    outline = ee.Image().byte().paint(fc, 1, 2).visualize(palette=["ff2828", "ff2828"], min=0, max=1)
    vis = {"bands": ["red", "green", "blue"], "min": 0.0, "max": 0.25, "gamma": 1.3}
    panels = []
    for comp in (base, recent):
        url = comp.visualize(**vis).blend(outline).getThumbURL(
            {"region": region, "dimensions": 420, "format": "png"})
        r = httpx.get(url, timeout=180)
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content)).convert("RGBA")
        bg = Image.new("RGBA", img.size, (70, 70, 70, 255))     # masked cloud shows grey
        panels.append(Image.alpha_composite(bg, img).convert("RGB"))
    w, h = panels[0].size
    sheet = Image.new("RGB", (w * 2 + 8, h), (255, 255, 255))
    sheet.paste(panels[0], (0, 0))
    sheet.paste(panels[1], (w + 8, 0))
    d = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default(size=18)
    except TypeError:
        font = ImageFont.load_default()
    for x0, text in ((0, "BEFORE"), (w + 8, "AFTER")):
        d.rectangle([x0 + 4, 4, x0 + 4 + 12 * len(text) + 8, 28], fill=(0, 0, 0))
        d.text((x0 + 8, 6), text, fill=(255, 255, 0), font=font)
    buf = io.BytesIO()
    sheet.save(buf, format="PNG")
    return buf.getvalue()

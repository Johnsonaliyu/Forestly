"""NASA FIRMS active-fire hotspots (free MAP_KEY from https://firms.modaps.eosdis.nasa.gov/api/map_key/)."""
import csv
import io
from datetime import datetime, timedelta, timezone

import httpx

from common import log

FIRMS_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
SOURCES = ["VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT"]   # 375 m near-real-time VIIRS detections
CHUNK_DAYS = 5                                      # keeps each request small


def parse_csv(text, source):
    """List of hotspot dicts, or None when the reply is an error message and not a CSV."""
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or "latitude" not in reader.fieldnames:
        return None
    rows = []
    for r in reader:
        try:
            lat, lng = float(r["latitude"]), float(r["longitude"])
        except (KeyError, ValueError, TypeError):
            continue
        conf = str(r.get("confidence") or "").strip().lower()
        if conf in ("l", "low"):                    # drop low-confidence detections
            continue
        try:
            frp = float(r.get("frp"))
        except (TypeError, ValueError):
            frp = None
        rows.append({"latitude": lat, "longitude": lng, "acq_date": r.get("acq_date"),
                     "acq_time": str(r.get("acq_time") or "0").zfill(4),
                     "confidence": conf, "frp": frp, "source": source})
    return rows


def fetch_hotspots(map_key, bbox, days=2, sources=SOURCES, today=None):
    """(hotspots, errors) for the last `days` days inside bbox = [west, south, east, north]."""
    w, s, e, n = bbox
    area = f"{w:.4f},{s:.4f},{e:.4f},{n:.4f}"
    today = today or datetime.now(timezone.utc).date()
    first = today - timedelta(days=days - 1)
    out, errors = [], 0
    for source in sources:
        d = first
        while d <= today:
            span = min(CHUNK_DAYS, (today - d).days + 1)
            url = f"{FIRMS_URL}/{map_key}/{source}/{area}/{span}/{d.isoformat()}"
            try:
                r = httpx.get(url, timeout=60)
                rows = parse_csv(r.text, source) if r.status_code == 200 else None
                if rows is None:
                    errors += 1
                    log.warning("FIRMS gave no usable data for %s (HTTP %s)", source, r.status_code)
                else:
                    out.extend(rows)
            except Exception as ex:
                errors += 1
                log.warning("FIRMS request failed: %s", type(ex).__name__)
            d += timedelta(days=span)
    return out, errors

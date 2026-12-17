"""Map layers made from the Hansen forest data of one watched area.

1. lossyear.png: every forest-loss pixel with its year, so the map can replay loss year by year.
2. risk.png: where forest loss is most likely in the next five years, from a scikit-learn model
   that is first tested on years it has not seen (a backtest), with the scores saved beside it.

Runs inside the history job (GitHub Actions). Needs numpy, scipy, scikit-learn and Pillow."""
import io
import json
import math
from datetime import datetime, timezone

import numpy as np

from common import MAP_BUCKET, log, sb, storage_upload

UNITS = 4000                 # Hansen pixels per degree (about 27.8 m)
PIXEL_M = 27.5
HORIZON = 5                  # years ahead the model looks
FOREST_CELL = 0.5            # a cell counts as forest when half of it is
LOSS_CELL = 0.05             # a cell "lost forest" when 5% of it was cleared
MIN_POSITIVES_TRAIN = 200
MIN_POSITIVES_TEST = 100
MAX_ROWS = 120_000
FEATURES = ["dist_loss_km", "dist_open_km", "dist_edge_km", "loss_1km", "loss_5km",
            "recent_loss_1km", "forest_1km", "tree_cover"]


def _png(rgba):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG", optimize=True)
    return buf.getvalue()


def block_reduce(a, b, how="mean"):
    """Shrinks a 2-D array by an integer factor b (edges that do not fill a block are dropped)."""
    if b == 1:
        return a.astype("float32") if how == "mean" else a
    h2, w2 = a.shape[0] // b, a.shape[1] // b
    v = a[:h2 * b, :w2 * b].reshape(h2, b, w2, b)
    return v.mean(axis=(1, 3), dtype="float32") if how == "mean" else v.max(axis=(1, 3))


# ---------------- 1. loss by year ----------------
def lossyear_png(loss, forest0, max_side=1600):
    """RGBA picture: red channel holds the year (2001 = 1 ... 2025 = 25), alpha marks loss pixels.
    Returns (png bytes, shrink factor)."""
    ly = np.where(forest0 & (loss >= 1), loss, 0).astype("uint8")
    b = max(1, math.ceil(max(ly.shape) / max_side))
    if b > 1:
        ly = block_reduce(ly, b, "max")          # the latest year in each block stays visible
    rgba = np.zeros(ly.shape + (4,), dtype="uint8")
    rgba[..., 0] = ly
    rgba[..., 3] = np.where(ly > 0, 255, 0)
    return _png(rgba), b


# ---------------- 2. risk of future forest loss ----------------
def _edt_km(mask_of_targets, cell_m, cap_km):
    """Distance from every cell to the nearest True cell, in km (NaN if there is none)."""
    from scipy import ndimage
    if not mask_of_targets.any():
        return np.full(mask_of_targets.shape, np.nan, dtype="float32")
    d = ndimage.distance_transform_edt(~mask_of_targets) * cell_m / 1000.0
    return np.minimum(d, cap_km).astype("float32")


def cell_stack(tc, loss, inside, T, b, cell_m, forest_threshold):
    """Cell-level arrays for the situation at the end of year T (T is 2000-based, e.g. 20 = 2020)."""
    f0 = tc >= forest_threshold
    has_loss = loss >= 1
    lost = f0 & has_loss & (loss <= T)
    recent = f0 & has_loss & (loss <= T) & (loss > T - 5)
    future = f0 & has_loss & (loss > T) & (loss <= T + HORIZON)
    forest = f0 & ~lost
    return {
        "forest": block_reduce(forest, b), "lost": block_reduce(lost, b),
        "recent": block_reduce(recent, b), "future": block_reduce(future, b),
        "tc": block_reduce(tc, b) if tc.dtype != bool else None,
        "inside": block_reduce(inside, b)}


def features_at(cs, cell_m):
    """Feature columns for every cell (2-D arrays, one per feature)."""
    from scipy import ndimage
    w1 = max(1, int(round(1000 / cell_m)))
    w5 = max(1, int(round(5000 / cell_m)))
    uf = lambda a, w: ndimage.uniform_filter(a, size=w, mode="nearest")
    return {
        "dist_loss_km": _edt_km(cs["lost"] >= 0.2, cell_m, 20),
        "dist_open_km": _edt_km(cs["forest"] < 0.3, cell_m, 20),
        "dist_edge_km": _edt_km(cs["inside"] < 0.5, cell_m, 20),
        "loss_1km": uf(cs["lost"], w1), "loss_5km": uf(cs["lost"], w5),
        "recent_loss_1km": uf(cs["recent"], w1), "forest_1km": uf(cs["forest"], w1),
        "tree_cover": cs["tc"]}


def _slice(tc, loss, inside, T, b, cell_m, th, with_label=True):
    cs = cell_stack(tc, loss, inside, T, b, cell_m, th)
    fx = features_at(cs, cell_m)
    elig = (cs["forest"] >= FOREST_CELL) & (cs["inside"] >= 0.5)
    X = np.column_stack([fx[k][elig] for k in FEATURES]).astype("float32")
    y = (cs["future"][elig] >= LOSS_CELL) if with_label else None
    return X, y, elig


def _sample(X, y, rng, cap=MAX_ROWS):
    if len(y) <= cap:
        return X, y
    pos = np.flatnonzero(y)
    neg = np.flatnonzero(~y)
    keep_pos = rng.choice(pos, min(len(pos), cap // 3), replace=False) if len(pos) else pos
    keep_neg = rng.choice(neg, min(len(neg), cap - len(keep_pos)), replace=False)
    idx = np.concatenate([keep_pos, keep_neg])
    return X[idx], y[idx]


def _model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=200,
                                          class_weight="balanced", random_state=0)


def _backtest(score, y):
    """How well do the scores rank the cells that really lost forest?"""
    from sklearn.metrics import average_precision_score, roc_auc_score
    base = float(y.mean())
    order = np.argsort(-score)
    out = {"auc": float(roc_auc_score(y, score)), "ap": float(average_precision_score(y, score)),
           "base_rate": base}
    for frac, key in ((0.10, "10"), (0.20, "20")):
        top = order[:max(1, int(len(y) * frac))]
        out["capture_" + key] = float(y[top].sum() / max(1, y.sum()))   # share of all loss caught
        out["lift_" + key] = float(y[top].mean() / base) if base > 0 else None
    return out


def risk_layer(tc, loss, inside, last_year, forest_threshold=30):
    """Returns (png bytes or None, meta dict, (rows, cols, factor) of the cell grid)."""
    rng = np.random.default_rng(0)
    H, W = tc.shape
    b = 4
    if (H // 4) * (W // 4) < 40_000:
        b = 2
    if (H // 2) * (W // 2) < 40_000:
        b = 1
    if (H // b) * (W // b) > 1_300_000:
        b = math.ceil(math.sqrt(H * W / 1_300_000))
    cell_m = PIXEL_M * b
    T_last = last_year - 2000
    T_test, T_train = T_last - HORIZON, T_last - 2 * HORIZON
    meta = {"method": "gradient boosting (scikit-learn)", "cell_m": round(cell_m), "horizon_years": HORIZON,
            "as_of": last_year, "trained_on": f"{2000 + T_train + 1}-{2000 + T_test} and {2000 + T_test + 1}-{last_year}",
            "features": FEATURES}
    if T_train < 3:
        return None, dict(meta, status="not_enough_history", reason="too few years of data"), None

    Xa, ya, _ = _slice(tc, loss, inside, T_train, b, cell_m, forest_threshold)
    Xb, yb, _ = _slice(tc, loss, inside, T_test, b, cell_m, forest_threshold)
    meta.update(n_train=int(len(ya)), n_test=int(len(yb)), pos_train=int(ya.sum()), pos_test=int(yb.sum()))
    if ya.sum() < MIN_POSITIVES_TRAIN or yb.sum() < MIN_POSITIVES_TEST:
        return None, dict(meta, status="not_enough_history",
                          reason="there is too little past forest loss here for a model to learn from"), None

    # 1) backtest: learn from the older years, then rank the newer years it has never seen
    m = _model().fit(*_sample(Xa, ya, rng))
    meta["backtest"] = _backtest(m.predict_proba(Xb)[:, 1], yb)

    # 2) final model on both periods, scoring the situation today
    Xt, _, elig = _slice(tc, loss, inside, T_last, b, cell_m, forest_threshold, with_label=False)
    Xs, ys = _sample(np.vstack([Xa, Xb]), np.concatenate([ya, yb]), rng)
    final = _model().fit(Xs, ys)
    score = final.predict_proba(Xt)[:, 1]
    pct = score.argsort().argsort() / max(1, len(score) - 1)         # 0 (lowest) to 1 (highest) within this area
    tier = np.zeros(len(score), dtype="uint8")                        # 0 none, 1 medium, 2 high, 3 very high
    tier[pct >= 0.65] = 1
    tier[pct >= 0.85] = 2
    tier[pct >= 0.95] = 3

    h2, w2 = elig.shape
    grid = np.zeros((h2, w2), dtype="uint8")
    grid[elig] = tier
    rgba = np.zeros((h2, w2, 4), dtype="uint8")
    for t, (r, g, bl, a) in {1: (253, 204, 138, 150), 2: (252, 141, 89, 190), 3: (215, 48, 31, 225)}.items():
        rgba[grid == t] = (r, g, bl, a)
    cells_forest = int(elig.sum())
    meta.update(status="ok", forest_cells=cells_forest,
                share_very_high=float((tier == 3).mean()), share_high=float((tier >= 2).mean()),
                importance=_importance(final, Xs, ys))
    return _png(rgba), meta, (h2, w2, b)


def _importance(model, X, y):
    """Which inputs mattered most (permutation importance on a small sample)."""
    try:
        from sklearn.inspection import permutation_importance
        n = min(len(y), 8000)
        idx = np.random.default_rng(1).choice(len(y), n, replace=False)
        r = permutation_importance(model, X[idx], y[idx], n_repeats=3, random_state=0, scoring="roc_auc")
        total = float(np.clip(r.importances_mean, 0, None).sum()) or 1.0
        return {k: round(float(max(0, v)) / total, 3) for k, v in zip(FEATURES, r.importances_mean)}
    except Exception:
        return None


# ---------------- saving ----------------
def _save_layer(area_id, kind, png, bounds, meta):
    path = f"{area_id}/{kind}.png" if png else None
    if png:
        storage_upload(path, png, "image/png", bucket=MAP_BUCKET)
    w, s, e, n = bounds
    sb("POST", "area_layers", {"on_conflict": "area_id,kind"},
       {"area_id": area_id, "kind": kind, "path": path, "west": w, "south": s, "east": e, "north": n,
        "meta": json.loads(json.dumps(meta, default=float)),
        "updated_at": datetime.now(timezone.utc).isoformat()},
       prefer="resolution=merge-duplicates,return=minimal")


def save_layers(area, data):
    """data: tc, loss, inside, forest0 arrays plus col0, row_top (window corner) and last_year, threshold."""
    tc, loss, inside, forest0 = data["tc"], data["loss"], data["inside"], data["forest0"]
    h, w = tc.shape
    west, north = data["col0"] / UNITS, data["row_top"] / UNITS
    east, south = west + w / UNITS, north - h / UNITS
    area_id = area["id"]

    try:
        png, b = lossyear_png(loss, forest0)
        _save_layer(area_id, "lossyear", png, (west, south, east, north),
                    {"first_year": 2001, "last_year": data["last_year"], "shrink": b})
        log.info("Saved the loss-by-year layer (%d KB)", len(png) // 1024)
    except Exception:
        log.exception("Loss-by-year layer failed")

    try:
        png, meta, grid = risk_layer(tc, loss, inside, data["last_year"], data["threshold"])
        if grid:
            h2, w2, b = grid                     # the cell grid covers only whole blocks
            bounds = (west, north - h2 * b / UNITS, west + w2 * b / UNITS, north)
        else:
            bounds = (west, south, east, north)
        _save_layer(area_id, "risk", png, bounds, meta)
        log.info("Risk layer: %s%s", meta.get("status"),
                 f", backtest AUC {meta['backtest']['auc']:.2f}" if meta.get("backtest") else "")
    except Exception:
        log.exception("Risk layer failed")
  

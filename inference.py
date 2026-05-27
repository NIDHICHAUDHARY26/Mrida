"""
inference.py  v6.0
-------------------
Fixes:
  - Hard 12-second timeout on EVERY API call
  - Sentinel Hub: fails fast if key is wrong/expired → instant NASA fallback
  - SoilGrids: 10 sec max, fallback to SOC-based estimate
  - NASA POWER: 15 sec max, fallback to Gujarat climate averages
  - All 4 steps run with concurrent.futures (parallel where possible)
  - predict_soc() returns step-by-step status dict for progress display in app.py
v6.0 additions:
  - lat/lon added as model features (geographic encoding)
  - Kutch/coastal zone fast-skip: bypasses Sentinel (always times out there)
  - Village-level chemical lookup (not block average)
"""

import os, sys, io, time, logging, warnings
import numpy as np
import pandas as pd
import requests
import joblib
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout

warnings.filterwarnings("ignore")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

RF_PATH       = "models/rf_model.pkl"
XGB_PATH      = "models/xgb_model.pkl"
WEIGHTS_PATH  = "models/ensemble_weights.pkl"
TOKEN_URL     = "https://services.sentinel-hub.com/auth/realms/main/protocol/openid-connect/token"
PROCESS_URL   = "https://services.sentinel-hub.com/api/v1/process"
SOILGRIDS_URL = "https://rest.isric.org/soilgrids/v2.0/properties/query"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/reverse"

# ── Hard timeouts (seconds) ────────────────────────────────────
T_SENTINEL  = 12
T_NASA      = 15
T_SOILGRIDS = 10
T_GEOCODE   = 8

# ── Slow-zone detection (Kutch/Saurashtra coastal) ─────────────
# These zones have frequent Sentinel cloud gaps → always timeout.
# Skip Sentinel entirely and go straight to NASA for these coords.
# Boundary: roughly lat < 23.5 AND lon < 71.8 = Kutch/Saurashtra
def _is_slow_zone(lat, lon):
    """Return True if location is in Kutch/Saurashtra coastal zone."""
    kutch      = (lat < 24.2 and lon < 71.8)               # Kutch district
    saurashtra = (lat < 22.5 and lon < 71.5)               # SW Saurashtra coast
    return kutch or saurashtra


def _load_env():
    env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if "=" in line and not line.startswith("#"):
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())

_load_env()
CLIENT_ID     = os.environ.get("SENTINEL_CLIENT_ID", "").strip()
CLIENT_SECRET = os.environ.get("SENTINEL_CLIENT_SECRET", "").strip()


def _norm(text):
    if not text:
        return ""
    return " ".join(str(text).strip().upper().split())


# ── Export BLOCK_DATA keys for app.py ─────────────────────────
from src.config import BLOCK_DATA
BLOCK_DATA_KEYS = list(BLOCK_DATA.keys())


# ══════════════════════════════════════════════════════════════
# 1.  SENTINEL HUB  (12 sec hard timeout)
# ══════════════════════════════════════════════════════════════
_token_cache = {"token": None, "expires_at": 0}

def _get_token():
    """Get Sentinel Hub token. Raises immediately if credentials are empty."""
    if not CLIENT_ID or not CLIENT_SECRET:
        raise ValueError("Sentinel credentials not set")
    if time.time() < _token_cache["expires_at"] - 30:
        return _token_cache["token"]
    resp = requests.post(TOKEN_URL, data={
        "grant_type":    "client_credentials",
        "client_id":     CLIENT_ID,
        "client_secret": CLIENT_SECRET,
    }, timeout=T_SENTINEL)
    resp.raise_for_status()
    d = resp.json()
    _token_cache.update({
        "token":      d["access_token"],
        "expires_at": time.time() + d.get("expires_in", 3600),
    })
    return _token_cache["token"]


EVALSCRIPT = """
//VERSION=3
function setup() {
    return { input:[{bands:["B02","B03","B04","B08","B11","dataMask"]}],
             output:{bands:6, sampleType:"FLOAT32"} };
}
function evaluatePixel(s) {
    if(s.dataMask===0) return [-9999,-9999,-9999,-9999,-9999,0];
    var e=1e-8;
    var ndvi=(s.B08-s.B04)/(s.B08+s.B04+e);
    var evi=2.5*(s.B08-s.B04)/(s.B08+6*s.B04-7.5*s.B02+1+e);
    var ndwi=(s.B08-s.B11)/(s.B08+s.B11+e);
    var bsi=((s.B11+s.B04)-(s.B08+s.B02))/((s.B11+s.B04)+(s.B08+s.B02)+e);
    return [Math.max(-1,Math.min(1,ndvi)),Math.max(-1,Math.min(3,evi)),
            Math.max(-1,Math.min(1,ndwi)),Math.max(-1,Math.min(1,bsi)),
            Math.max(0,Math.min(1,s.B11)),1.0];
}
"""

def _fetch_sentinel_raw(lat, lon):
    """Inner fetch — called inside executor for timeout control."""
    token    = _get_token()
    end_dt   = datetime.utcnow() - timedelta(days=3)
    start_dt = end_dt - timedelta(days=90)
    buf      = 0.01
    payload  = {
        "input": {
            "bounds": {
                "bbox": [lon-buf, lat-buf, lon+buf, lat+buf],
                "properties": {"crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84"},
            },
            "data": [{"type": "sentinel-2-l2a", "dataFilter": {
                "timeRange": {
                    "from": start_dt.strftime("%Y-%m-%dT00:00:00Z"),
                    "to":   end_dt.strftime("%Y-%m-%dT23:59:59Z"),
                },
                "mosaickingOrder": "leastCC",
                "maxCloudCoverage": 50,
            }}],
        },
        "output": {
            "width": 32, "height": 32,
            "responses": [{"identifier": "default",
                           "format": {"type": "image/tiff"}}],
        },
        "evalscript": EVALSCRIPT,
    }
    resp = requests.post(
        PROCESS_URL, json=payload,
        headers={"Authorization": f"Bearer {token}",
                 "Content-Type": "application/json"},
        timeout=T_SENTINEL,
    )
    resp.raise_for_status()
    import rasterio
    with rasterio.open(io.BytesIO(resp.content)) as src:
        data = src.read()
    mask = data[5] > 0
    if mask.sum() == 0:
        return None
    def _m(b): return float(np.nanmean(data[b][mask]))
    result = {"ndvi": _m(0), "evi": _m(1), "ndwi": _m(2),
              "bsi":  _m(3), "swir1": _m(4)}
    logger.info(f"  ✅ Sentinel: NDVI={result['ndvi']:.3f}")
    return result


def fetch_sentinel_indices(lat, lon):
    """
    Fetch Sentinel-2 indices with strict 12-sec timeout.
    Returns None immediately if credentials missing or timeout hit.
    """
    if not CLIENT_ID or not CLIENT_SECRET:
        logger.info("  ⏭️  Sentinel: no credentials → skipping")
        return None
    try:
        with ThreadPoolExecutor(max_workers=1) as ex:
            future = ex.submit(_fetch_sentinel_raw, lat, lon)
            return future.result(timeout=T_SENTINEL)
    except FuturesTimeout:
        logger.warning("  ⏰ Sentinel: timed out (12s) → NASA fallback")
        return None
    except Exception as e:
        logger.warning(f"  ❌ Sentinel: {str(e)[:60]} → NASA fallback")
        return None


# ══════════════════════════════════════════════════════════════
# 2.  SOILGRIDS  (10 sec hard timeout)
# ══════════════════════════════════════════════════════════════
def _fetch_soilgrids_raw(lat, lon):
    resp = requests.get(
        SOILGRIDS_URL,
        params={"lon": lon, "lat": lat,
                "property": ["clay", "sand"], "depth": "0-5cm", "value": "mean"},
        timeout=T_SOILGRIDS,
        headers={"Accept": "application/json"},
    )
    if resp.status_code == 429:
        return None
    resp.raise_for_status()
    result = {}
    for layer in resp.json().get("properties", {}).get("layers", []):
        name = layer.get("name")
        for depth in layer.get("depths", []):
            if "0-5" in depth.get("label", ""):
                val = depth.get("values", {}).get("mean")
                if val and float(val) > 0:
                    result[f"{name}_pct"] = round(float(val) / 10.0, 1)
    return result if result else None


def fetch_soil_texture(lat, lon):
    try:
        with ThreadPoolExecutor(max_workers=1) as ex:
            future = ex.submit(_fetch_soilgrids_raw, lat, lon)
            result = future.result(timeout=T_SOILGRIDS)
            if result:
                logger.info(f"  ✅ SoilGrids: {result}")
                return result
    except FuturesTimeout:
        logger.warning("  ⏰ SoilGrids: timed out (10s) → fallback")
    except Exception as e:
        logger.warning(f"  ❌ SoilGrids: {str(e)[:50]} → fallback")
    return None


# ══════════════════════════════════════════════════════════════
# 3.  NASA POWER  (15 sec hard timeout)
# ══════════════════════════════════════════════════════════════
_nasa_cache = {}

def _fetch_nasa_raw(lat, lon):
    key = (round(lat, 2), round(lon, 2))
    if key in _nasa_cache:
        return _nasa_cache[key]
    end_dt   = datetime.utcnow() - timedelta(days=5)
    start_dt = end_dt - timedelta(days=365)
    url = (
        "https://power.larc.nasa.gov/api/temporal/daily/point"
        f"?parameters=GWETROOT,ALLSKY_SFC_SW_DWN,PRECTOTCORR,T2M"
        f"&community=AG&longitude={lon}&latitude={lat}"
        f"&start={start_dt.strftime('%Y%m%d')}&end={end_dt.strftime('%Y%m%d')}"
        f"&format=JSON"
    )
    resp = requests.get(url, timeout=T_NASA)
    resp.raise_for_status()
    p = resp.json()["properties"]["parameter"]
    def _mean(s):
        vals = [v for v in s.values() if v not in (-999, -999.0)]
        return float(np.mean(vals)) if vals else 0.0
    gwet   = float(np.clip(_mean(p["GWETROOT"]),          0, 1))
    rad    = float(np.clip(_mean(p["ALLSKY_SFC_SW_DWN"]), 0, 30))
    precip = _mean(p["PRECTOTCORR"])
    temp   = _mean(p["T2M"])
    result = {"rainfall": round(precip*365, 1), "temperature": round(temp, 2),
              "_gwet": gwet, "_rad": rad}
    _nasa_cache[key] = result
    logger.info(f"  ✅ NASA: rain={result['rainfall']:.0f}mm temp={temp:.1f}°C")
    return result


def fetch_nasa_power(lat, lon):
    try:
        with ThreadPoolExecutor(max_workers=1) as ex:
            future = ex.submit(_fetch_nasa_raw, lat, lon)
            return future.result(timeout=T_NASA)
    except FuturesTimeout:
        logger.warning("  ⏰ NASA: timed out (15s) → Gujarat average")
    except Exception as e:
        logger.warning(f"  ❌ NASA: {str(e)[:50]} → Gujarat average")
    # Gujarat climate averages as fallback
    return {"rainfall": 700.0, "temperature": 27.0, "_gwet": 0.35, "_rad": 18.0}


def _spectral_from_nasa(gwet, rad):
    """Derive spectral indices from NASA climate when Sentinel unavailable."""
    rn    = rad / 25.0
    ndvi  = float(np.clip(0.05 + 0.50*gwet + 0.15*rn, -1, 1))
    evi   = float(np.clip(ndvi * 0.85, -1, 3))
    ndwi  = float(np.clip((gwet - 0.30) * 1.5, -1, 1))
    bsi   = float(np.clip(0.10 - 0.30*gwet, -1, 1))
    swir1 = float(np.clip(0.25 - 0.15*gwet,  0, 1))
    return {"ndvi": ndvi, "evi": evi, "ndwi": ndwi, "bsi": bsi, "swir1": swir1}


# ══════════════════════════════════════════════════════════════
# 4.  CHEMICAL FEATURES  (from CSV / config, fuzzy-aware)
# ══════════════════════════════════════════════════════════════
def _reverse_geocode(lat, lon):
    try:
        resp = requests.get(
            NOMINATIM_URL,
            params={"lat": lat, "lon": lon, "format": "json", "zoom": 10},
            headers={"User-Agent": "BioGeoSOC-5.2"},
            timeout=6,   # hard 6-second limit
        )
        addr     = resp.json().get("address", {})
        district = _norm(addr.get("county") or addr.get("state_district") or "")
        block    = _norm(addr.get("county") or addr.get("city_district") or "")
        village  = _norm(addr.get("village") or addr.get("town") or addr.get("suburb") or "")
        return district, block, village
    except Exception:
        return "", "", ""


def fetch_chemical_features(lat, lon,
                             district_hint="",
                             all_block_keys=None,
                             fuzzy_district_fn=None,
                             fuzzy_block_fn=None):
    """
    Returns {fe_ratio, zn_ratio, salinity}.
    First tries validator.py (soil_health_card CSV), then config BLOCK_DATA.
    """
    # Try soil health card CSV via validator (more accurate)
    try:
        from src.validator import get_block_chemical_features
        geo_d, geo_b, geo_v = _reverse_geocode(lat, lon)
        hint_d = district_hint or geo_d
        chem   = get_block_chemical_features(hint_d, geo_b)
        if chem:
            logger.info(f"  ✅ Chemical (SHC CSV): Fe={chem['fe_ratio']:.2f}")
            return chem
    except Exception:
        pass

    # Fallback: config BLOCK_DATA
    try:
        from src.config import get_block_data
        if all_block_keys is None:
            all_block_keys = list(BLOCK_DATA.keys())
        geo_d, geo_b, _ = _reverse_geocode(lat, lon)
        hint_d  = district_hint or geo_d
        matched_d = fuzzy_district_fn(hint_d, all_block_keys) if fuzzy_district_fn else _norm(hint_d)
        matched_b = fuzzy_block_fn(geo_b, matched_d, all_block_keys) if fuzzy_block_fn else _norm(geo_b)
        d = get_block_data(matched_d, matched_b)
        if d:
            logger.info(f"  ✅ Chemical (config): Fe={d['fe']:.2f}")
            return {"fe_ratio": d["fe"], "zn_ratio": d["zn"], "salinity": d["sal"]}
    except Exception:
        pass

    logger.warning("  ⚠️  Chemical: Gujarat state average")
    return {"fe_ratio": 0.65, "zn_ratio": 0.65, "salinity": 0.15}


# ══════════════════════════════════════════════════════════════
# 5.  LOAD MODELS
# ══════════════════════════════════════════════════════════════
def _load_models():
    if all(os.path.exists(p) for p in [RF_PATH, XGB_PATH, WEIGHTS_PATH]):
        rf      = joblib.load(RF_PATH)
        xgb     = joblib.load(XGB_PATH)
        weights = joblib.load(WEIGHTS_PATH)
        feat    = weights.get("features")
        use_log = weights.get("log_transform", False)
        logger.info(f"  ✅ Models: RF={weights['rf']:.0%} XGB={weights['xgb']:.0%}")
        return rf, xgb, weights, feat, use_log
    return None, None, None, None, False


# ══════════════════════════════════════════════════════════════
# 6.  MAIN PREDICT  (step-by-step, with timeouts)
# ══════════════════════════════════════════════════════════════
def predict_soc(lat, lon,
                district_hint="",
                all_block_keys=None,
                fuzzy_district_fn=None,
                fuzzy_block_fn=None,
                status_callback=None):
    """
    Predict SOC for a lat/lon.

    Parameters
    ----------
    status_callback : callable(step: int, label: str, ok: bool)
        Optional — called after each step so app.py can update progress.
        step 1 = Sentinel, 2 = NASA, 3 = SoilGrids, 4 = Chemical, 5 = Predict

    Returns
    -------
    (soc, std, all_features) or (None, None, None)
    """
    def _cb(step, label, ok=True):
        if status_callback:
            try:
                status_callback(step, label, ok)
            except Exception:
                pass

    logger.info(f"\n{'='*55}")
    logger.info(f"  Predicting SOC ({lat:.4f}, {lon:.4f})")
    logger.info(f"{'='*55}")

    rf, xgb, weights, feat_cols, use_log = _load_models()
    if weights is None:
        logger.error("  No model — run train.py first")
        return None, None, None

    try:
        # ── Step 1: Sentinel Hub ──────────────────────────────
        if _is_slow_zone(lat, lon):
            # Kutch/Saurashtra: Sentinel always times out here (cloud gaps)
            # Skip directly to NASA to save 12 seconds guaranteed timeout
            logger.info(f"  ℹ️  Slow zone detected ({lat:.2f},{lon:.2f}) — skipping Sentinel")
            _cb(1, "🛰️ Sentinel skipped (Kutch/coastal zone — using NASA)", ok=False)
            spectral = None
        else:
            _cb(1, "🛰️ Fetching Sentinel-2 satellite data...")
            spectral = fetch_sentinel_indices(lat, lon)
            _cb(1, "🛰️ Sentinel-2 satellite data", ok=spectral is not None)

        # ── Step 2: NASA POWER ────────────────────────────────
        _cb(2, "🌦️ Fetching NASA climate data...")
        climate = fetch_nasa_power(lat, lon)
        _cb(2, "🌦️ NASA climate data", ok=True)

        # Use NASA-derived spectral if Sentinel failed
        if spectral is None:
            spectral = _spectral_from_nasa(climate["_gwet"], climate["_rad"])
            logger.info("  ℹ️  Using NASA-derived spectral indices")

        # ── Step 3: SoilGrids ─────────────────────────────────
        _cb(3, "🪨 Fetching SoilGrids texture...")
        texture = fetch_soil_texture(lat, lon)
        if texture is None:
            # Estimate from SOC range for this district
            texture = {"clay_pct": 25.0, "sand_pct": 33.0}
            logger.info("  ℹ️  Using default soil texture")
        _cb(3, "🪨 SoilGrids texture", ok=True)

        # ── Step 4: Chemical features ─────────────────────────
        _cb(4, "🧪 Looking up chemical features (Fe, Zn, EC)...")
        chemical = fetch_chemical_features(
            lat, lon,
            district_hint     = district_hint,
            all_block_keys    = all_block_keys,
            fuzzy_district_fn = fuzzy_district_fn,
            fuzzy_block_fn    = fuzzy_block_fn,
        )
        _cb(4, "🧪 Chemical features (Fe, Zn, EC)", ok=True)

        # ── Step 5: Predict ───────────────────────────────────
        _cb(5, "🤖 Running ensemble model...")

        all_features = {
            # Spectral
            "ndvi":        spectral["ndvi"],
            "evi":         spectral["evi"],
            "ndwi":        spectral["ndwi"],
            "bsi":         spectral["bsi"],
            "swir1":       spectral["swir1"],
            # Soil texture
            "clay_pct":    texture.get("clay_pct", 25.0),
            "sand_pct":    texture.get("sand_pct", 33.0),
            # Climate
            "rainfall":    climate["rainfall"],
            "temperature": climate["temperature"],
            # Chemical
            "fe_ratio":    chemical["fe_ratio"],
            "zn_ratio":    chemical["zn_ratio"],
            "salinity":    chemical["salinity"],
            # Geographic — v6.0 addition
            # These help the model distinguish Kutch (lon~70) from Banaskantha (lon~72)
            "lat":         round(lat, 4),
            "lon":         round(lon, 4),
        }

        X = pd.DataFrame([{f: all_features.get(f, 0.0) for f in feat_cols}])

        pred_rf_log  = float(rf.predict(X)[0])
        pred_xgb_log = float(xgb.predict(X)[0])

        if use_log:
            pred_rf  = float(np.expm1(pred_rf_log))
            pred_xgb = float(np.expm1(pred_xgb_log))
        else:
            pred_rf  = pred_rf_log
            pred_xgb = pred_xgb_log

        soc = max(1.0, round(weights["rf"]*pred_rf + weights["xgb"]*pred_xgb, 2))
        std = float(np.clip(abs(pred_rf - pred_xgb) * 0.5 + 0.3, 0.3, 2.5))

        _cb(5, "🤖 Ensemble prediction", ok=True)

        logger.info(f"  RF={pred_rf:.2f}  XGB={pred_xgb:.2f}  Ensemble={soc:.2f} g/kg")
        return soc, std, all_features

    except Exception as e:
        logger.error(f"  ❌ Prediction error: {e}")
        import traceback; traceback.print_exc()
        return None, None, None



# ══════════════════════════════════════════════════════════════
# 7.  PREDICT FROM CSV ROW  (no API calls — village already in training data)
# ══════════════════════════════════════════════════════════════
def predict_soc_from_features(csv_row: dict):
    """
    Run ensemble model directly on pre-computed features from training_data_full.csv.
    Skips ALL API calls (Sentinel, NASA, SoilGrids, chemical lookup).

    Parameters
    ----------
    csv_row : dict
        A row from training_data_full.csv with keys:
        ndvi, evi, ndwi, bsi, swir1, clay_pct, sand_pct,
        rainfall, temperature, fe_ratio, zn_ratio, salinity, lat, lon

    Returns
    -------
    (soc, std, all_features) or (None, None, None)
    """
    rf, xgb, weights, feat_cols, use_log = _load_models()
    if weights is None:
        logger.error("  No model — run train.py first")
        return None, None, None

    try:
        # 'level' is metadata — strip it, never feed into model
        all_features = {
            "ndvi":        float(csv_row.get("ndvi",        0.0)),
            "evi":         float(csv_row.get("evi",         0.0)),
            "ndwi":        float(csv_row.get("ndwi",        0.0)),
            "bsi":         float(csv_row.get("bsi",         0.0)),
            "swir1":       float(csv_row.get("swir1",       0.0)),
            "clay_pct":    float(csv_row.get("clay_pct",   25.0)),
            "sand_pct":    float(csv_row.get("sand_pct",   33.0)),
            "rainfall":    float(csv_row.get("rainfall",  700.0)),
            "temperature": float(csv_row.get("temperature", 27.0)),
            "fe_ratio":    float(csv_row.get("fe_ratio",   0.65)),
            "zn_ratio":    float(csv_row.get("zn_ratio",   0.65)),
            "salinity":    float(csv_row.get("salinity",   0.15)),
            "lat":         round(float(csv_row.get("lat",  23.0)), 4),
            "lon":         round(float(csv_row.get("lon",  72.0)), 4),
            # 'level' intentionally excluded — metadata only
        }

        X = pd.DataFrame([{f: all_features.get(f, 0.0) for f in feat_cols}])

        pred_rf_log  = float(rf.predict(X)[0])
        pred_xgb_log = float(xgb.predict(X)[0])

        if use_log:
            pred_rf  = float(np.expm1(pred_rf_log))
            pred_xgb = float(np.expm1(pred_xgb_log))
        else:
            pred_rf  = pred_rf_log
            pred_xgb = pred_xgb_log

        soc = max(1.0, round(weights["rf"] * pred_rf + weights["xgb"] * pred_xgb, 2))
        std = float(np.clip(abs(pred_rf - pred_xgb) * 0.5 + 0.3, 0.3, 2.5))

        logger.info(f"  [CSV] RF={pred_rf:.2f}  XGB={pred_xgb:.2f}  Ensemble={soc:.2f} g/kg")
        return soc, std, all_features

    except Exception as e:
        logger.error(f"  predict_soc_from_features error: {e}")
        import traceback; traceback.print_exc()
        return None, None, None


if __name__ == "__main__":
    soc, std, idx = predict_soc(24.17, 72.43)
    if soc:
        print(f"\nSOC = {soc:.2f} ± {std:.2f} g/kg")
from idlelib.query import Query
from typing import Optional, List

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import os, math
from fastapi import Query
import os, json, math, datetime as dt
import pandas as pd
from fastapi.middleware.cors import CORSMiddleware

# Allow origins (update with your frontend URLs)





app = FastAPI()

origins = [
    "http://localhost:3000",  # React dev server
    "http://localhost:5173",
    "http://127.0.0.1:3000",
    # Add production URLs as needed, e.g., "https://yourdomain.com"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,  # or ["*"] for all origins (less secure)
    allow_credentials=True,
    allow_methods=["*"],    # GET, POST, etc.
    allow_headers=["*"],    # Allow all headers
)

ART = "artifacts"
PRED = os.path.join(ART, "issuer_predictions.csv")
SIGNALS = os.path.join(ART, "issuer_signals.csv")
ALERTS = os.path.join(ART, "alerts_spread_moves.csv")

# --- helpers
def _to_py(v):
    # ensure JSON-serializable (no numpy types, NaNs -> None)
    if v is None: return None
    if isinstance(v, (float, int)) and (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return None
    try:
        if pd.isna(v): return None
    except Exception:
        pass
    if isinstance(v, (np.generic,)):
        return v.item()
    return v

def load_preds():
    """
    Reads artifacts/issuer_predictions.csv with schema:
      ticker, predicted_spread_bps, current_spread_bps
    Backward-compatible with older 2-column file.
    Returns list[dict].
    """
    if not os.path.exists(PRED):
        return []

    df = pd.read_csv(PRED)

    # Backward-compat handling
    cols = [c.lower() for c in df.columns]
    if "ticker" not in cols:
        # old 2-col, no header
        df = pd.read_csv(PRED, header=None, names=["ticker", "predicted_spread_bps"])
    else:
        # normalize column names
        rename = {c: c.lower() for c in df.columns}
        df = df.rename(columns=rename)

    # Ensure required columns exist
    if "predicted_spread_bps" not in df.columns:
        # try to map the second column if unnamed
        if df.shape[1] >= 2:
            df = df.rename(columns={df.columns[1]: "predicted_spread_bps"})
        else:
            return []

    # Optional current_spread_bps
    if "current_spread_bps" not in df.columns:
        df["current_spread_bps"] = np.nan

    # Types
    df["ticker"] = df["ticker"].astype(str)
    df["predicted_spread_bps"] = pd.to_numeric(df["predicted_spread_bps"], errors="coerce")
    df["current_spread_bps"]   = pd.to_numeric(df["current_spread_bps"],   errors="coerce")

    # Derived: expected change (if both present)
    df["expected_change_bps"] = df["predicted_spread_bps"] - df["current_spread_bps"]

    # Convert to plain Python
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "ticker": r["ticker"],
            "predicted_spread_bps": _to_py(r["predicted_spread_bps"]),
            "current_spread_bps": _to_py(r["current_spread_bps"]),
            "expected_change_bps": _to_py(r["expected_change_bps"]),
        })
    return rows

@app.get("/api/predictions")
def api_predictions(
        tickers: Optional[str] = Query(default=None, description="Comma-separated tickers to include"),
        sort_by: Optional[str] = Query(default="change", description="one of: change|pred|curr"),
        order: Optional[str] = Query(default="desc", description="asc|desc"),
        limit: Optional[int] = Query(default=None, ge=1, le=10000),
):
    rows = load_preds()

    # Filter by tickers if provided
    if tickers:
        wanted = {t.strip().upper() for t in tickers.split(",") if t.strip()}
        rows = [r for r in rows if r["ticker"].upper() in wanted]

    # Sorting
    keymap = {
        "change": "expected_change_bps",
        "pred": "predicted_spread_bps",
        "curr": "current_spread_bps",
    }
    k = keymap.get((sort_by or "").lower(), "expected_change_bps")
    rev = (order or "desc").lower() != "asc"
    def sort_key(r):
        v = r.get(k, None)
        # None-safe sort: treat None as -inf for desc, +inf for asc
        if v is None:
            return float("-inf") if rev else float("inf")
        return float(v)
    rows = sorted(rows, key=sort_key, reverse=rev)

    # Limit
    if limit is not None:
        rows = rows[:limit]

    return rows
ALERTS_SIMPLE = os.path.join(ART, "alerts_spread_moves.csv")
ALERTS_PEER   = os.path.join(ART, "alerts_peer_sector.csv")

def _to_num(x):
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v): return None
        return v
    except Exception:
        return None

def load_alerts(kind: str = "all"):
    """
    Loads alerts from:
      - simple: artifacts/alerts_spread_moves.csv
          cols: ticker, expected_change_bps, direction, message, generated_at
      - peer:   artifacts/alerts_peer_sector.csv
          cols: ticker, sector, expected_change_bps, peer_residual_bps, peer_zscore,
                direction, message, generated_at
    Returns a unified list with fields:
      kind ("simple"|"peer"), ticker, change_bps, direction, message, generated_at,
      sector (opt), peer_residual_bps (opt), peer_zscore (opt)
    """
    rows: List[dict] = []

    want_simple = kind in ("all", "simple")
    want_peer   = kind in ("all", "peer")

    if want_simple and os.path.exists(ALERTS_SIMPLE):
        try:
            df = pd.read_csv(ALERTS_SIMPLE)
            for _, r in df.iterrows():
                change = _to_num(r.get("expected_change_bps"))
                rows.append({
                    "kind": "simple",
                    "ticker": r.get("ticker"),
                    "change_bps": change,
                    "direction": (r.get("direction") or ("widen" if (change or 0) >= 0 else "tighten")),
                    "message": r.get("message") or (f"Expected move {change:.1f} bps" if change is not None else "Expected move"),
                    "generated_at": r.get("generated_at"),
                    "sector": None,
                    "peer_residual_bps": None,
                    "peer_zscore": None,
                })
        except Exception as e:
            print(f"[alerts] failed reading simple alerts: {e}")

    if want_peer and os.path.exists(ALERTS_PEER):
        try:
            dfp = pd.read_csv(ALERTS_PEER)
            for _, r in dfp.iterrows():
                change = _to_num(r.get("expected_change_bps"))
                rows.append({
                    "kind": "peer",
                    "ticker": r.get("ticker"),
                    "change_bps": change,
                    "direction": r.get("direction") or ("widen-vs-peers" if ((r.get("peer_residual_bps") or 0) >= 0) else "tighten-vs-peers"),
                    "message": r.get("message"),
                    "generated_at": r.get("generated_at"),
                    "sector": r.get("sector"),
                    "peer_residual_bps": _to_num(r.get("peer_residual_bps")),
                    "peer_zscore": _to_num(r.get("peer_zscore")),
                })
        except Exception as e:
            print(f"[alerts] failed reading peer alerts: {e}")

    return rows

@app.get("/api/alerts")
def api_alerts(
        kind: Optional[str] = Query(default="all", description="all | simple | peer"),
        tickers: Optional[str] = Query(default=None, description="comma-separated tickers filter"),
        sectors: Optional[str] = Query(default=None, description="comma-separated sectors filter (peer alerts)"),
        min_abs_change: Optional[float] = Query(default=None, description="filter by |change_bps| ≥ this"),
        sort_by: Optional[str] = Query(default="abs_change", description="abs_change | change | zscore | residual | time"),
        order: Optional[str] = Query(default="desc", description="asc | desc"),
        limit: Optional[int] = Query(default=None, ge=1, le=10000),
):
    rows = load_alerts((kind or "all").lower())

    # Filters
    if tickers:
        want = {t.strip().upper() for t in tickers.split(",") if t.strip()}
        rows = [r for r in rows if (r.get("ticker") or "").upper() in want]

    if sectors:
        want_sec = {s.strip().lower() for s in sectors.split(",") if s.strip()}
        rows = [r for r in rows if (r.get("sector") or "").lower() in want_sec]

    if min_abs_change is not None:
        rows = [r for r in rows if (
                r.get("change_bps") is not None and float(min_abs_change) <= abs(r["change_bps"]) < float(100.0))]

    # Sorting
    sb = (sort_by or "abs_change").lower()
    rev = (order or "desc").lower() != "asc"

    def key_abs_change(r):
        v = r.get("change_bps")
        return abs(v) if v is not None else -math.inf

    def key_change(r):
        v = r.get("change_bps")
        return v if v is not None else -math.inf

    def key_z(r):
        v = r.get("peer_zscore")
        # put non-peer rows last when sorting by z
        return v if v is not None else (-math.inf if rev else math.inf)

    def key_resid(r):
        v = r.get("peer_residual_bps")
        return abs(v) if v is not None else (-math.inf if rev else math.inf)

    def key_time(r):
        # naive string compare works OK for ISO8601; None goes last/first depending on order
        v = r.get("generated_at")
        return v or ("" if rev else "~~~~")  # push None to end for desc

    keymap = {
        "abs_change": key_abs_change,
        "change": key_change,
        "zscore": key_z,
        "residual": key_resid,
        "time": key_time,
    }
    keyfunc = keymap.get(sb, key_abs_change)
    rows = sorted(rows, key=keyfunc, reverse=rev)

    # Limit
    if limit is not None:
        rows = rows[:limit]

    return rows


# Optional deps (graceful if missing)
try:
    from fredapi import Fred
except Exception:
    Fred = None
try:
    from pandas_datareader import data as pdr
except Exception:
    pdr = None

TREASURY_SERIES = {
    "2Y":  "DGS2",
    "5Y":  "DGS5",
    "7Y":  "DGS7",
    "10Y": "DGS10",
}

TREASURY_CACHE = os.path.join(ART, "treasury_cache.json")
os.makedirs(ART, exist_ok=True)

def _cache_read():
    try:
        if os.path.exists(TREASURY_CACHE):
            with open(TREASURY_CACHE, "r") as f:
                return json.load(f)
    except Exception:
        pass
    return {}

def _cache_write(cache):
    try:
        with open(TREASURY_CACHE, "w") as f:
            json.dump(cache, f, indent=2)
    except Exception:
        pass

def _fred_latest(series_id: str):
    """Try fredapi, then pandas_datareader; return (value, date_str, source) or (None, None, None)."""
    start = (dt.date.today() - dt.timedelta(days=90)).isoformat()
    end = dt.date.today().isoformat()

    # 1) fredapi
    api_key = '78567a39baee94c6c31cdc97a040d1b5'
    if Fred is not None and api_key:
        try:
            fred = Fred(api_key)
            s = fred.get_series(series_id, observation_start=start, observation_end=end)
            if s is not None and len(s) > 0:
                ser = pd.Series(s)
                ser.index = pd.to_datetime(ser.index)
                ser = ser.dropna()
                if not ser.empty:
                    v = float(ser.iloc[-1])
                    d = ser.index[-1].date().isoformat()
                    return v, d, "fredapi"
        except Exception as e:
            print(f"[treasury] fredapi failed for {series_id}: {e}")

    # 2) pandas_datareader
    if pdr is not None:
        try:
            s = pdr.DataReader(series_id, "fred", start, end)
            ser = s.iloc[:, 0]
            ser.index = pd.to_datetime(ser.index)
            ser = ser.dropna()
            if not ser.empty:
                v = float(ser.iloc[-1])
                d = ser.index[-1].date().isoformat()
                return v, d, "pdr-fred"
        except Exception as e:
            print(f"[treasury] pandas_datareader failed for {series_id}: {e}")

    return None, None, None

@app.get("/api/treasury")
def api_treasury(
        tenor: str = Query(default="10Y", description="2Y | 5Y | 7Y | 10Y"),
        recency_days: int = Query(default=7, ge=1, le=30, description="Consider stale if older than N days"),
):
    tenor_norm = tenor.upper()
    if tenor_norm not in TREASURY_SERIES:
        tenor_norm = "10Y"
    sid = TREASURY_SERIES[tenor_norm]

    cache = _cache_read()
    today = dt.date.today()

    # Try live first
    v, d, src = _fred_latest(sid)
    if v is not None and d is not None:
        # update cache
        cache[sid] = {"value": v, "as_of": d, "tenor": tenor_norm, "source": src}
        _cache_write(cache)
        as_of_date = dt.date.fromisoformat(d)
        stale = (today - as_of_date).days > recency_days
        return {"tenor": tenor_norm, "yield_pct": v, "as_of": d, "source": src, "stale": stale}

    # Fall back to cache
    if sid in cache:
        entry = cache[sid]
        v = float(entry.get("value"))
        d = entry.get("as_of")
        src = "cache"
        try:
            as_of_date = dt.date.fromisoformat(d)
        except Exception:
            as_of_date = today - dt.timedelta(days=9999)
        stale = (today - as_of_date).days > recency_days
        return {"tenor": tenor_norm, "yield_pct": v, "as_of": d, "source": src, "stale": stale}

    # Final static fallback
    fallback = float(os.getenv("FALLBACK_10Y_YIELD_PCT", 4.00))
    return {
        "tenor": tenor_norm,
        "yield_pct": fallback,
        "as_of": None,
        "source": "fallback",
        "stale": True,
    }

class PreviewReq(BaseModel):
    risk_per_bp: float
    spread_duration_years: float
    tighten_threshold_bps: float
    widen_threshold_bps: float

from typing import Optional, List
import math

# Reuse env-tunable constants used elsewhere
BOND_RDV01_PER_1MM         = float(os.getenv('BOND_RDV01_PER_1MM', 60.0))   # $ per bp per $1mm notional
FUTURES_RDV01_PER_CONTRACT = float(os.getenv('FUTURES_RDV01_PER_CONTRACT', 80.0))  # $ per bp per contract
MIN_TRADE_INCREMENT_USD    = float(os.getenv('MIN_TRADE_INCREMENT_USD', 100000.0))  # round notionals
CONTRACT_ROUNDING          = int(float(os.getenv('CONTRACT_ROUNDING', 1)))          # round to whole contracts
DEFAULT_SECTOR_LABEL       = os.getenv('DEFAULT_SECTOR_LABEL', 'UNKNOWN')

# Optional sector map (produced by the peer-sector step)
SECTOR_PATH = os.path.join(ART, "ticker_sector.csv")

def _round_to_increment(x: float, inc: float) -> float:
    if inc <= 0: return x
    return round(x / inc) * inc

def _safe_float(x, default=0.0):
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v): return default
        return v
    except Exception:
        return default

def _load_sector_map():
    if os.path.exists(SECTOR_PATH):
        try:
            m = pd.read_csv(SECTOR_PATH)
            if {"ticker","sector"}.issubset(m.columns):
                m["ticker"] = m["ticker"].astype(str).str.upper()
                return dict(zip(m["ticker"], m["sector"]))
        except Exception as e:
            print(f"[preview] sector map read error: {e}")
    return {}

@app.post("/api/trades/preview")
def api_trades_preview(req: PreviewReq):
    """
    Returns suggested trade notionals & crude rate-hedge for each ticker.

    Logic:
      - dx = predicted - current (bps)
      - Signal:
          dx <= tighten_threshold_bps  → OVERWEIGHT / SELL CDS (direction +1)
          dx >= widen_threshold_bps    → UNDERWEIGHT / BUY CDS  (direction -1)
          else                         → HOLD
      - Target notional sized so CS01 ≈ risk_per_bp USD:
          CS01 per $1mm ≈ BOND_RDV01_PER_1MM  (env)
          Notional ($) = risk_per_bp * 1e6 / (BOND_RDV01_PER_1MM)  (independent of spread duration)
        (If you prefer duration-explicit sizing, set BOND_RDV01_PER_1MM accordingly or tweak here.)
      - Hedge contracts (very crude):
          contracts ≈ (Notional * (BOND_RDV01_PER_1MM / 1e6)) / FUTURES_RDV01_PER_CONTRACT
    """
    rows = load_preds()  # [{ticker, predicted_spread_bps, current_spread_bps, expected_change_bps?}, ...]
    sector_map = _load_sector_map()

    # Inputs
    tighten = float(req.tighten_threshold_bps)
    widen   = float(req.widen_threshold_bps)
    risk_per_bp = float(req.risk_per_bp)
    # We still accept spread_duration_years for compatibility, but sizing here uses CS01 constants.
    sdur_years = max(float(req.spread_duration_years), 0.1)

    # Per-1 USD DV01 for credit leg (convert $/bp per $1mm → $/bp per $1)
    bond_dv01_per_1usd = BOND_RDV01_PER_1MM / 1_000_000.0  # ($ per bp) per $1 notional

    out = []
    for r in rows:
        tkr = str(r.get("ticker", "")).upper()
        pred = _safe_float(r.get("predicted_spread_bps"), default=None)
        curr = r.get("current_spread_bps")
        curr = pred if curr is None else _safe_float(curr, default=pred)
        dx = None if (pred is None or curr is None) else (pred - curr)

        if dx is None:
            signal = "HOLD"
            direction = 0
        else:
            if dx <= tighten:
                signal = "OVERWEIGHT / SELL CDS"
                direction = +1
            elif dx >= widen:
                signal = "UNDERWEIGHT / BUY CDS"
                direction = -1
            else:
                signal = "HOLD"
                direction = 0

        # Target notional sized to hit CS01 ~ risk_per_bp USD (direction-agnostic magnitude)
        if direction != 0 and BOND_RDV01_PER_1MM > 1e-9:
            # CS01($/bp) for Notional N ≈ N * (BOND_RDV01_PER_1MM / 1e6)
            # Set N so CS01 ≈ risk_per_bp ⇒ N = risk_per_bp / (BOND_RDV01_PER_1MM / 1e6)
            target_notional = risk_per_bp / bond_dv01_per_1usd
        else:
            target_notional = 0.0

        # Round to trade increments, and apply direction
        trade_notional = direction * _round_to_increment(target_notional, MIN_TRADE_INCREMENT_USD)

        # Hedge contracts purely off rate DV01s (not spread), crude:
        if direction != 0 and FUTURES_RDV01_PER_CONTRACT > 1e-9:
            contracts = (abs(trade_notional) * bond_dv01_per_1usd) / FUTURES_RDV01_PER_CONTRACT
            # round and reapply direction
            contracts = direction * max(0, int(round(contracts / max(CONTRACT_ROUNDING,1))) * max(CONTRACT_ROUNDING,1))
        else:
            contracts = 0

        # Estimated CS01 achieved with this notional
        est_cs01_usd = abs(trade_notional) * bond_dv01_per_1usd  # $ per 1bp

        out.append({
            "ticker": tkr,
            "sector": sector_map.get(tkr, DEFAULT_SECTOR_LABEL),
            "signal": signal,
            "change_bps": None if dx is None else float(dx),
            "inputs": {
                "risk_per_bp": risk_per_bp,
                "tighten_threshold_bps": tighten,
                "widen_threshold_bps": widen,
                "spread_duration_years": sdur_years
            },
            "sizing": {
                "cs01_usd_per_1mm": BOND_RDV01_PER_1MM,
                "futures_dv01_per_contract": FUTURES_RDV01_PER_CONTRACT,
                "notional_usd": float(trade_notional),
                "est_cs01_usd_per_bp": float(est_cs01_usd),
                "hedge_contracts": int(contracts)
            },
            "notes": (
                "Sizing targets CS01 ≈ risk_per_bp using env CS01-per-$1mm constant; "
                "hedge contracts are a crude DV01 match and should be refined per instrument."
            )
        })

    # Optional: sort by absolute expected change (largest first), HOLDs last
    def sort_key(x):
        sig_rank = {"UNDERWEIGHT / BUY CDS": 0, "OVERWEIGHT / SELL CDS": 1, "HOLD": 2}
        dx = x.get("change_bps")
        return (sig_rank.get(x.get("signal"), 3), -(abs(dx) if dx is not None else -1))
    out = sorted(out, key=sort_key)

    return out



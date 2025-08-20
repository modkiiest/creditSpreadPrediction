import os
import warnings
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
import requests
from pandas._libs.tslibs.offsets import MonthEnd
from sklearn.feature_selection import mutual_info_regression

try:
    import yfinance as yf
except Exception:
    yf = None
try:
    from pandas_datareader import data as pdr
except Exception:
    pdr = None
try:
    from fredapi import Fred
except Exception:
    Fred = None

def extract_diebold_li_factors(yields: np.ndarray, maturities: List[float]) -> Tuple[float, float, float]:
    y = np.asarray(yields, dtype=float).reshape(-1)
    tau = np.asarray(maturities, dtype=float).reshape(-1)
    if len(y) != len(tau):
        raise ValueError("Length of yields must match length of maturities")
    lam = 0.0609
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        f1 = np.ones_like(tau)
        f2 = (1 - np.exp(-lam * tau)) / (lam * tau)
        f3 = f2 - np.exp(-lam * tau)
    X = np.column_stack([f1, f2, f3])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(beta[0]), float(beta[1]), float(beta[2])

def compute_yield_curve_factors(df: pd.DataFrame,
                                riskless_cols: List[str],
                                credit_cols: Optional[List[str]] = None,
                                maturities_map: Optional[Dict[str, float]] = None) -> pd.DataFrame:
    df = df.copy()
    maturities_map = maturities_map or {"DGS2":2.0,"DGS5":5.0,"DGS7":7.0,"DGS10":10.0}

    have_riskless = all(col in df.columns for col in riskless_cols)
    if have_riskless:
        use_cols = [c for c in riskless_cols if np.isfinite(maturities_map.get(c, np.nan))]
        def row_to_rf(row):
            vals = row[use_cols].values.astype(float)
            L,S,C = extract_diebold_li_factors(vals, [maturities_map[c] for c in use_cols])
            return pd.Series({"riskless_level":L, "riskless_slope":S, "riskless_curvature":C})
        rf_fac = df.apply(row_to_rf, axis=1)
        df = pd.concat([df, rf_fac], axis=1)
    else:
        df["riskless_level"]=0.0; df["riskless_slope"]=0.0; df["riskless_curvature"]=0.0

    if credit_cols and all(col in df.columns for col in credit_cols) and len(credit_cols) >= 2:
        c_mats = []
        for i, c in enumerate(credit_cols):
            import re
            found = re.findall(r"(\d+)", c)
            c_mats.append(float(found[0]) if found else [2.0,5.0,7.0,10.0][min(i,3)])
        def row_to_cf(row):
            vals = row[credit_cols].values.astype(float)
            L,S,C = extract_diebold_li_factors(vals, c_mats)
            return pd.Series({"credit_level":L, "credit_slope":S, "credit_curvature":C})
        cf_fac = df.apply(row_to_cf, axis=1)
        df = pd.concat([df, cf_fac], axis=1)
    else:
        df["credit_level"] = df[credit_cols[0]] if credit_cols and credit_cols[0] in df.columns else 0.0
        df["credit_slope"] = 0.0
        df["credit_curvature"] = 0.0

    return df

def fred_fetch(series_id: str, start: str, end: str, prefer_fredapi: bool = False) -> pd.Series:
    api_key = '78567a39baee94c6c31cdc97a040d1b5'
    if prefer_fredapi and Fred is not None and api_key:
        try:
            fred = Fred(api_key)
            s = fred.get_series(series_id, observation_start=start, observation_end=end)
            series = pd.Series(s)
            series.index = pd.to_datetime(series.index)
            return series
        except Exception as e:
            warnings.warn(f"fredapi failed for {series_id}: {e}")
    if pdr is not None:
        try:
            s = pdr.DataReader(series_id, "fred", start, end)
            series = s.iloc[:, 0]
            series.index = pd.to_datetime(series.index)
            return series
        except Exception as e:
            warnings.warn(f"pandas_datareader failed for {series_id}: {e}")
    return pd.Series(dtype=float)

def fetch_financial_indicators(ticker: str, cache_dir: str = "cache_financials") -> pd.Series:
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, f"{ticker}_financials.json")
    if os.path.exists(cache_file):
        try:
            return pd.read_json(cache_file, typ="series")
        except Exception:
            pass
    if yf is None:
        return pd.Series()
    try:
        tk = yf.Ticker(ticker)
        fin = {}
        if tk.financials is not None and not tk.financials.empty:
            fin.update(tk.financials.iloc[:, 0].to_dict())
        if tk.balance_sheet is not None and not tk.balance_sheet.empty:
            fin.update(tk.balance_sheet.iloc[:, 0].to_dict())
        if tk.cashflow is not None and not tk.cashflow.empty:
            fin.update(tk.cashflow.iloc[:, 0].to_dict())
        info = tk.info if getattr(tk, "info", None) else {}
        key_ratios = ["forwardPE", "trailingPE", "debtToEquity", "returnOnEquity", "profitMargins"]
        for k in key_ratios:
            if k in info:
                fin[k] = info[k]
        s = pd.Series(fin)
        try:
            s.to_json(cache_file)
        except Exception:
            pass
        return s
    except Exception as e:
        warnings.warn(f"Failed to fetch financials for {ticker}: {e}")
        return pd.Series()

def _normalize_spread_to_bps(df: pd.DataFrame, col: str = "spread") -> pd.DataFrame:
    if col not in df.columns:
        raise ValueError(f"CSV must contain '{col}' column")
    s = pd.to_numeric(df[col], errors="coerce")
    s_clean = s.dropna()
    if s_clean.empty:
        df[col] = s
        return df

    p99 = s_clean.quantile(0.99)
    if p99 < 0.5:
        scale, unit = 10_000.0, "decimal→bps"
    elif p99 < 100:
        scale, unit = 100.0, "percent→bps"
    else:
        scale, unit = 1.0, "bps"

    if scale != 1.0:
        print(f"[unit-fix] Converting '{col}' by ×{scale} ({unit})")
        df[col] = s * scale
    else:
        print(f"[unit-fix] '{col}' appears already in bps")

    absurd = df[col].abs() > 5000
    if absurd.any():
        print(f"[warn] {absurd.sum()} '{col}' values exceed 5000 bps. Check data quality.")
    return df

def select_features_with_forced_factors(X: np.ndarray, y: np.ndarray, top_k: int,
                                        forced_factor_indices: List[int]) -> Tuple[np.ndarray, np.ndarray]:
    mi = mutual_info_regression(X, y, random_state=42)
    all_idx = set(range(X.shape[1]))
    remain_idx = list(all_idx - set(forced_factor_indices))
    remain_sorted = sorted(remain_idx, key=lambda i: mi[i], reverse=True)
    add_k = max(0, top_k - len(forced_factor_indices))
    additional = remain_sorted[:add_k]
    selected = sorted(set(forced_factor_indices).union(additional))
    return np.array(selected, dtype=int), X[:, selected]

def fetch_finnhub_news(symbol: str, from_date: str, to_date: str, api_key: str, query: str = "", retries: int = 2):
    """
    Uses company-news endpoint for ticker-specific news. Returns list of article dicts.
    """
    if not api_key:
        return []
    url = "https://finnhub.io/api/v1/company-news"
    params = {"symbol": symbol, "from": from_date, "to": to_date, "token": api_key}

    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=20)
            # debug
            # print(f"[finnhub] {symbol} {from_date}->{to_date} | {r.status_code} | url:{r.url}")
            if r.status_code != 200:
                # try again on non-200
                continue
            articles = r.json() if hasattr(r, "json") else []
            # if query provided, filter; else return all articles
            if query:
                results = [a for a in articles if query.lower() in (a.get("headline", "") + " " + a.get("summary", "")).lower()]
            else:
                results = articles
            return results
        except Exception:
            continue
    return []

def build_company_monthly_news(tickers: List[str], months: List[pd.Timestamp], query: str, per_month: int, api_key: Optional[str]):
    """
    months should be a list/array of month-start Timestamps (e.g., pd.to_datetime(...).dt.to_period('M').dt.to_timestamp()).
    Returns a dict keyed by (ticker, month_timestamp).
    """
    out = {}
    for t in tickers:
        for m in months:
            if not api_key:
                out[(t, m)] = ""
                continue
            start = m.strftime("%Y-%m-01")
            end = (m + MonthEnd(1)).strftime("%Y-%m-%d")
            arts = fetch_finnhub_news(t, start, end, api_key, query)
            texts = []
            for a in (arts or [])[:per_month]:
                txt = (a.get("headline", "") + "\n" + a.get("summary", "")).strip()
                texts.append(txt)
            out[(t, m)] = "\n".join(texts[:per_month])
    return out

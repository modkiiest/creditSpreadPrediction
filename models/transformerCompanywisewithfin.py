# <your file header unchanged...>

import os
import json
import math
import warnings
import argparse
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from pandas._libs.tslibs.offsets import MonthEnd

from transformerCompanyWise import train_val_test_split_index

# -------------------------------
# Optional external data deps (graceful fallbacks if unavailable)
# -------------------------------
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

# Modeling
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import requests
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

# Text encoders (stubbed if offline)
try:
    from transformers import AutoTokenizer, AutoModel
except Exception:
    AutoTokenizer = AutoModel = None

warnings.simplefilter("once")

# -------------------------------
# Config
# -------------------------------
@dataclass
class Config:
    start: str = "2020-01-01"
    end: str = None
    fred_series: Dict[str, str] = None
    window: int = 12
    horizon: int = 1
    top_k_features: int = 20
    batch_size: int = 64
    num_workers: int = 0
    lr: float = 1e-3
    weight_decay: float = 1e-5
    max_epochs: int = 50
    patience: int = 6
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    pca_components: Optional[int] = None
    text_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    news_query: str = "(corporate bond OR credit spread OR yield spread) AND (market OR default OR rating)"
    news_per_month: int = 50
    max_news_chars: int = 4000
    csv_file: str = "credit_spreads_output_advanced.csv.csv"
    # Feature block toggles
    include_macro_block: bool = True
    include_firm_block: bool = True
    max_spread_bps: float = 1000.0

DEFAULT_FRED_SERIES = {
    "BAA": "BAA",
    "DGS2": "DGS2",
    "DGS5": "DGS5",
    "DGS7": "DGS7",
    "DGS10": "DGS10",
    "T10Y2Y": "T10Y2Y",
    "VIXCLS": "VIXCLS",
    "SP500": "SP500",
    "CPIAUCSL": "CPIAUCSL",
    "PPIACO": "PPIACO",
    "GDPDEF": "GDPDEF",
    "INDPRO": "INDPRO",
    "GDPC1": "GDPC1",
    "M2SL": "M2SL",
    "DTWEXBGS": "DTWEXBGS",
    "UNRATE": "UNRATE",
    "UMCSENT": "UMCSENT",
    "PCE": "PCE",
    "DSPIC96": "DSPIC96",
}

def get_config() -> Config:
    cfg = Config()
    cfg.end = pd.Timestamp.today().strftime("%Y-%m-%d")
    cfg.fred_series = DEFAULT_FRED_SERIES
    cfg.pca_components = min(16, cfg.top_k_features)
    return cfg

# -------------------------------
# Utilities
# -------------------------------
def train_val_test_split_index_by_time(dates: List[pd.Timestamp], train=0.60, val=0.20, test=0.20):

    assert abs(train + val + test - 1.0) < 1e-6
    dates = pd.to_datetime(pd.Series(dates))
    sorted_unique = dates.sort_values().unique()
    n = len(sorted_unique)
    n_tr = int(n * train)
    n_va = int(n * val)
    tr_cut = sorted_unique[n_tr - 1] if n_tr > 0 else sorted_unique[0]
    va_cut = sorted_unique[n_tr + n_va - 1] if (n_tr + n_va) > 0 and (n_tr + n_va - 1) < len(sorted_unique) else sorted_unique[-1]

    tr_idx = [i for i, d in enumerate(dates) if d <= tr_cut]
    va_idx = [i for i, d in enumerate(dates) if (d > tr_cut and d <= va_cut)]
    te_idx = [i for i, d in enumerate(dates) if d > va_cut]
    return np.array(tr_idx, dtype=int), np.array(va_idx, dtype=int), np.array(te_idx, dtype=int)


def compute_metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }

# -------------------------------
# Diebold-Li Factor Extraction (unchanged)
# -------------------------------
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

# -------------------------------
# FRED helper (unchanged)
# -------------------------------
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

# -------------------------------
# Financials & normalization (unchanged)
# -------------------------------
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

# -------------------------------
# Company CSV loader with DL factors (unchanged)
# -------------------------------
def load_company_data_from_csv(csv_file: str, index: pd.DatetimeIndex, max_spread_bps: float=1000.0):
    df = pd.read_csv(csv_file, parse_dates=["date"])
    if "ticker" not in df.columns or "date" not in df.columns:
        raise ValueError("CSV must contain 'ticker' and 'date' columns")
    if "spread" not in df.columns:
        raise ValueError("CSV must contain 'spread' column with credit spread values")
    df = _normalize_spread_to_bps(df, col="spread")
    df = df.set_index("date").sort_index()
    n_before = len(df)
    df = df[df["spread"] <= max_spread_bps].copy()
    n_after = len(df)
    numeric_cols = sorted(df.select_dtypes(include=[np.number]).columns.tolist())

    out = {}
    for ticker, g in df.groupby("ticker"):
        gm = g[numeric_cols].resample("M").mean()
        gm = gm.reindex(index).fillna(method="ffill").fillna(method="bfill")

        riskless_cols = [c for c in ["DGS2","DGS5","DGS7","DGS10"] if c in gm.columns]
        credit_cols = [c for c in g.columns if c.startswith("BAA")]
        gm = compute_yield_curve_factors(gm, riskless_cols=riskless_cols, credit_cols=credit_cols or ["BAA"])

        fin = fetch_financial_indicators(ticker)
        if not fin.empty:
            for col, val in fin.items():
                gm[col] = float(val) if pd.notna(val) else 0.0

        out[ticker] = gm

    return out

# -------------------------------
# Feature Selection (unchanged)
# -------------------------------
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

# -------------------------------
# Minimal text embedder stub (unchanged)
# -------------------------------
class TextEmbedder:
    def __init__(self, model_name: str, device: str):
        self.dim = 384
        self.device = device
        self.model = None
        self.tok = None
        if AutoTokenizer is not None and AutoModel is not None:
            try:
                self.tok = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModel.from_pretrained(model_name).to(device)
                self.dim = int(self.model.config.hidden_size)
            except Exception:
                self.model = None
                self.tok = None

    def encode(self, texts: List[str], max_length: int = 256) -> np.ndarray:
        if self.model is None or self.tok is None:
            return np.zeros((len(texts), self.dim), dtype=np.float32)
        with torch.no_grad():
            outs = []
            for t in texts:
                enc = self.tok(t if isinstance(t, str) else "", return_tensors="pt", truncation=True, max_length=max_length)
                for k in enc:
                    enc[k] = enc[k].to(self.device)
                last = self.model(**enc).last_hidden_state.mean(dim=1).cpu().numpy()
                outs.append(last[0])
            return np.vstack(outs).astype(np.float32)

# -------------------------------
# Finnhub news helpers (FIXED)
# -------------------------------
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

# -------------------------------
# Torch models (unchanged except dropout left as-is)
# -------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        L = x.size(1)
        return x + self.pe[:, :L, :]

class TimeSeriesTransformer(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 128, nhead: int = 4, num_layers: int = 8, dim_feedforward: int = 512, dropout: float = 0.20):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.pos = PositionalEncoding(d_model)
        self.out_dim = d_model

    def forward(self, x):
        x = self.input_proj(x)
        x = self.pos(x)
        z = self.encoder(x)
        return z[:, -1, :]

class FusionRegressorWithIssuer(nn.Module):
    def __init__(self, ts_dim: int, txt_dim: int, n_issuers: int, issuer_emb_dim: int = 32, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.issuer_emb = nn.Embedding(n_issuers, issuer_emb_dim)
        self.net = nn.Sequential(
            nn.Linear(ts_dim + txt_dim + issuer_emb_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, ts_vec, txt_vec, issuer_ids):
        emb = self.issuer_emb(issuer_ids)
        x = torch.cat([ts_vec, txt_vec, emb], dim=1)
        return self.net(x).view(-1)

class MultiCompanySeqDataset(Dataset):
    def __init__(self, X_seq, X_news, co_ids, y, dates, tickers):
        self.X_seq = torch.from_numpy(X_seq).float()
        self.X_news = torch.from_numpy(X_news).float()
        self.co_ids = torch.from_numpy(co_ids).long()
        self.y = torch.from_numpy(y).float()
        self.dates = dates
        self.tickers = tickers

    def __len__(self): return len(self.y)

    def __getitem__(self, idx):
        return self.X_seq[idx], self.X_news[idx], self.co_ids[idx], self.y[idx], torch.tensor(idx, dtype=torch.long)

# -------------------------------
# Main Pipeline with Enhanced Features (MODIFIED)
# -------------------------------
def run_full_pipeline(cfg: Config, winsorize_frac: float = 0.01, use_per_issuer_demean: bool = True):
    # 1) macro features
    print("Fetching macro features from FRED (with safe fallbacks)...")
    frames = []
    for name, sid in cfg.fred_series.items():
        s = fred_fetch(sid, cfg.start, cfg.end)
        if not s.empty:
            frames.append(s.to_frame(name))
    macro_df = pd.concat(frames, axis=1).fillna(method="ffill").fillna(method="bfill") if frames else pd.DataFrame()
    macro_df = macro_df.asfreq("M").dropna() if not macro_df.empty else pd.DataFrame()

    # 2) load company CSV with Diebold-Li factors
    print(f"Loading company CSV {cfg.csv_file}...")
    index = macro_df.index if not macro_df.empty else pd.date_range(cfg.start, cfg.end, freq="M")
    company_data = load_company_data_from_csv(cfg.csv_file, index, max_spread_bps=cfg.max_spread_bps)
    tickers = list(company_data.keys())
    if not tickers:
        print("No tickers found in CSV after loading. Exiting.")
        return
    print(f"Found {len(tickers)} tickers in CSV")

    # 3) assemble long table
    all_company_cols = sorted({col for df in company_data.values() for col in df.columns if col != "spread"})
    rows = []
    for t in tickers:
        df = company_data[t].copy()
        df = df.reindex(columns=["spread"] + all_company_cols, fill_value=0.0)
        for dt in df.index:
            rows.append({
                "date": dt,
                "ticker": t,
                "target": float(df.loc[dt, "spread"]) if "spread" in df.columns else np.nan,
                "company_features": df.loc[dt, all_company_cols].values,
                "macro_features": (macro_df.loc[dt].values if (cfg.include_macro_block and not macro_df.empty) else np.array([], dtype=float)),
            })
    long_df = pd.DataFrame(rows).dropna(subset=["target"])

    print('Assuming target spreads are in basis points (bps).')

    # 4) feature matrix with forced yield-curve factors
    print('Building numeric matrix and selecting top features via MI (forcing DL factors)...')
    numeric_matrix = np.stack([np.concatenate([r['macro_features'], r['company_features']])
                               for _, r in long_df.iterrows()], axis=0)
    y_all_raw = long_df['target'].values.astype(float)

    # winsorize targets
    if winsorize_frac and winsorize_frac > 0.0:
        lower = np.quantile(y_all_raw, winsorize_frac)
        upper = np.quantile(y_all_raw, 1 - winsorize_frac)
        y_all = np.clip(y_all_raw, lower, upper)
        print(f'Winsorized targets to [{lower:.2f}, {upper:.2f}] bps')
    else:
        y_all = y_all_raw.copy()

    numeric_matrix = np.nan_to_num(numeric_matrix, nan=0.0, posinf=0.0, neginf=0.0)

    # Identify indices of DL factors in the company-feature portion
    forced_factor_names = ['riskless_level', 'riskless_slope', 'riskless_curvature',
                           'credit_level', 'credit_slope', 'credit_curvature']
    forced_indices = []
    macro_dim = len(long_df.iloc[0]['macro_features'])
    for i, col in enumerate(all_company_cols):
        if col in forced_factor_names:
            forced_indices.append(macro_dim + i)

    # Feature selection
    top_idx, X_sel = select_features_with_forced_factors(
        numeric_matrix, y_all,
        top_k=cfg.top_k_features,
        forced_factor_indices=forced_indices
    )
    print('Selected feature indices (global):', top_idx.tolist())
    print('Forced factor indices:', forced_indices)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sel)
    pca = PCA(n_components=min(cfg.pca_components or X_scaled.shape[1], X_scaled.shape[1]), whiten=True, random_state=42)
    X_w = pca.fit_transform(X_scaled)

    long_df['features_sel'] = list(X_w)

    # 5) news embeddings (stubbed) - fixed month handling & lookup using Period->timestamp
    print('Encoding news (stub)...')
    finnhub_key = os.environ.get('FINNHUB_API_KEY', '')  # set externally
    months = pd.to_datetime(long_df['date']).dt.to_period('M').dt.to_timestamp()
    months = np.unique(months)
    news_map = build_company_monthly_news(tickers, months, cfg.news_query, cfg.news_per_month, finnhub_key)

    # Lookup using consistent month key (month-start timestamp)
    texts = [
        news_map.get(
            (row['ticker'], pd.to_datetime(row['date']).to_period('M').to_timestamp()),
            ''
        )
        for _, row in long_df.iterrows()
    ]

    text_embedder = TextEmbedder(cfg.text_model_name, cfg.device)
    news_embs = text_embedder.encode(texts, max_length=256)
    if news_embs.shape[0] != len(long_df):
        news_embs = np.zeros((len(long_df), text_embedder.dim), dtype=np.float32)
    long_df['news_emb'] = list(news_embs)
    # avoid printing the entire embedding column for large datasets
    print("News embeddings shape:", news_embs.shape)

    # 6) build sequences
    print('Building sliding-window sequences per ticker...')
    L = cfg.window
    seq_X, seq_news, seq_coid, seq_y_raw, seq_last_raw, seq_dates, seq_tickers = [], [], [], [], [], [], []
    ticker2id = {t: i for i, t in enumerate(tickers)}
    for t in tickers:
        df_t = long_df[long_df['ticker'] == t].sort_values('date')
        for i in range(L, len(df_t) - cfg.horizon + 1):
            past = df_t.iloc[i-L:i]
            target = df_t.iloc[i + cfg.horizon - 1]
            seq_X.append(np.stack(past['features_sel'].values, axis=0))
            seq_news.append(past['news_emb'].values[-1])
            seq_coid.append(ticker2id[t])
            seq_y_raw.append(float(target['target']))
            seq_last_raw.append(float(past['target'].values[-1]))
            seq_dates.append(target['date'])
            seq_tickers.append(t)

    if not seq_X:
        print("Not enough sequence data after windowing. Exiting.")
        return

    X_seq = np.stack(seq_X, axis=0).astype(np.float32)
    X_news = np.stack(seq_news, axis=0).astype(np.float32)
    co_ids = np.array(seq_coid, dtype=np.int64)
    y_raw_vec = np.array(seq_y_raw, dtype=np.float32)
    y_last_vec = np.array(seq_last_raw, dtype=np.float32)

    print(f'Dataset built: N={len(y_raw_vec)}, window={L}, feat_dim={X_seq.shape[-1]}, news_dim={X_news.shape[-1]}')

    # 7) compute issuer mean from training portion and demean targets (per-issuer)
    # --- Use time-based chronological split to determine training portion ---
    tr_idx, va_idx, te_idx = train_val_test_split_index_by_time(seq_dates, train=0.6, val=0.2, test=0.2)
    # ensure non-empty splits
    if len(tr_idx) == 0 or len(va_idx) == 0:
        # fallback to default contiguous split (rare)
        tr_idx, va_idx, te_idx = train_val_test_split_index(len(y_raw_vec))

    issuer_mean = {t: 0.0 for t in tickers}
    counts = {t: 0 for t in tickers}
    for i in tr_idx:
        issuer_mean[seq_tickers[i]] += float(y_raw_vec[i]); counts[seq_tickers[i]] += 1
    for t in issuer_mean:
        if counts[t] > 0:
            issuer_mean[t] /= counts[t]

    # demean
    y_demeaned = np.array([y_raw_vec[i] - issuer_mean[seq_tickers[i]] for i in range(len(y_raw_vec))], dtype=np.float32)

    # scale (z-score) using training portion only
    y_train_mean = float(y_demeaned[tr_idx].mean()) if len(tr_idx) > 0 else 0.0
    y_train_std = float(y_demeaned[tr_idx].std()) if len(tr_idx) > 0 else 1.0
    if y_train_std < 1e-6:
        y_train_std = 1.0
    y_scaled = (y_demeaned - y_train_mean) / y_train_std

    # 8) datasets & loaders (use scaled targets for model training)
    ds_tr = MultiCompanySeqDataset(X_seq[tr_idx], X_news[tr_idx], co_ids[tr_idx], y_scaled[tr_idx],
                                   [seq_dates[i] for i in tr_idx], [seq_tickers[i] for i in tr_idx])
    ds_va = MultiCompanySeqDataset(X_seq[va_idx], X_news[va_idx], co_ids[va_idx], y_scaled[va_idx],
                                   [seq_dates[i] for i in va_idx], [seq_tickers[i] for i in va_idx])
    ds_te = MultiCompanySeqDataset(X_seq[te_idx], X_news[te_idx], co_ids[te_idx], y_scaled[te_idx],
                                   [seq_dates[i] for i in te_idx], [seq_tickers[i] for i in te_idx])

    dl_tr = DataLoader(ds_tr, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    dl_va = DataLoader(ds_va, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    dl_te = DataLoader(ds_te, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    # 9) model & loss
    ts_in_dim = X_seq.shape[-1]
    txt_dim = X_news.shape[-1]
    n_issuers = len(tickers)

    ts_model = TimeSeriesTransformer(in_dim=ts_in_dim).to(cfg.device)
    reg = FusionRegressorWithIssuer(ts_dim=ts_model.out_dim, txt_dim=txt_dim, n_issuers=n_issuers).to(cfg.device)

    params = list(ts_model.parameters()) + list(reg.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=2)
    crit = nn.SmoothL1Loss()

    best_va = float('inf')
    best_state = None
    patience = cfg.patience

    print('Training...')
    for epoch in range(1, cfg.max_epochs + 1):
        ts_model.train(); reg.train()
        tr_loss = 0.0
        for xb, nb, cid, yb, _ in dl_tr:
            xb = xb.to(cfg.device); nb = nb.to(cfg.device); cid = cid.to(cfg.device); yb = yb.to(cfg.device)
            opt.zero_grad(set_to_none=True)
            z = ts_model(xb)
            pred = reg(z, nb, cid)
            loss = crit(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tr_loss += loss.item() * len(xb)
        tr_loss /= max(1, len(ds_tr))

        # validation (on scaled targets)
        ts_model.eval(); reg.eval()
        va_loss = 0.0
        """with torch.no_grad():
            for xb, nb, cid, yb, _ in dl_va:
                xb = xb.to(cfg.device); nb = nb.to(cfg.device); cid = cid.to(cfg.device); yb = yb.to(cfg.device)
                pred = reg(ts_model(xb), nb, cid)
                loss = crit(pred, yb)
                va_loss += loss.item() * len(xb)
        va_loss /= max(1, len(ds_va))
        sched.step(va_loss)
        print(f'Epoch {epoch:02d} | train {tr_loss:.6f} | val {va_loss:.6f}')"""

        with torch.no_grad():
            for xb, nb, cid, yb, _ in dl_va:
                xb = xb.to(cfg.device); nb = nb.to(cfg.device); cid = cid.to(cfg.device); yb = yb.to(cfg.device)

                pred_scaled = reg(ts_model(xb), nb, cid)

                # ---- unscale both preds and targets ----
                pred = pred_scaled * y_train_std + y_train_mean
                target = yb * y_train_std + y_train_mean

                 # now compute loss in bps space
                loss = crit(pred, target)
                va_loss += loss.item() * len(xb)

        va_loss /= max(1, len(ds_va))
        sched.step(va_loss)

        if va_loss + 1e-9 < best_va:
            best_va = va_loss
            best_state = {
                'ts_model': ts_model.state_dict(),
                'reg': reg.state_dict(),
                'scaler': scaler,
                'pca': pca,
                'top_idx': top_idx.tolist(),
                'ticker2id': {t:i for i,t in enumerate(tickers)},
                'issuer_mean': issuer_mean,
                'y_train_mean': y_train_mean,
                'y_train_std': y_train_std,
                'cfg': cfg.__dict__,
            }
            patience = cfg.patience
            print(f'  ↳ new best (val={best_va:.6f}); patience reset to {patience}')
        else:
            patience -= 1
            print(f'  ↳ no improvement; patience → {patience}')
            if patience <= 0:
                print('⏹️ Early stopping triggered.')
                break

    # load best
    if best_state is not None:
        ts_model.load_state_dict(best_state['ts_model'])
        reg.load_state_dict(best_state['reg'])

    # test: predict and inverse-transform predictions (unscale + un-demean)
    ts_model.eval(); reg.eval()
    """y_true_all, y_pred_all, dates_all, tickers_all = [], [], [], []
    with torch.no_grad():
        for xb, nb, cid, yb, idx in dl_te:
            xb = xb.to(cfg.device); nb = nb.to(cfg.device); cid = cid.to(cfg.device)
            pred_scaled = reg(ts_model(xb), nb, cid).cpu().numpy().flatten()
            for j, p_s in enumerate(pred_scaled):
                local_i = idx[j].item()
                global_idx = te_idx[local_i]
                issuer = seq_tickers[global_idx]
                # inverse scale then un-demean
                p_demeaned = p_s * y_train_std + y_train_mean
                p_orig = p_demeaned + issuer_mean.get(issuer, 0.0)
                y_pred_all.append(p_orig)
                y_true_all.append(float(y_raw_vec[global_idx]))
                dates_all.append(long_df.iloc[global_idx]['date'])
                tickers_all.append(seq_tickers[global_idx])

    y_true_all = np.array(y_true_all).reshape(-1)
    y_pred_all = np.array(y_pred_all)
    metrics = compute_metrics(y_true_all, y_pred_all)"""
    y_true_all, y_pred_all, dates_all, tickers_all = [], [], [], []
    with torch.no_grad():
        for xb, nb, cid, yb, idx in dl_te:
            xb, nb, cid = xb.to(cfg.device), nb.to(cfg.device), cid.to(cfg.device)
            pred_scaled = reg(ts_model(xb), nb, cid).cpu().numpy().flatten()

            for j, p_s in enumerate(pred_scaled):
                global_idx = te_idx[idx[j].item()]
                issuer = seq_tickers[global_idx]

                # inverse scale + un-demean
                p_demeaned = p_s * y_train_std + y_train_mean
                issuer_adj = issuer_mean.get(issuer, np.mean(list(issuer_mean.values())))
                p_orig = p_demeaned + issuer_adj

                # enforce winsorization range
                p_orig = np.clip(p_orig, lower, upper)

                y_pred_all.append(p_orig)
                y_true_all.append(float(y_raw_vec[global_idx]))
                dates_all.append(long_df.iloc[global_idx]['date'])
                tickers_all.append(seq_tickers[global_idx])

    y_true_all = np.array(y_true_all).reshape(-1)
    y_pred_all = np.array(y_pred_all)
    metrics = compute_metrics(y_true_all, y_pred_all)

    # (rest unchanged from here on — evaluation & saving)
    print('\nEnhanced Evaluation Results:')
    print('='*50)

    naive_preds = y_last_vec[te_idx]
    baseline_mae = mean_absolute_error(y_raw_vec[te_idx], naive_preds)
    baseline_mse = mean_squared_error(y_raw_vec[te_idx], naive_preds)
    try:
        baseline_r2 = r2_score(y_raw_vec[te_idx], naive_preds)
    except Exception:
        baseline_r2 = float('nan')

    improvement_mae = (baseline_mae - metrics['MAE']) / baseline_mae * 100 if baseline_mae != 0 else float('nan')
    improvement_r2 = (metrics['R2'] - baseline_r2) / abs(baseline_r2) * 100 if baseline_r2 not in (0, float('nan')) else float('nan')

    print(f'Naive baseline (last spread): MAE={baseline_mae:.3f} bps, R2={baseline_r2:.3f}')
    print(f'Model performance: MAE={metrics["MAE"]:.3f} bps, R2={metrics["R2"]:.3f}')
    print(f'Improvement over baseline: MAE {improvement_mae:.1f}%, R2 {improvement_r2:.1f}%')

    print('\nFeature Importance Analysis:')
    print('-'*50)
    feature_names = [f'Macro_{i}' for i in range(macro_dim)] + all_company_cols
    selected_features = [feature_names[i] for i in top_idx]
    forced_features_included = [feature_names[i] for i in forced_indices if i in top_idx]
    print(f'Forced yield curve factors included: {forced_features_included}')
    remaining_features = [f for f in selected_features if f not in forced_features_included]
    print(f'Top 5 additional features: {remaining_features[:5]}')

    os.makedirs('../artifacts', exist_ok=True)
    torch.save(best_state, '../artifacts/company_model_best.pt')
    metrics_report = {
        'baseline': {'MAE': baseline_mae, 'MSE': baseline_mse, 'R2': baseline_r2},
        'model': metrics,
        'selected_features': selected_features,
        'forced_features': forced_features_included
    }
    with open('../artifacts/metrics_report.json', 'w') as f:
        json.dump(metrics_report, f, indent=2)
    pd.DataFrame([metrics]).to_csv('../artifacts/test_metrics.csv', index=False)

    # (rest of pipeline unchanged: 1-step inference, alerts, peer-sector, etc.)
    # For inference below, ensure to inverse-transform predictions using y_train_mean/y_train_std + issuer_mean
    # 1-step inference for each issuer (un-demeaned)
    print('\nRunning 1-step ahead inference for each issuer...')
    preds = {}

    # size of news embedding (use the trained dataset's dimension)
    txt_dim = int(X_news.shape[1])  # fallback if a ticker has no news row

    skipped = []  # optional diagnostics

    for t in tickers:
        df_t = long_df[long_df['ticker'] == t].sort_values('date')

        # Guard: skip if there's no data or the features column is missing
        if df_t.empty or 'features_sel' not in df_t.columns:
            skipped.append((t, 'empty_df_or_missing_features'))
            continue

        # Build last-L feature window; pad with the last available row if shorter than L
        feats = list(df_t['features_sel'].values)
        if len(feats) == 0:
            skipped.append((t, 'no_features_rows'))
            continue
        if len(feats) < L:
            feats = feats + [feats[-1]] * (L - len(feats))
        else:
            feats = feats[-L:]

        # Last news vector with safe fallback + shape normalization
        if 'news_emb' in df_t.columns and len(df_t['news_emb'].values) > 0:
            last_news = df_t['news_emb'].values[-1]
            # Ensure 1D float32 of expected length
            last_news = np.asarray(last_news, dtype=np.float32).reshape(-1)
            if last_news.shape[0] != txt_dim:
                z = np.zeros((txt_dim,), dtype=np.float32)
                z[:min(txt_dim, last_news.shape[0])] = last_news[:min(txt_dim, last_news.shape[0])]
                last_news = z
        else:
            last_news = np.zeros((txt_dim,), dtype=np.float32)
            skipped.append((t, 'no_news_values'))

        # Pack tensors
        xb = torch.from_numpy(np.stack(feats, axis=0)[None, ...]).float().to(cfg.device)
        nb = torch.from_numpy(last_news[None, ...]).float().to(cfg.device)
        cid = torch.tensor([ticker2id[t]], dtype=torch.long).to(cfg.device)

        # Predict (un-demean using issuer_mean)
        with torch.no_grad():
            p_d = reg(ts_model(xb), nb, cid).cpu().item()
            preds[t] = p_d + float(issuer_mean.get(t, 0.0))


    last_spread = (
        long_df.sort_values('date')
        .groupby('ticker')
        .tail(1)
        .set_index('ticker')['target']   # 'target' is your observed spread in bps
    )

    # 2) predictions -> DataFrame
    pred_df = pd.DataFrame.from_dict(preds, orient='index', columns=['predicted_spread_bps'])
    pred_df.index.name = 'ticker'
    pred_df = pred_df.reset_index()

    # 3) add current_spread_bps (may be NaN if we don't have a last observation)
    pred_df['current_spread_bps'] = pred_df['ticker'].map(last_spread.to_dict())

    # 4) save exactly as required by /api/predictions
    pred_df[['ticker', 'predicted_spread_bps', 'current_spread_bps']].to_csv(
        'artifacts/issuer_predictions.csv', index=False
    )
    print("Wrote artifacts/issuer_predictions.csv with current_spread_bps.")
    # Save predictions even if some issuers were skipped
    pred_df[['ticker', 'predicted_spread_bps', 'current_spread_bps']].to_csv(
        'artifacts/issuer_predictions.csv', index=False
    )
    if skipped:
        print('Skipped tickers (reason):', skipped)

    print('\nPipeline completed successfully. Results saved in artifacts/ directory.')


    # Build a dataframe with current & predicted spreads
    _last_spread = (
        long_df.sort_values("date")
        .groupby("ticker")
        .tail(1)
        .set_index("ticker")["target"]  # observed spread in bps
    )
    _pred_df = pd.DataFrame.from_dict(preds, orient="index", columns=["predicted_spread_bps"])
    _pred_df.index.name = "ticker"
    _pred_df = _pred_df.reset_index()
    _pred_df["current_spread_bps"] = _pred_df["ticker"].map(_last_spread.to_dict())

    # Expected change (predicted - current); rows without current stay NaN and are excluded from alerts
    _pred_df["expected_change_bps"] = _pred_df["predicted_spread_bps"] - _pred_df["current_spread_bps"]

    #Thresholds (override via env if desired)
    ALERT_WIDEN_BPS = float(os.getenv("ALERT_WIDEN_BPS", 50.0))   # trigger if >= +25 bps
    ALERT_TIGHT_BPS = float(os.getenv("ALERT_TIGHT_BPS", -50.0))  # trigger if <= −25 bps

    # Create alerts
    _alerts = _pred_df.dropna(subset=["expected_change_bps"]).copy()
    _alerts = _alerts[(_alerts["expected_change_bps"] >= ALERT_WIDEN_BPS) |
                      (_alerts["expected_change_bps"] <= ALERT_TIGHT_BPS)].copy()

    # Direction + message
    _alerts["direction"] = np.where(_alerts["expected_change_bps"] >= 0, "widen", "tighten")
    _alerts["message"] = _alerts.apply(
        lambda r: f"{r['ticker']}: expected {r['direction']} by {r['expected_change_bps']:.1f} bps",
        axis=1
    )

    # (Optional) add a timestamp so downstream can show recency
    _alerts["generated_at"] = pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

    # Save the exact columns the backend/UI will read
    _alerts[["ticker", "expected_change_bps", "direction", "message", "generated_at"]].to_csv(
        "artifacts/alerts_spread_moves.csv", index=False
    )

    print("Wrote artifacts/alerts_spread_moves.csv with", len(_alerts), "alerts.")

    pred_path = "../artifacts/issuer_predictions.csv"
    sector_path = "../artifacts/ticker_sector.csv"
    peer_alerts_path = "../artifacts/alerts_peer_sector.csv"

    # 1) Read predicted tickers
    if not os.path.exists(pred_path):
        print(f"[peer-sector] Missing {pred_path}; skipping sector alerts.")
    else:
        _pred = pd.read_csv(pred_path)
        if "ticker" not in _pred.columns:
            raise RuntimeError("[peer-sector] issuer_predictions.csv must have a 'ticker' column")
        all_tickers = sorted(set(_pred["ticker"].astype(str).str.upper()))

        #    2) Load existing mapping (if present)
        if os.path.exists(sector_path):
            map_df = pd.read_csv(sector_path)
            if not {"ticker","sector"}.issubset(map_df.columns):
                map_df = pd.DataFrame(columns=["ticker","sector"])
        else:
            map_df = pd.DataFrame(columns=["ticker","sector"])

        # Normalize existing mapping
        map_df["ticker"] = map_df["ticker"].astype(str).str.upper()
        map_df = map_df.drop_duplicates(subset=["ticker"])

        known = set(map_df["ticker"])
        missing = [t for t in all_tickers if t not in known]

        # 3) Try to fetch sectors for missing tickers via yfinance; fallback to UNKNOWN
        fetched_rows = []
        if len(missing) > 0:
            sector_default = os.getenv("DEFAULT_SECTOR_LABEL", "UNKNOWN")
            if yf is not None:
                # Batch fetch helps a bit; still handle failures
                try:
                    # yfinance.Tickers can batch, but info retrieval may still be per-ticker
                    batch = yf.Tickers(" ".join(missing))
                    for t in missing:
                        try:
                            info = getattr(batch.tickers.get(t, None), "info", {}) or {}
                            sec = info.get("sector") or sector_default
                        except Exception:
                            sec = sector_default
                        fetched_rows.append({"ticker": t, "sector": sec})
                except Exception:
                    # If batch fails, do per-ticker
                    for t in missing:
                        try:
                            tk = yf.Ticker(t)
                            info = tk.info or {}
                            sec = info.get("sector") or sector_default
                        except Exception:
                            sec = sector_default
                        fetched_rows.append({"ticker": t, "sector": sec})
            else:
                # Offline-safe fallback
                fetched_rows = [{"ticker": t, "sector": sector_default} for t in missing]

        if fetched_rows:
            map_df = pd.concat([map_df, pd.DataFrame(fetched_rows)], ignore_index=True)

        # Keep only predicted tickers; drop strays
        map_df = map_df[map_df["ticker"].isin(all_tickers)].copy()

        # Save/refresh mapping
        map_df = map_df.sort_values("ticker").reset_index(drop=True)
        map_df.to_csv(sector_path, index=False)
        print(f"[peer-sector] Wrote/updated {sector_path} with {len(map_df)} rows "
              f"({len(missing)} fetched, {len(all_tickers)-len(missing)} already known).")

        # 4) Build peer-sector alerts
        # Reuse expected change if already computed in memory (_pred_df), else compute from file
        try:
            _peer_df = _pred.copy()
            if "expected_change_bps" not in _peer_df.columns:
                _peer_df["expected_change_bps"] = _peer_df["predicted_spread_bps"] - _peer_df["current_spread_bps"]
        except NameError:
            _peer_df = pd.read_csv(pred_path)
            _peer_df["expected_change_bps"] = _peer_df["predicted_spread_bps"] - _peer_df["current_spread_bps"]

        # Merge sectors
        _peer_df["ticker"] = _peer_df["ticker"].astype(str).str.upper()
        _peer_df = _peer_df.merge(map_df, on="ticker", how="left")
        _peer_df["sector"] = _peer_df["sector"].fillna(os.getenv("DEFAULT_SECTOR_LABEL", "UNKNOWN"))

        # Drop rows without expected change (need both current & predicted)
        _peer_df = _peer_df.dropna(subset=["expected_change_bps"]).copy()

        # Params (env-tunable)
        PEER_MIN_NAMES      = int(os.getenv("PEER_MIN_NAMES", 5))          # min names in sector
        PEER_Z_THRESHOLD    = float(os.getenv("PEER_Z_THRESHOLD", 2.0))    # |z| threshold
        PEER_ABS_BPS_THRESH = float(os.getenv("PEER_ABS_BPS_THRESH", 20.0))# |residual| bps threshold

        # Peer stats
        grp = _peer_df.groupby("sector")["expected_change_bps"]
        stats = grp.agg(["count","mean","std"]).rename(columns={"mean":"peer_mean","std":"peer_std"}).reset_index()
        _peer_df = _peer_df.merge(stats, on="sector", how="left")

        # residuals & z-scores
        _peer_df["peer_residual_bps"] = _peer_df["expected_change_bps"] - _peer_df["peer_mean"]
        _peer_df["peer_zscore"] = _peer_df.apply(
            lambda r: (r["peer_residual_bps"] / r["peer_std"]) if (pd.notna(r["peer_std"]) and r["peer_std"] > 1e-9) else np.nan,
            axis=1
        )

        # eligibility and triggers
        _peer_df["eligible"] = _peer_df["count"] >= PEER_MIN_NAMES
        _peer_df["trigger"] = _peer_df["eligible"] & (
                (_peer_df["peer_zscore"].abs() >= PEER_Z_THRESHOLD) | (_peer_df["peer_residual_bps"].abs() >= PEER_ABS_BPS_THRESH)
        )

        alerts_peer = _peer_df[_peer_df["trigger"]].copy()
        alerts_peer["direction"] = np.where(alerts_peer["peer_residual_bps"] >= 0, "widen-vs-peers", "tighten-vs-peers")
        alerts_peer["message"] = alerts_peer.apply(
            lambda r: (
                f"{r['ticker']} ({r['sector']}): {r['direction']} by {r['peer_residual_bps']:.1f} bps "
                f"vs sector mean (z={r['peer_zscore']:.2f})"
            ),
            axis=1
        )
        alerts_peer["generated_at"] = pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

        cols = ["ticker","sector","expected_change_bps","peer_residual_bps","peer_zscore","direction","message","generated_at"]
        alerts_peer[cols].to_csv(peer_alerts_path, index=False)
        print(f"[peer-sector] Wrote {peer_alerts_path} with {len(alerts_peer)} peer alerts.")


    print('\nPipeline completed successfully. Results saved in artifacts/ directory.')

# -------------------------------
# CLI bootstrap unchanged
# -------------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, default='credit_spreads_output_advanced.csv')
    parser.add_argument('--no-macro', action='store_false', dest='include_macro_block',
                        help='Exclude macro economic features')
    parser.add_argument('--no-firm', action='store_false', dest='include_firm_block',
                        help='Exclude firm-specific features')
    args = parser.parse_args()

    cfg = get_config()
    cfg.csv_file = args.csv
    cfg.include_macro_block = args.include_macro_block
    cfg.include_firm_block = args.include_firm_block

    run_full_pipeline(cfg)

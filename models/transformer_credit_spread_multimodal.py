"""
Transformer-based, Multimodal Credit Spread Prediction (End-to-End)
===================================================================

This script implements a full pipeline to forecast **monthly credit spreads** using a
**Transformer for numeric time-series** (macro & market factors) **plus news text**
(embedded via a pretrained language model). It mirrors the ensemble-learning
paper you shared but replaces the model with a transform-based approach and
adds a text modality.

What it does
------------
1) **Collects data**
   - Macro & market features from FRED (via `pandas_datareader` or `fredapi` if available)
   - Target credit spread = Moody's Baa Corporate Yield (BAA) − 10Y Treasury (DGS10)
   - S&P 500 from Yahoo if needed (optional; VIX is pulled from FRED `VIXCLS`)
2) **News retrieval (optional, multimodal)**
   - Uses NewsAPI to fetch monthly financial news and builds per-month text blobs
   - Encodes text with a pretrained transformer (FinBERT or SentenceTransformer)
   - If no NEWS_API_KEY is set, it falls back to **zeros**, keeping the code runnable
3) **Preprocessing & feature selection**
   - Mutual information ↦ select top-K features
   - Scaling + PCA (whitening) to reduce correlation
   - Window the data (e.g., past 12 months) into sequences for the Transformer
4) **Model**
   - PyTorch **TimeSeriesTransformerEncoder** for numeric sequences
   - Frozen text encoder → pooled news embedding
   - **Fusion head** concatenates numeric and text representations → regression
5) **Training, validation, testing**
   - Metrics: MAE, MSE, R²
   - Early stopping on validation loss
6) **Inference**
   - Predict the next month based on latest macro data & current-month news

Setup
-----
Python ≥3.9 recommended. Install dependencies:

    pip install --upgrade pip
    pip install pandas numpy scikit-learn pandas_datareader fredapi yfinance \
                torch torchvision torchaudio transformers sentence-transformers \
                requests tqdm python-dateutil

Environment variables (optional but recommended):

- `FRED_API_KEY`   (only needed if you prefer `fredapi`; `pandas_datareader` works without)
- `NEWS_API_KEY`   (NewsAPI key for fetching articles)

Run
---
    python transformer_credit_spread_multimodal.py

Notes
-----
- FRED series are **monthly** or daily resampled to month-end.
- News is aggregated per calendar month; queries focus on corporate bonds & spreads. bdfa29052acf47fcbd7a65f5fba7a67c


- If some series fail to download, the script logs a warning and skips them.

"""

import os
import io
import gc
import math
import time
import json
import types
import random
import warnings
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta
from pandas.tseries.offsets import MonthEnd

# Data
import requests
from pandas_datareader import data as pdr

try:
    from fredapi import Fred
except Exception:
    Fred = None

# Modeling
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

# Text encoders
from transformers import AutoTokenizer, AutoModel

warnings.simplefilter("once")

# -------------------------------
# Config
# -------------------------------
@dataclass
class Config:
    start: str = "2004-01-01"
    end: str = None  # defaults to today
    # Feature list (FRED series IDs that are reliable & broadly used)
    fred_series: Dict[str, str] = None
    window: int = 12                # months of history per sample
    horizon: int = 1                # predict t+1 month
    top_k_features: int = 20
    batch_size: int = 64
    num_workers: int = 0
    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 50
    patience: int = 6
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    pca_components: Optional[int] = None  # set after feature selection (<= top_k)
    text_model_name: str = "ProsusAI/finbert"  # fallback: "sentence-transformers/all-MiniLM-L6-v2"
    news_query: str = "(corporate bond OR credit spread OR yield spread) AND (market OR default OR rating)"
    news_per_month: int = 20
    max_news_chars: int = 4000  # cap per-month text size


DEFAULT_FRED_SERIES = {
    # Financial market & rates
    "BAA": "BAA",                # Moody's Baa Corporate Bond Yield (% p.a.)
    "DGS10": "DGS10",            # 10-Year Treasury Constant Maturity Rate (% p.a.)
    "T10Y2Y": "T10Y2Y",          # 10Y-2Y Treasury spread (bps)
    "VIXCLS": "VIXCLS",          # CBOE VIX
    "SP500": "SP500",            # S&P 500 price index (monthly)
    # Prices & inflation
    "CPIAUCSL": "CPIAUCSL",      # CPI (SA)
    "PPIACO": "PPIACO",          # PPI (All Commodities)
    "GDPDEF": "GDPDEF",          # GDP deflator
    # Real activity / output
    "INDPRO": "INDPRO",          # Industrial Production Index
    "GDPC1": "GDPC1",            # Real GDP (quarterly)
    "GNPCA": "GNPCA",            # Nominal GNP (quarterly)
    # Money & USD
    "M1SL": "M1SL",              # M1 Money Stock (SA)
    "M2SL": "M2SL",              # M2 Money Stock (SA)
    "DTWEXBGS": "DTWEXBGS",      # Trade-Weighted U.S. Dollar Index: Broad
    # Labor / sentiment
    "UNRATE": "UNRATE",          # Unemployment rate
    "UMCSENT": "UMCSENT",        # U. Michigan Consumer Sentiment
    # Consumption / income
    "PCE": "PCE",                # Personal Consumption Expenditures
    "DSPIC96": "DSPIC96",        # Real Disposable Personal Income
}


def get_config() -> Config:
    cfg = Config()
    cfg.end = pd.Timestamp.today().strftime("%Y-%m-%d")
    cfg.fred_series = DEFAULT_FRED_SERIES
    cfg.pca_components = min(16, cfg.top_k_features)  # cap for stability
    return cfg


# -------------------------------
# Data Acquisition
# -------------------------------

def fred_fetch(series_id: str, start: str, end: str, prefer_fredapi: bool = False) -> pd.Series:
    """Fetch a FRED series as a monthly Series indexed by month-end."""
    series = None
    api_key = '78567a39baee94c6c31cdc97a040d1b5'
    if prefer_fredapi and Fred is not None and api_key:
        try:
            fred = Fred(api_key)
            s = fred.get_series(series_id, observation_start=start, observation_end=end)
            series = pd.Series(s)
        except Exception as e:
            warnings.warn(f"fredapi failed for {series_id}: {e}")
    if series is None:
        try:
            s = pdr.DataReader(series_id, "fred", start, end)
            series = s.iloc[:, 0]
        except Exception as e:
            warnings.warn(f"pandas_datareader failed for {series_id}: {e}")
            return pd.Series(dtype=float)
    series.index = pd.to_datetime(series.index)
    # Monthly frequency: if daily/weekly, resample to month-end mean
    if pd.infer_freq(series.index) not in ("M", "MS"):  # not monthly
        series = series.resample("M").mean()
    series = series.sort_index()
    series.name = series_id
    return series


def build_feature_table(cfg: Config) -> pd.DataFrame:
    frames = []
    for name, sid in cfg.fred_series.items():
        s = fred_fetch(sid, cfg.start, cfg.end)
        if s.empty:
            warnings.warn(f"Missing series: {name} ({sid}) — skipped")
            continue
        # Ensure monthly frequency (month-end)
        s = s.resample("M").last()
        s = s.to_frame(name)
        frames.append(s)

    if not frames:
        raise RuntimeError("No FRED data available. Check your network / FRED availability.")

    # Merge on monthly index
    df = pd.concat(frames, axis=1)

    # Compute target credit spread: BAA - DGS10 (both in %)
    if {"BAA", "DGS10"}.issubset(df.columns):
        df["CREDIT_SPREAD"] = df["BAA"] - df["DGS10"]
    else:
        raise RuntimeError("BAA and DGS10 required to compute credit spread target.")

    # Fill missing values (quarterly GDP, etc.) forward/backward
    df = df.fillna(method="ffill").fillna(method="bfill")

    # Optionally include returns/diffs
    for col in df.columns:
        if col == "CREDIT_SPREAD":
            continue
        df[f"{col}_diff"] = df[col].diff()
        df[f"{col}_chg"] = df[col].pct_change()

    # Drop very early NaNs from pct_change/diff
    df = df.dropna().copy()
    return df



# -------------------------------
# News (Text) Retrieval via NewsAPI
# -------------------------------




def fetch_finnhub_news(from_date, to_date, api_key, query="credit spread", retries=3):
    url = "https://finnhub.io/api/v1/news"
    api_key = 'd26gpu9r01qvraiqc570d26gpu9r01qvraiqc57g'
    params = {"category": "general", "from": from_date, "to": to_date, "token": api_key}
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=20)
            if r.status_code == 429:
                warnings.warn("Finnhub rate limit hit. Waiting 60s before retry…")
                time.sleep(60)
                continue
            if r.status_code != 200:
                warnings.warn(f"Finnhub error {r.status_code}: {r.text[:200]}")
                return []
            articles = r.json()
            results = [a for a in articles if query.lower() in (a.get("headline","") + a.get("summary","" )).lower()]
            return results
        except Exception as e:
            warnings.warn(f"Finnhub error: {e}")
            time.sleep(5)
    return []

def build_monthly_news_table(index_months, query, per_month=20):
    key = 'd26gpu9r01qvraiqc570d26gpu9r01qvraiqc57g'
    if not key:
        return pd.DataFrame({"news_text": ["" for _ in index_months]}, index=index_months)
    blobs = []
    for m in index_months:
        start = (m).strftime("%Y-%m-01")
        end = (m + MonthEnd(1)).strftime("%Y-%m-%d")
        arts = fetch_finnhub_news(start, end, key, query=query)
        if not arts:
            # fallback if API fails or rate limited
            blobs.append({"month": m, "news_text": ""})
            continue
        texts = []
        for a in arts[:per_month]:
            pieces = [a.get("headline",""), a.get("summary","")]
            txt = ". ".join([p for p in pieces if p])
            if txt:
                texts.append(txt)
        blob = "\n".join(texts)
        blobs.append({"month": m, "news_text": blob})
    return pd.DataFrame(blobs).set_index("month").sort_index()


# -------------------------------
# Text Encoder
# -------------------------------

class TextEmbedder:
    def __init__(self, model_name: str, device: str):
        self.device = device
        self.model_name = model_name
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)
            self.model.to(device)
            self.model.eval()
        except Exception as e:
            warnings.warn(f"Failed to load text model {model_name}: {e}. Falling back to MiniLM.")
            fallback = "sentence-transformers/all-MiniLM-L6-v2"
            self.tokenizer = AutoTokenizer.from_pretrained(fallback)
            self.model = AutoModel.from_pretrained(fallback)
            self.model.to(device)
            self.model.eval()

    @torch.no_grad()
    def encode(self, texts: List[str], max_length: int = 256) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        # Truncate long blobs
        proc = []
        for t in texts:
            if not isinstance(t, str) or not t.strip():
                proc.append("")
            else:
                if len(t) > 4000:
                    t = t[:4000]
                proc.append(t)
        tokens = self.tokenizer(proc, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        tokens = {k: v.to(self.device) for k, v in tokens.items()}
        out = self.model(**tokens)
        # Use [CLS] pooling if available; else mean pool
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            emb = out.pooler_output
        else:
            last_hidden = out.last_hidden_state  # (B, T, D)
            mask = tokens.get("attention_mask", torch.ones_like(tokens["input_ids"]))
            mask = mask.unsqueeze(-1).float()
            emb = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return emb.detach().cpu().numpy().astype(np.float32)


# -------------------------------
# Datasets
# -------------------------------

class SeqDataset(Dataset):
    def __init__(self, X_seq: np.ndarray, X_news: np.ndarray, y: np.ndarray):
        self.X_seq = X_seq  # (N, L, F)
        self.X_news = X_news  # (N, E)
        self.y = y.reshape(-1, 1)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.X_seq[idx]).float(),
            torch.from_numpy(self.X_news[idx]).float(),
            torch.from_numpy(self.y[idx]).float(),
        )


# -------------------------------
# Time-Series Transformer
# -------------------------------

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, L, D)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (B, L, D)
        L = x.size(1)
        return x + self.pe[:, :L, :]


class TimeSeriesTransformer(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 128, nhead: int = 4, num_layers: int = 2, dim_feedforward: int = 256, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pos = PositionalEncoding(d_model)
        self.out_dim = d_model

    def forward(self, x):
        # x: (B, L, F)
        x = self.input_proj(x)
        x = self.pos(x)
        z = self.encoder(x)  # (B, L, D)
        # Take the last token representation as sequence summary
        return z[:, -1, :]  # (B, D)


class FusionRegressor(nn.Module):
    def __init__(self, ts_dim: int, txt_dim: int, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ts_dim + txt_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, ts_vec, txt_vec):
        x = torch.cat([ts_vec, txt_vec], dim=1)
        return self.net(x)


# -------------------------------
# Utilities
# -------------------------------

def train_val_test_split_index(n: int, train=0.7, val=0.15, test=0.15):
    assert abs(train + val + test - 1.0) < 1e-6
    n_train = int(n * train)
    n_val = int(n * val)
    idx = np.arange(n)
    return idx[:n_train], idx[n_train:n_train+n_val], idx[n_train+n_val:]


def compute_metrics(y_true, y_pred) -> Dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


# -------------------------------
# Pipeline
# -------------------------------

def main():
    cfg = get_config()
    print("Collecting macro/market features from FRED…")
    df = build_feature_table(cfg)

    # Align a clean monthly index
    df = df.asfreq('M').dropna()
    # Feature set & target
    y = df["CREDIT_SPREAD"].copy()
    X = df.drop(columns=["CREDIT_SPREAD"]).copy()
    # Align and clean X and y before mutual info
    print("Selecting features via mutual information…")

    # Replace infs with NaN
    X_clean = X.replace([np.inf, -np.inf], np.nan)

    # Fill missing values with forward-fill then back-fill
    X_filled = X_clean.fillna(method="ffill").fillna(method="bfill")

#    Align with target
    Xy = pd.concat([X_filled, y], axis=1).dropna(subset=["CREDIT_SPREAD"])
    Xmi = Xy.drop(columns=["CREDIT_SPREAD"])
    ymi = Xy["CREDIT_SPREAD"]

    if len(Xmi) == 0:
        raise RuntimeError("No valid samples after cleaning. Check your FRED data download.")
    mi = mutual_info_regression(Xmi.values, ymi.values, random_state=42)
    mi_series = pd.Series(mi, index=Xmi.columns).sort_values(ascending=False)
    keep_cols = list(mi_series.head(cfg.top_k_features).index)
    # Mutual information feature selection (top-K)

    # Mutual info expects finite values
    #mi_series = pd.Series(mi, index=Xmi.columns).sort_values(ascending=False)
    #keep_cols = list(mi_series.head(cfg.top_k_features).index)
    print(f"Top-{cfg.top_k_features} features selected:")
    for c in keep_cols:
        print("  -", c)

    # Scale + PCA whitening
    scaler = StandardScaler()
    X_sel = X[keep_cols].copy()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_sel.values), index=X_sel.index, columns=keep_cols)

    pca = PCA(n_components=cfg.pca_components, whiten=True, random_state=42)
    X_w = pca.fit_transform(X_scaled.values)
    feat_names = [f"PC{i+1}" for i in range(X_w.shape[1])]
    X_w = pd.DataFrame(X_w, index=X_sel.index, columns=feat_names)

    # Build news table aligned to months present in X_w/y
    months = list(X_w.index)
    print("Fetching monthly news (if NEWS_API_KEY present)…")
    news_df = build_monthly_news_table(months, cfg.news_query, per_month=cfg.news_per_month)

    # Encode news
    text_embedder = TextEmbedder(cfg.text_model_name, cfg.device)
    news_texts = [str(news_df.loc[m, "news_text"]) if m in news_df.index else "" for m in months]
    news_emb = text_embedder.encode(news_texts, max_length=256)
    if news_emb.shape[0] != len(months):
        # Fallback to zeros if mismatch
        news_emb = np.zeros((len(months), news_emb.shape[1] if news_emb.shape[1] > 0 else 384), dtype=np.float32)

    news_df_emb = pd.DataFrame(news_emb, index=months)

    # Build supervised sequences (window -> predict next month)
    L = cfg.window
    X_seq_list, X_news_list, y_list, idx_list = [], [], [], []
    for i in range(L, len(X_w) - cfg.horizon + 1):
        past_idx = X_w.index[i-L:i]
        target_idx = X_w.index[i + cfg.horizon - 1]
        X_seq_list.append(X_w.loc[past_idx].values)  # (L, F)
        # Use news embedding from the **last** month in the window
        X_news_list.append(news_df_emb.loc[past_idx[-1]].values)
        y_list.append(y.loc[target_idx])
        idx_list.append(target_idx)

    X_seq = np.stack(X_seq_list, axis=0)  # (N, L, F)
    X_news = np.stack(X_news_list, axis=0)  # (N, E)
    y_vec = np.array(y_list, dtype=np.float32)
    print(f"Dataset: N={len(y_vec)} samples, window={L}, feat_dim={X_seq.shape[-1]}, news_dim={X_news.shape[-1]}")

    # Train/val/test split by time order
    tr_idx, va_idx, te_idx = train_val_test_split_index(len(y_vec))

    ds_tr = SeqDataset(X_seq[tr_idx], X_news[tr_idx], y_vec[tr_idx])
    ds_va = SeqDataset(X_seq[va_idx], X_news[va_idx], y_vec[va_idx])
    ds_te = SeqDataset(X_seq[te_idx], X_news[te_idx], y_vec[te_idx])

    dl_tr = DataLoader(ds_tr, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    dl_va = DataLoader(ds_va, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    dl_te = DataLoader(ds_te, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    # Model
    ts_in_dim = X_seq.shape[-1]
    txt_dim = X_news.shape[-1]
    ts_model = TimeSeriesTransformer(in_dim=ts_in_dim, d_model=128, nhead=4, num_layers=2, dim_feedforward=256).to(cfg.device)
    reg = FusionRegressor(ts_dim=ts_model.out_dim, txt_dim=txt_dim, hidden=256).to(cfg.device)

    params = list(ts_model.parameters()) + list(reg.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=2)
    crit = nn.MSELoss()

    best_va = float('inf')
    best_state = None
    patience = cfg.patience

    print("Training…")
    for epoch in range(1, cfg.max_epochs + 1):
        ts_model.train(); reg.train()
        tr_loss = 0.0
        for xb, nb, yb in dl_tr:
            xb = xb.to(cfg.device)
            nb = nb.to(cfg.device)
            yb = yb.to(cfg.device)
            opt.zero_grad(set_to_none=True)
            z = ts_model(xb)
            pred = reg(z, nb)
            loss = crit(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tr_loss += loss.item() * len(xb)
        tr_loss /= len(ds_tr)

        # Validate
        ts_model.eval(); reg.eval()
        va_loss = 0.0
        with torch.no_grad():
            for xb, nb, yb in dl_va:
                xb = xb.to(cfg.device); nb = nb.to(cfg.device); yb = yb.to(cfg.device)
                pred = reg(ts_model(xb), nb)
                loss = crit(pred, yb)
                va_loss += loss.item() * len(xb)
        va_loss /= len(ds_va)
        sched.step(va_loss)

        print(f"Epoch {epoch:02d} | train MSE {tr_loss:.4f} | val MSE {va_loss:.4f}")

        if va_loss + 1e-6 < best_va:
            best_va = va_loss
            best_state = {
                'ts_model': ts_model.state_dict(),
                'reg': reg.state_dict(),
                'scaler': scaler,
                'pca': pca,
                'keep_cols': keep_cols,
                'feat_names': feat_names,
                'config': cfg.__dict__,
            }
            patience = cfg.patience
        else:
            patience -= 1
            if patience <= 0:
                print("Early stopping.")
                break

    # Load best
    if best_state is not None:
        ts_model.load_state_dict(best_state['ts_model'])
        reg.load_state_dict(best_state['reg'])

    # Test metrics
    ts_model.eval(); reg.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for xb, nb, yb in dl_te:
            xb = xb.to(cfg.device); nb = nb.to(cfg.device)
            pred = reg(ts_model(xb), nb)
            y_true.append(yb.numpy())
            y_pred.append(pred.cpu().numpy())
    y_true = np.vstack(y_true)
    y_pred = np.vstack(y_pred)
    metrics = compute_metrics(y_true, y_pred)
    print("Test metrics:", json.dumps(metrics, indent=2))

    # Save artifacts
    os.makedirs("../artifacts", exist_ok=True)
    torch.save(best_state, "../artifacts/model_best.pt")
    pd.DataFrame(metrics, index=[0]).to_csv("../artifacts/test_metrics.csv", index=False)

    # Inference: predict next month (t+1) from latest window
    print("Running 1-step ahead inference from latest data window…")
    latest_idx = X_w.index[-cfg.window:]
    x_last = X_w.loc[latest_idx].values[None, ...]
    n_last = news_df_emb.loc[latest_idx[-1]].values[None, ...]
    with torch.no_grad():
        xb = torch.from_numpy(x_last).float().to(cfg.device)
        nb = torch.from_numpy(n_last).float().to(cfg.device)
        pred_next = reg(ts_model(xb), nb).cpu().item()
    print(f"Predicted credit spread for next month: {pred_next:.3f} (% points)")


if __name__ == "__main__":
    main()

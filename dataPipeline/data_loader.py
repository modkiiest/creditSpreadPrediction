import numpy as np
import pandas as pd
import torch


from torch.utils.data import Dataset, DataLoader

from utils.financials import _normalize_spread_to_bps, compute_yield_curve_factors, fetch_financial_indicators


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

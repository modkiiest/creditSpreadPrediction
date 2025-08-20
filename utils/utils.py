import json
import os
import warnings
from typing import List, Tuple, Optional, Dict
import requests

import numpy as np
import pandas as pd
import torch
from pandas._libs.tslibs.offsets import MonthEnd
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

from config.config import Config
from dataPipeline.data_loader import load_company_data_from_csv, MultiCompanySeqDataset
from models.evaluate import compute_metrics
from models.model import TimeSeriesTransformer, FusionRegressorWithIssuer
from models.text_embedder import TextEmbedder
from models.train import train_val_test_split_index_by_time, train_val_test_split_index
from utils.financials import fred_fetch, select_features_with_forced_factors, build_company_monthly_news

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

    os.makedirs('artifacts', exist_ok=True)
    torch.save(best_state, 'artifacts/company_model_best.pt')
    metrics_report = {
        'baseline': {'MAE': baseline_mae, 'MSE': baseline_mse, 'R2': baseline_r2},
        'model': metrics,
        'selected_features': selected_features,
        'forced_features': forced_features_included
    }
    with open('artifacts/metrics_report.json', 'w') as f:
        json.dump(metrics_report, f, indent=2)
    pd.DataFrame([metrics]).to_csv('artifacts/test_metrics.csv', index=False)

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

    pred_path = "artifacts/issuer_predictions.csv"
    sector_path = "artifacts/ticker_sector.csv"
    peer_alerts_path = "artifacts/alerts_peer_sector.csv"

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



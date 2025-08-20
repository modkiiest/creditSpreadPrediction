from typing import Dict, Optional

import pandas as pd
import torch


#Constants and Global Variables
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
    csv_file: str = "data/credit_spreads_output_advanced.csv.csv"
    # Feature block toggles
    include_macro_block: bool = True
    include_firm_block: bool = True
    max_spread_bps: float = 1000.0

def get_config() -> Config:
    cfg = Config()
    cfg.end = pd.Timestamp.today().strftime("%Y-%m-%d")
    cfg.fred_series = DEFAULT_FRED_SERIES
    cfg.pca_components = min(16, cfg.top_k_features)
    return cfg

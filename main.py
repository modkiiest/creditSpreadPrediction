# This file aggregates the refactored modules.
import argparse
import warnings

from config.config import get_config
from utils import *
from utils.utils import run_full_pipeline

# --- Toplevel code (not under __main__) moved here ---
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

try:
    from transformers import AutoTokenizer, AutoModel
except Exception:
    AutoTokenizer = AutoModel = None

warnings.simplefilter("once")

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--csv', type=str, default='data/credit_spreads_output_advanced.csv')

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



if __name__ == '__main__':
    main()


from typing import List

import numpy as np
import pandas as pd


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


def train_val_test_split_index(n: int, train=0.60, val=0.20, test=0.20):
    assert abs(train + val + test - 1.0) < 1e-6
    n_tr = int(n * train)
    n_va = int(n * val)
    idx = np.arange(n)
    return idx[:n_tr], idx[n_tr:n_tr+n_va], idx[n_tr+n_va:]


import math

import torch
import torch.nn as nn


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

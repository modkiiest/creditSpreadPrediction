from typing import List

import numpy as np
import torch
try:
    from transformers import AutoTokenizer, AutoModel
except Exception:
    AutoTokenizer = AutoModel = None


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
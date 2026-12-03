"""Frozen pretrained sentence encoder for the LLM's free-text probes (cached: queries change at LLM rate)."""
from __future__ import annotations

import threading

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class TextEncoder:
    def __init__(self, name: str = DEFAULT_TEXT_MODEL):
        from transformers import AutoModel, AutoTokenizer
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval()
        self.dim = self.model.config.hidden_size
        self.cls_pool = "bge" in name.lower()
        self._cache: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    @staticmethod
    def norm_text(s: str) -> str:
        return " ".join(s.lower().replace("’", "'").strip().rstrip(".!?").split())

    @torch.no_grad()
    def _encode(self, texts: list[str]) -> np.ndarray:
        b = self.tok(texts, padding=True, truncation=True, max_length=48, return_tensors="pt")
        h = self.model(**b).last_hidden_state
        if self.cls_pool:
            e = h[:, 0]
        else:
            m = b["attention_mask"].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1)
        return F.normalize(e, dim=-1).numpy().astype(np.float32)

    def encode(self, texts: list[str]) -> np.ndarray:
        keys = [self.norm_text(t) for t in texts]
        with self._lock:
            missing = sorted({k for k in keys if k not in self._cache})
            if missing:
                for k, e in zip(missing, self._encode(missing)):
                    self._cache[k] = e
            return np.stack([self._cache[k] for k in keys]) if keys else np.zeros((0, self.dim), np.float32)

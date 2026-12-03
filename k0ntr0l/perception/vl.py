"""Vision-language encoder for cold-start perception (any CLIP-style model; runs on the GPU when there is one).

Per frame K0NTR0L encodes the whole frame plus a grid of overlapping crops in ONE batch. Similarity of a statement's
text embedding with
  * the whole frame      -> "is this true right now?"
  * each crop            -> "where on screen is it?" (a coarse heatmap; good enough to steer toward / away from)
The text tower embeds the LLM's statements once (cached), so scoring is a matrix product.

Model spec: "open_clip:<arch>/<pretrained>", e.g. "open_clip:ViT-B-16-SigLIP2-256/webli" or
"open_clip:PE-Core-B-16/meta". See bench/encoder_bench.py for the speed / zero-shot comparison that picked the
default on a GTX 1080 Ti.
"""
from __future__ import annotations

import threading
import time

import numpy as np

DEFAULT_MODEL = "open_clip:ViT-B-16-SigLIP2-256/webli"


def crop_boxes(cols: int, rows: int, overlap: float = 0.5) -> list[tuple[float, float, float, float]]:
    """Overlapping crop boxes (x0, y0, x1, y1) in [0,1] covering the frame: cols x rows windows."""
    bw = 1.0 / (cols - (cols - 1) * overlap) if cols > 1 else 1.0
    bh = 1.0 / (rows - (rows - 1) * overlap) if rows > 1 else 1.0
    out = []
    for r in range(rows):
        for c in range(cols):
            x0 = c * bw * (1 - overlap)
            y0 = r * bh * (1 - overlap)
            out.append((x0, y0, min(1.0, x0 + bw), min(1.0, y0 + bh)))
    return out


class VLEncoder:
    def __init__(self, spec: str = DEFAULT_MODEL, device: str | None = None, grid: tuple[int, int] = (4, 3),
                 overlap: float = 0.5, fp16: bool | None = None, text_device: str | None = "cpu"):
        import torch
        self.torch = torch
        self.spec = spec
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        kind, _, rest = spec.partition(":")
        if kind != "open_clip":
            raise ValueError(f"unsupported encoder spec {spec!r}")
        import open_clip
        arch, _, pre = rest.partition("/")
        model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=pre or None)
        model = model.eval()
        # The text tower only runs when the LLM sends new orders; keeping it on the CPU frees ~1 GB of VRAM
        # (SigLIP2's 256k-token vocabulary) for the LLM and the game itself.
        self.text_device = self.device
        if text_device and self.device != text_device and hasattr(model, "text") and hasattr(model, "visual"):
            model.visual.to(self.device)
            model.text.to(text_device)
            for n in ("logit_scale", "logit_bias"):
                if getattr(model, n, None) is not None:
                    getattr(model, n).data = getattr(model, n).data.to(self.device)
            self.text_device = text_device
        else:
            model.to(self.device)
        self.model = model
        self.tokenizer = open_clip.get_tokenizer(arch)
        # pull normalisation + input size out of the open_clip preprocess pipeline
        size = getattr(model.visual, "image_size", 224)
        self.size = size[0] if isinstance(size, (tuple, list)) else int(size)
        norm = [t for t in preprocess.transforms if t.__class__.__name__ == "Normalize"]
        mean = norm[0].mean if norm else (0.5, 0.5, 0.5)
        std = norm[0].std if norm else (0.5, 0.5, 0.5)
        self.mean = torch.tensor(mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=self.device).view(1, 3, 1, 1)
        self.logit_scale = float(model.logit_scale.exp().item()) if hasattr(model, "logit_scale") else 100.0
        self.logit_bias = float(model.logit_bias.item()) if getattr(model, "logit_bias", None) is not None else None
        # Pascal (sm_6x) runs fp16 math slowly: default to fp32 there
        cap = torch.cuda.get_device_capability() if self.device == "cuda" else (0, 0)
        self.fp16 = (cap[0] >= 7) if fp16 is None else fp16
        if self.fp16:
            self.model.visual.half() if self.text_device != self.device else self.model.half()
        self.boxes = crop_boxes(*grid, overlap) if grid else []
        self.grid = grid
        self._txt: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()
        self.dim = None

    # ------------------------------------------------------------------ text
    def text(self, statements: list[str]) -> np.ndarray:
        """Unit-norm text embeddings [T, D] (cached per string)."""
        missing = [s for s in dict.fromkeys(statements) if s not in self._txt]
        if missing:
            torch = self.torch
            with self._lock, torch.no_grad():
                tok = self.tokenizer(missing).to(self.text_device)
                e = self.model.encode_text(tok).float()
                e = torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
            for s, v in zip(missing, e):
                self._txt[s] = v
        return np.stack([self._txt[s] for s in statements]) if statements else np.zeros((0, self.dim or 1), np.float32)

    # ------------------------------------------------------------------ image
    def _batch(self, frame: np.ndarray):
        """Whole frame + crops, resized on the GPU. frame: HxWx3 uint8 RGB."""
        torch = self.torch
        x = torch.from_numpy(frame).to(self.device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        H, W = frame.shape[:2]
        S = self.size
        ims = [torch.nn.functional.interpolate(x, size=(S, S), mode="bilinear", antialias=True, align_corners=False)]
        for (x0, y0, x1, y1) in self.boxes:
            c = x[:, :, int(y0 * H):max(int(y0 * H) + 2, int(y1 * H)), int(x0 * W):max(int(x0 * W) + 2, int(x1 * W))]
            ims.append(torch.nn.functional.interpolate(c, size=(S, S), mode="bilinear", antialias=True,
                                                       align_corners=False))
        b = (torch.cat(ims, 0) - self.mean) / self.std
        return b.half() if self.fp16 else b

    def image(self, frame: np.ndarray) -> np.ndarray:
        """Unit-norm embeddings [1 + n_crops, D]: row 0 = whole frame, rows 1.. = crops (self.boxes order)."""
        torch = self.torch
        with self._lock, torch.no_grad():
            e = self.model.encode_image(self._batch(frame)).float()
            e = torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
        self.dim = e.shape[1]
        return e

    def images(self, frames: list[np.ndarray], crops: bool = False) -> np.ndarray:
        """Whole-frame embeddings for a list of frames (no crops unless crops=True) -> [N, D] or [N, 1+C, D]."""
        torch = self.torch
        out = []
        with self._lock, torch.no_grad():
            step = 4 if crops else 32                     # crops: 13 images per frame
            for i in range(0, len(frames), step):
                chunk = frames[i:i + step]
                if crops:
                    b = torch.cat([self._batch(f) for f in chunk], 0)
                else:
                    S = self.size
                    x = torch.from_numpy(np.stack(chunk)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
                    x = torch.nn.functional.interpolate(x, size=(S, S), mode="bilinear", antialias=True)
                    b = (x - self.mean) / self.std
                    b = b.half() if self.fp16 else b
                e = torch.nn.functional.normalize(self.model.encode_image(b).float(), dim=-1).cpu().numpy()
                out.append(e.reshape(len(chunk), -1, e.shape[-1]) if crops else e)
        self.dim = out[0].shape[-1]
        return np.concatenate(out, 0)

    # ------------------------------------------------------------------ dense (per-patch) embeddings
    def dense(self, frames, size: int | None = None):
        """Global + per-patch embeddings in the text space from ONE forward pass (no crops).

        For attention-pool (MAP) heads (SigLIP2, PE-Core): each patch token is pushed through the pool's value
        projection, output projection and MLP as if the pool attended only to it (MaskCLIP-style).
        Returns (global [B, D], patches [B, gh, gw, D]) unit-normalised."""
        torch = self.torch
        trunk = self.model.visual.trunk
        S = size or self.size
        if isinstance(frames, np.ndarray) and frames.ndim == 3:
            frames = [frames]
        x = torch.from_numpy(np.stack(frames)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        x = torch.nn.functional.interpolate(x, size=(S, S), mode="bilinear", antialias=True)
        x = (x - self.mean) / self.std
        x = x.half() if self.fp16 else x
        with self._lock, torch.no_grad():
            tok = trunk.forward_features(x)                       # [B, P+N, C] (after final norm)
            npre = getattr(trunk, "num_prefix_tokens", 0)
            g = trunk.forward_head(tok)
            g = self.model.visual.head(g) if len(self.model.visual.head) else g
            pt = tok[:, npre:]
            ap = trunk.attn_pool
            C = pt.shape[-1]
            v = ap.kv(pt)[..., C:]
            o = ap.proj(v)
            o = o + ap.mlp(ap.norm(o))
            o = trunk.fc_norm(o)
            o = trunk.head(o)
            o = self.model.visual.head(o) if len(self.model.visual.head) else o
            g = torch.nn.functional.normalize(g.float(), dim=-1)
            o = torch.nn.functional.normalize(o.float(), dim=-1)
        n = int(round(o.shape[1] ** 0.5))
        return g.cpu().numpy(), o.reshape(o.shape[0], n, n, -1).cpu().numpy()

    def bench(self, frame: np.ndarray, n: int = 30) -> float:
        for _ in range(3):
            self.image(frame)
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            self.image(frame)
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n * 1000

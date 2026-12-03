"""Frozen pretrained vision encoder (any timm model) -> patch tokens.

Backends: PyTorch eager, or ONNX Runtime (fp32; ~25% faster on this CPU under LLM load) when onnxruntime is
installed. The ONNX file is exported on first use to models/encoder_<name>_<res>.onnx. int8 quantization was
tested and rejected: barely faster, and it breaks the trained head (bal-acc 0.95 -> 0.70).
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_ENCODER = ("vit_pe_core_tiny_patch16_384.fb", 192)


class _Tokens(torch.nn.Module):
    def __init__(self, m, prefix):
        super().__init__()
        self.m, self.prefix = m, prefix

    def forward(self, x):
        f = self.m.forward_features(x)
        if f.ndim == 4:
            return f.flatten(2).transpose(1, 2)
        return f[:, self.prefix:]


class FrozenEncoder:
    def __init__(self, name: str = DEFAULT_ENCODER[0], res: int = DEFAULT_ENCODER[1], backend: str = "auto",
                 onnx_dir: str = "models"):
        import timm
        self.name, self.res = name, res
        kw = {"img_size": res} if name.startswith("vit_") else {}
        m = timm.create_model(name, pretrained=True, num_classes=0, **kw).eval()
        if hasattr(m, "reparameterize"):
            m.reparameterize()
        for p in m.parameters():
            p.requires_grad_(False)
        self.model = m
        cfg = timm.data.resolve_data_config({}, model=m)
        self.mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
        self.prefix = getattr(m, "num_prefix_tokens", 0)
        self.tokens = _Tokens(m, self.prefix).eval()
        self.sess = None
        self.backend = "torch"
        if backend in ("auto", "onnx"):
            try:
                import onnxruntime as ort
                path = os.path.join(onnx_dir, f"encoder_{name.split('.')[0]}_{res}.onnx")
                if not os.path.exists(path):
                    torch.onnx.export(self.tokens, (torch.zeros(1, 3, res, res),), path, input_names=["x"],
                                      output_names=["tokens"], opset_version=18, dynamo=False,
                                      dynamic_axes={"x": {0: "b"}, "tokens": {0: "b"}})
                so = ort.SessionOptions()
                so.intra_op_num_threads = torch.get_num_threads()
                so.inter_op_num_threads = 1
                self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
                self.backend = "onnx"
            except Exception:  # noqa: BLE001 - fall back to torch if onnxruntime is unavailable
                if backend == "onnx":
                    raise

    @torch.inference_mode()
    def __call__(self, frames: np.ndarray) -> torch.Tensor:
        """frames uint8 (B,H,W,3) or (H,W,3) -> tokens (B, N, C) float32."""
        if frames.ndim == 3:
            frames = frames[None]
        x = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float().div_(255.0)
        if x.shape[-1] != self.res or x.shape[-2] != self.res:
            x = F.interpolate(x, size=(self.res, self.res), mode="bilinear", antialias=True, align_corners=False)
        x = (x - self.mean) / self.std
        if self.sess is not None:
            return torch.from_numpy(self.sess.run(None, {"x": x.numpy()})[0])
        return self.tokens(x)

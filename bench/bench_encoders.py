"""Time candidate frozen vision encoders on this CPU (batch 1, the real-time case)."""
import sys, time, json, torch, timm
torch.set_grad_enabled(False)
CANDS = [
    ("mobilenetv4_conv_small.e2400_r224_in1k", 224),
    ("fastvit_mci0.apple_mclip2_dfndr2b", 256),
    ("fastvit_mci0.apple_mclip2_dfndr2b", 192),
    ("vit_pe_core_tiny_patch16_384.fb", 224),
    ("vit_pe_core_tiny_patch16_384.fb", 192),
    ("vit_small_patch16_dinov3.lvd1689m", 224),
    ("vit_small_patch16_dinov3.lvd1689m", 160),
]
rows = []
for name, res in CANDS:
    try:
        kw = {"img_size": res} if "vit_" in name and "fastvit" not in name else {}
        m = timm.create_model(name, pretrained=True, num_classes=0, **kw).eval()
        if hasattr(m, "reparameterize"):
            m.reparameterize()
        x = torch.randn(1, 3, res, res)
        nparam = sum(p.numel() for p in m.parameters()) / 1e6
        out = {}
        for nt in (1, 2):
            torch.set_num_threads(nt)
            for _ in range(3):
                f = m.forward_features(x)
            ts = []
            for _ in range(15):
                t0 = time.perf_counter(); f = m.forward_features(x); ts.append(time.perf_counter() - t0)
            ts.sort(); out[nt] = 1000 * ts[len(ts) // 2]
        r = dict(model=name, res=res, mparams=round(nparam, 1), feat=list(f.shape), ms_1t=round(out[1], 1), ms_2t=round(out[2], 1))
    except Exception as e:
        r = dict(model=name, res=res, error=str(e)[:200])
    rows.append(r); print(json.dumps(r), flush=True)
json.dump(rows, open("results/encoder_speed.json", "w"), indent=1)

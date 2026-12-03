"""Which frozen sentence encoder best maps unseen (held-out) phrasings onto the right fact?"""
import json, sys, time
sys.path.insert(0, ".")
import numpy as np, torch
torch.set_num_threads(1)
from games.tumble.facts import FACTS
from k0ntr0l.perception.text import TextEncoder
rows = []
for name in ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5", "sentence-transformers/paraphrase-MiniLM-L3-v2"]:
    te = TextEncoder(name)
    tr = [(k, p) for k, v in FACTS.items() for p in v["train"]]
    ho = [(k, p) for k, v in FACTS.items() for p in v["heldout"]]
    E = te.encode([p for _, p in tr]); H = te.encode([p for _, p in ho])
    S = H @ E.T
    pred = [tr[i][0] for i in S.argmax(1)]
    acc = np.mean([p == k for p, (k, _) in zip(pred, ho)])
    wrong = [(t, tr[S[j].argmax()][1]) for j, ((k, t), p) in enumerate(zip(ho, pred)) if p != k]
    te._cache.clear(); t0 = time.perf_counter(); te.encode([f"probe number {i}" for i in range(8)]); lat = (time.perf_counter() - t0) * 1000
    r = dict(model=name, heldout_nn_acc=round(float(acc), 3), n=len(ho), ms_per_8=round(lat, 1), mparams=round(sum(p.numel() for p in te.model.parameters())/1e6, 1), wrong=wrong[:12])
    rows.append(r); print(json.dumps(r), flush=True)
json.dump(rows, open("results/text_encoder.json", "w"), indent=1)

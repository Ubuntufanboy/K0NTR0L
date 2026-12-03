"""Benchmark an Ollama model on this machine: load time, TTFT, prefill tok/s, decode tok/s.

Usage: python bench/bench_llm.py [--model qwen3.5:0.8b] [--threads 2 4] [--reps 3]
"""
import argparse, json, time, urllib.request, statistics, platform, os

HOST = os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434")

def chat(model, messages, think, num_thread, num_predict, stream=True):
    body = {"model": model, "messages": messages, "stream": stream, "think": think,
            "options": {"num_thread": num_thread, "num_predict": num_predict, "temperature": 0.7, "seed": 1},
            "keep_alive": "10m"}
    req = urllib.request.Request(HOST + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); ttft = None; final = None; text = ""
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            if not line.strip():
                continue
            d = json.loads(line)
            m = d.get("message", {})
            piece = (m.get("content") or "") + (m.get("thinking") or "")
            if piece and ttft is None:
                ttft = time.perf_counter() - t0
            text += m.get("content") or ""
            if d.get("done"):
                final = d
    wall = time.perf_counter() - t0
    ns = 1e9
    return {
        "wall_s": wall, "ttft_s": ttft,
        "load_s": final.get("load_duration", 0) / ns,
        "prompt_tokens": final.get("prompt_eval_count", 0),
        "prefill_tps": final.get("prompt_eval_count", 0) / max(final.get("prompt_eval_duration", 1) / ns, 1e-9),
        "gen_tokens": final.get("eval_count", 0),
        "decode_tps": final.get("eval_count", 0) / max(final.get("eval_duration", 1) / ns, 1e-9),
        "text": text[:120],
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.5:0.8b")
    ap.add_argument("--threads", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default="results/llm_bench.json")
    a = ap.parse_args()
    filler = ("You are racing. Status: place 3/6, lap 2/3, item: rocket. Rival close behind. " * 12)
    short = [{"role": "user", "content": "Say hi in five words."}]
    long_ = [{"role": "system", "content": filler}, {"role": "user", "content": "Reply with a short JSON plan with keys drive, rules, note."}]
    print(f"machine: {platform.processor() or platform.machine()} | model {a.model}")
    # warm load
    chat(a.model, short, False, a.threads[0], 8)
    rows = []
    for nt in a.threads:
        for name, msgs, think, npred in [("short/no-think", short, False, 32), ("~600tok/no-think", long_, False, 96), ("short/think", short, True, 256)]:
            rs = []
            for i in range(a.reps):
                # vary the prompt slightly so the prefix cache cannot serve the whole prompt
                m = [dict(x) for x in msgs]; m[-1]["content"] += f" (#{i}{nt})"
                rs.append(chat(a.model, m, think, nt, npred))
            med = lambda k: statistics.median(r[k] for r in rs if r[k] is not None)
            row = dict(threads=nt, case=name, prompt_tokens=med("prompt_tokens"), ttft_s=med("ttft_s"),
                       prefill_tps=med("prefill_tps"), gen_tokens=med("gen_tokens"), decode_tps=med("decode_tps"), wall_s=med("wall_s"))
            rows.append(row)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    os.makedirs("results", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(rows, f, indent=1)

if __name__ == "__main__":
    main()

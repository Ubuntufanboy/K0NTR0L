"""Does Ollama reuse the KV/recurrent cache for (a) same system prefix + new tail, (b) append-only chat?"""
import json, time, urllib.request
HOST = "http://127.0.0.1:11434"
MODEL = "qwen3.5:0.8b"
SYS = ("You drive a kart in a race. You get a short report each turn and answer with a JSON plan. "
       "Skills: cruise, push, coast, follow, block. Rules fire automatically. Keep the plan short. " * 6)

def chat(msgs, npred=24):
    body = {"model": MODEL, "messages": msgs, "stream": False, "think": False,
            "options": {"num_thread": 2, "num_predict": npred, "temperature": 0.7}, "keep_alive": "10m"}
    req = urllib.request.Request(HOST + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); d = json.loads(urllib.request.urlopen(req, timeout=600).read()); w = time.perf_counter() - t0
    return d, w

def show(tag, d, w):
    print(f"{tag:28s} prompt={d.get('prompt_eval_count')} cached={d.get('prompt_eval_cached_count')} "
          f"prefill_s={d.get('prompt_eval_duration',0)/1e9:.2f} gen={d.get('eval_count')} wall={w:.2f}", flush=True)
    return d["message"]["content"]

# (a) same prefix, different tail
for i in range(3):
    d, w = chat([{"role": "system", "content": SYS}, {"role": "user", "content": f"Report {i}: place {i+2}/6, lap 1/3. Plan?"}])
    show(f"(a) same-prefix new-tail #{i}", d, w)
# (b) append-only conversation
msgs = [{"role": "system", "content": SYS}]
for i in range(4):
    msgs.append({"role": "user", "content": f"Report {i}: place {i+2}/6, lap {1+i//2}/3, rival behind. Plan?"})
    d, w = chat(msgs)
    reply = show(f"(b) append-only turn {i}", d, w)
    msgs.append({"role": "assistant", "content": reply})

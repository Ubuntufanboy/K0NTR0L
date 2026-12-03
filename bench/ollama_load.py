"""Keep Ollama busy (like a real System-2 loop) so System-1 timing is measured under realistic CPU contention."""
import json
import sys
import urllib.request

model = sys.argv[1] if len(sys.argv) > 1 else "qwen3.5:0.8b"
msgs = [{"role": "user", "content": "Describe a kart race in one long paragraph."}]
while True:
    body = {"model": model, "messages": msgs, "stream": False, "think": False,
            "options": {"num_thread": 2, "num_predict": 60}, "keep_alive": "30m"}
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=300).read()
    except Exception as e:  # noqa: BLE001
        print("load error", e, flush=True)

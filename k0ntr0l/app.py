"""K0NTR0L app: play any keyboard game captured by OBS.

    python -m k0ntr0l obs                       # check the OBS connection, list sources and windows
    python -m k0ntr0l new my_game.toml          # interactive plugin wizard (name, window, keys + descriptions)
    python -m k0ntr0l play my_game.toml -i "finish 3rd and use every item at once"
            [--source "Game Capture" | --window "SuperTuxKart"] [--llm ollama:qwen3.5:9b@127.0.0.1:11434]
            [--keyboard xtest|uinput] [--display :0] [--minutes 10] [--ui 8765]
    python -m k0ntr0l look my_game.toml "a car is right in front of me" "I am off the road"   # test K0NTR0L's eyes

While playing, a live dashboard runs on http://<host>:8765 (frame, what K0NTR0L sees, the LLM's orders, a STOP
button that releases every key). Ctrl+C also stops and releases all keys.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import threading
import time

DEFAULT_LLM = os.environ.get("K0NTR0L_LLM", "ollama:qwen3.5:9b@127.0.0.1:11434")


def _capture(plugin, a):
    from .capture.obs import OBSCapture
    kw = dict(host=a.obs_host, port=a.obs_port, password=a.obs_password, width=a.width)
    if a.source:
        return OBSCapture(source=a.source, **kw)
    if a.window or plugin.window:
        return OBSCapture(window=a.window or plugin.window, x_display=a.display, **kw)
    return OBSCapture(**kw)


def _keyboard(plugin, a):
    from .input import make_keyboard
    win = a.window or plugin.window
    if a.keyboard == "xtest":
        spec = "xtest:" + ",".join(p for p in [f"display={a.display}" if a.display else "", f"window={win}" if win else ""] if p)
    else:
        spec = a.keyboard
    return make_keyboard(spec, plugin.key_list())


def cmd_obs(a):
    from .capture.obs import OBS
    o = OBS(a.obs_host, a.obs_port, a.obs_password)
    print(o.version())
    print("current scene:", o.scene(), "| canvas", o.canvas())
    print("inputs:")
    for i in o.inputs():
        print(f"  {i['name']!r:40s} {i['kind']}")
    try:
        print("windows OBS can capture:")
        for label, _ in o.windows():
            print("  ", label)
    except Exception as e:
        print("  (could not list windows:", e, ")")


def cmd_new(a):
    print("K0NTR0L plugin wizard. A plugin is what the game's manual would tell a player.")
    name = input("Game name: ").strip()
    window = input("Window title (or part of it; blank to pick an OBS source at play time): ").strip()
    about = input("One sentence about the game (optional): ").strip()
    print("Keys: type one key per line as  key = what it does   (e.g.  space = jump). Empty line to finish.")
    keys = {}
    from .input.keys import canon
    while True:
        ln = input("  key = description: ").strip()
        if not ln:
            break
        if "=" not in ln:
            print("   use the form  key = description")
            continue
        k, d = (x.strip() for x in ln.split("=", 1))
        try:
            keys[canon(k)] = d
        except ValueError as e:
            print("  ", e)
    lines = [f'name = {json.dumps(name)}']
    if window:
        lines.append(f"window = {json.dumps(window)}")
    if about:
        lines.append(f"about = {json.dumps(about)}")
    lines.append("\n[keys]")
    lines += [f"{k if k.isidentifier() else json.dumps(k)} = {json.dumps(v)}" for k, v in keys.items()]
    open(a.path, "w").write("\n".join(lines) + "\n")
    print(f"wrote {a.path}. Try:  python -m k0ntr0l play {a.path} -i \"<your instruction>\"")


def cmd_look(a):
    from .perception.eyes import Eyes
    from .plugin import load_plugin
    plugin = load_plugin(a.plugin)
    cap = _capture(plugin, a).start()
    eyes = Eyes(plugin, encoder=a.encoder, ocr=True, motion=False)
    fid, frame, _ = cap.grab(timeout=5)
    print(f"frame {frame.shape}")
    for s, p in eyes.rank(frame, a.statements):
        print(f"  {p * 100:5.1f}%  {s}")
    st = eyes.ocr.read(frame)
    print("screen text:", st.joined())
    print("readouts:", st.readouts)
    cap.close()


class Dashboard:
    """Minimal live web view (stdlib only)."""

    PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>K0NTR0L live</title><style>
:root{--bg:#0f1115;--fg:#e8e8ea;--mut:#9aa0a6;--acc:#5eead4;--bad:#f87171;--card:#181b22}
body{background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,sans-serif;margin:0;padding:12px}
h1{font-size:18px;margin:0 0 8px} .row{display:flex;flex-wrap:wrap;gap:12px}
.card{background:var(--card);border-radius:8px;padding:10px;flex:1 1 320px;min-width:0}
img{width:100%;border-radius:6px;image-rendering:pixelated} pre{white-space:pre-wrap;margin:0;font-size:12px}
button{background:var(--bad);color:#fff;border:0;border-radius:6px;padding:8px 14px;font-weight:600;cursor:pointer}
button.go{background:var(--acc);color:#000} .mut{color:var(--mut)} input{width:100%;padding:6px;box-sizing:border-box}
</style></head><body><h1>K0NTR0L <span class="mut" id="hz"></span></h1>
<div class="row"><div class="card"><img id="f" src="/frame.jpg"><div style="margin-top:8px">
<button onclick="post('/stop')">STOP (release all keys)</button> <button class="go" onclick="post('/resume')">resume</button></div>
<p class="mut">Instruction</p><input id="ins" onchange="post('/instruction',this.value)"></div>
<div class="card"><pre id="state"></pre></div><div class="card"><pre id="llm"></pre></div></div>
<script>
function post(u,b){fetch(u,{method:'POST',body:b||''})}
async function tick(){try{const s=await (await fetch('/state.json')).json();
document.getElementById('hz').textContent=s.hz+' Hz · t='+s.t+'s'+(s.paused?' · STOPPED':'');
document.getElementById('state').textContent=s.text;document.getElementById('llm').textContent=s.llm;
const i=document.getElementById('ins'); if(document.activeElement!==i) i.value=s.instruction;
document.getElementById('f').src='/frame.jpg?'+Date.now();}catch(e){} setTimeout(tick,500)}
tick()</script></body></html>"""

    def __init__(self, k, strat, port: int):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        dash = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body, ctype):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path.startswith("/frame.jpg"):
                    from PIL import Image
                    f = k.frame
                    if f is None:
                        return self._send(404, b"", "text/plain")
                    buf = io.BytesIO()
                    Image.fromarray(f).save(buf, "JPEG", quality=70)
                    return self._send(200, buf.getvalue(), "image/jpeg")
                if self.path.startswith("/state.json"):
                    return self._send(200, json.dumps(dash.state()).encode(), "application/json")
                return self._send(200, Dashboard.PAGE.encode(), "text/html; charset=utf-8")

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n).decode() if n else ""
                if self.path == "/stop":
                    k.paused = True
                    k.ctrl.enabled = False
                    k.kb.release_all()
                elif self.path == "/resume":
                    k.paused = False
                    k.ctrl.enabled = True
                elif self.path == "/instruction" and strat is not None and body.strip():
                    strat.instruction = body.strip()
                self._send(200, b"ok", "text/plain")

        self.k, self.strat = k, strat
        self.srv = ThreadingHTTPServer(("0.0.0.0", port), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def state(self):
        k, s = self.k, self.strat
        pc = k.pc
        lines = [f"orders: {k.ctrl.plan.summary()}", f"keys down: {' '.join(sorted(k.kb.down)) or '-'}"]
        if pc is not None:
            lines.append(f"screen text: {pc.text}")
            lines.append("readouts: " + ", ".join(f"{a}={b:g}" for a, b in pc.readouts.items()))
            for st, p in sorted(pc.probs.items(), key=lambda x: -x[1]):
                lines.append(f"{p * 100:4.0f}% {st}")
            for th, (x, y, c) in pc.where.items():
                lines.append(f"where {th}: x={x:.2f} y={y:.2f} (conf {c:.2f})")
            if pc.me:
                lines.append(f"me: x={pc.me[0]:.2f} y={pc.me[1]:.2f}")
        llm = ""
        if s is not None:
            if s.thinking_since is not None:
                llm += f"LLM thinking for {k.now - s.thinking_since:.1f}s...\n\n"
            for t in reversed(s.turns[-6:]):
                llm += f"[{t['t']:.0f}s, {t['latency_s']}s] {t['plan']}\n  \"{t['say']}\"\n\n"
        return {"hz": round(k.hz_actual(), 1), "t": round(k.now), "paused": k.paused, "text": "\n".join(lines),
                "llm": llm, "instruction": s.instruction if s else ""}


def _wait_for_go(k):
    """--wait: everything is loaded and the first orders are made; press nothing until Enter on the terminal or
    'resume' on the dashboard. Lets a slow first LLM turn happen before the game is running."""
    go = threading.Event()
    if sys.stdin is not None and sys.stdin.isatty():
        threading.Thread(target=lambda: (sys.stdin.readline(), go.set()), daemon=True).start()
    print("READY. Get the game to where K0NTR0L should take over, then press Enter here "
          "(or click resume on the dashboard).", flush=True)
    while not go.is_set() and k.paused:
        time.sleep(0.05)
    k.paused, k.ctrl.enabled = False, True
    print("GO: K0NTR0L has the keys. Ctrl+C or STOP on the dashboard releases them.", flush=True)


def cmd_play(a):
    from .llm.backends import make_backend
    from .llm.strategist import Strategist
    from .perception.eyes import Eyes
    from .plugin import load_plugin
    from .runtime import K0NTR0L
    plugin = load_plugin(a.plugin)
    print(f"plugin: {plugin.name} | keys: {', '.join(plugin.keys)} | direction keys: {plugin.direction_keys()}")
    cap = _capture(plugin, a)
    print(f"capturing OBS source {cap.source!r}")
    kb = _keyboard(plugin, a)
    eyes = Eyes(plugin, encoder=a.encoder)
    print(f"eyes: {eyes.enc.spec} on {eyes.enc.device}")
    k = K0NTR0L(plugin, cap, kb, eyes)
    strat = Strategist(make_backend(a.llm), plugin, a.instruction)
    dash = Dashboard(k, strat, a.ui) if a.ui else None
    if dash:
        print(f"dashboard: http://0.0.0.0:{a.ui}")
    if a.wait:
        k.paused, k.ctrl.enabled = True, False        # look and plan, but press nothing until "go"
    k.start()
    try:
        rec = strat.turn(k, briefing=True)
        print(f"[orders] {rec.get('plan')}  \"{rec.get('say')}\"", flush=True)
        if a.wait:
            _wait_for_go(k)
        end = time.time() + a.minutes * 60 if a.minutes else None
        n_seen = len(strat.turns)
        strat.start(k, until=lambda: end is not None and time.time() > end)
        while end is None or time.time() < end:
            time.sleep(1.0)
            while len(strat.turns) > n_seen:
                t = strat.turns[n_seen]
                n_seen += 1
                print(f"[{t['t']:.0f}s, LLM {t['latency_s']}s] {t['plan']}  \"{t['say']}\"", flush=True)
    except KeyboardInterrupt:
        print("stopping...")
    finally:
        strat.stop()
        k.stop()
        cap.close()
        eyes.close()
        if a.save:
            json.dump({"plugin": plugin.to_dict(), "instruction": a.instruction, "turns": strat.turns},
                      open(a.save, "w"), indent=1, default=str)
        print("all keys released.")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="k0ntr0l", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--obs-host", default=os.environ.get("K0NTR0L_OBS_HOST", "127.0.0.1"))
        p.add_argument("--obs-port", type=int, default=int(os.environ.get("K0NTR0L_OBS_PORT", 4455)))
        p.add_argument("--obs-password", default=None)
        p.add_argument("--source", default=None, help="OBS input to capture (default: the plugin's window)")
        p.add_argument("--window", default=None, help="window title to capture and focus")
        p.add_argument("--display", default=os.environ.get("DISPLAY"), help="X display of the game")
        p.add_argument("--width", type=int, default=640, help="capture width (OBS scales before sending)")
        p.add_argument("--encoder", default=None)

    p = sub.add_parser("obs", help="check the OBS connection")
    common(p)
    p = sub.add_parser("new", help="create a plugin file interactively")
    p.add_argument("path")
    p = sub.add_parser("look", help="score statements on the current frame")
    p.add_argument("plugin")
    p.add_argument("statements", nargs="+")
    common(p)
    p = sub.add_parser("play", help="play a game")
    p.add_argument("plugin")
    p.add_argument("-i", "--instruction", required=True)
    p.add_argument("--llm", default=DEFAULT_LLM)
    p.add_argument("--keyboard", default="xtest", help="xtest | uinput | log")
    p.add_argument("--minutes", type=float, default=0)
    p.add_argument("--ui", type=int, default=8765, help="dashboard port (0 = off)")
    p.add_argument("--save", default=None, help="write the LLM turns to this JSON file at the end")
    p.add_argument("--wait", action="store_true",
                   help="load everything and make the first orders, then wait for Enter (or dashboard resume) "
                        "before pressing any key")
    common(p)
    a = ap.parse_args(argv)
    {"obs": cmd_obs, "new": cmd_new, "look": cmd_look, "play": cmd_play}[a.cmd](a)


if __name__ == "__main__":
    main()

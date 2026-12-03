#!/bin/sh
# Bring up everything K0NTR0L needs on a headless Linux box (no one logged in), as systemd --user units:
#   :99  virtual display for the GAME (+ a tiny EWMH helper so window capture/focus work)
#   :98  virtual display for OBS's own window (keeps OBS's UI out of the game screen)
#   OBS  with obs-websocket enabled, capturing :99 (K0NTR0L creates the capture source itself)
#   Ollama (user-space, port 11435) for the LLM
# Usage: scripts/headless_up.sh        then run your game with DISPLAY=:99 and `python -m k0ntr0l play ...`
#        scripts/headless_down.sh      stops everything
# On a normal logged-in desktop you need none of this: start OBS and the game yourself.
set -e
HERE=$(cd "$(dirname "$0")/.." && pwd)
PY=$HERE/.venv/bin/python
GAME_DISPLAY=${GAME_DISPLAY:-:99}
OBS_DISPLAY=${OBS_DISPLAY:-:98}
SIZE=${SIZE:-1920x1080}
OLLAMA=${OLLAMA:-$HOME/opt/ollama/bin/ollama}

unit_up() {   # name, command...
  name=$1; shift
  if systemctl --user is-active -q "$name"; then echo "  $name already running"; return; fi
  systemctl --user reset-failed "$name" 2>/dev/null || true
  systemd-run --user --unit="$name" --working-directory="$HERE" "$@" >/dev/null && echo "  started $name"
}

echo "K0NTR0L headless bring-up"
unit_up k0-xvfb /usr/bin/Xvfb "$GAME_DISPLAY" -screen 0 "${SIZE}x24" -nolisten tcp +extension GLX +extension RANDR +extension Composite
sleep 1
unit_up k0-ewmh "$PY" -m k0ntr0l.display ewmh --display "$GAME_DISPLAY"
unit_up k0-xvfb-obs /usr/bin/Xvfb "$OBS_DISPLAY" -screen 0 1280x720x24 -nolisten tcp +extension GLX
sleep 1
# OBS: obs-websocket must be enabled (Tools > WebSocket Server Settings, or plugin_config/obs-websocket/config.json)
OBS_CMD=/usr/bin/obs
unit_up k0-obs --setenv=DISPLAY="$OBS_DISPLAY" "$OBS_CMD"
if [ -x "$OLLAMA" ]; then
  unit_up k0-ollama --setenv=OLLAMA_HOST=127.0.0.1:11435 --setenv=OLLAMA_MODELS="$HOME/opt/ollama/models" \
      --setenv=OLLAMA_FLASH_ATTENTION=1 --setenv=OLLAMA_NUM_PARALLEL=1 --setenv=OLLAMA_MAX_LOADED_MODELS=1 \
      --setenv=OLLAMA_KEEP_ALIVE=60m "$OLLAMA" serve
fi
echo "waiting for obs-websocket..."
for i in $(seq 1 30); do
  if "$PY" -c "from k0ntr0l.capture.obs import OBS; print(OBS().version())" 2>/dev/null; then break; fi
  sleep 1
done
echo "ready: run games with DISPLAY=$GAME_DISPLAY; K0NTR0L:"
echo "  K0NTR0L_LLM=ollama:qwen3.5:9b@127.0.0.1:11435 $PY -m k0ntr0l play <plugin.toml> --display $GAME_DISPLAY -i \"...\""

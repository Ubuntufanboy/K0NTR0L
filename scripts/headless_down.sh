#!/bin/sh
# Stop everything scripts/headless_up.sh started (releases the GPU too).
for u in k0-obs k0-ewmh k0-xvfb k0-xvfb-obs k0-ollama; do
  systemctl --user stop "$u" 2>/dev/null && echo "stopped $u"
done

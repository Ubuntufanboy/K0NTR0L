"""XTest keyboard: synthesizes key events inside the X server (works on real X11 sessions and on Xvfb).

Games see ordinary KeyPress/KeyRelease events for the focused window. If `window` is given, the first top-level window
whose title contains that text is given input focus before every burst of events (cheap; keeps focus even when no window
manager is running, e.g. on Xvfb).
"""
from __future__ import annotations

import time

from Xlib import X, XK, display as xdisplay
from Xlib.ext import xtest

from . import Keyboard
from .keys import x_keysym


def window_title(d, w) -> str:
    """_NET_WM_NAME (UTF-8, what SDL/Qt/GTK set) falling back to WM_NAME."""
    try:
        p = w.get_full_property(d.intern_atom("_NET_WM_NAME"), 0)
        if p and p.value:
            v = p.value
            return v.decode("utf-8", "ignore") if isinstance(v, bytes) else str(v)
    except Exception:
        pass
    n = w.get_wm_name() or ""
    return n.decode("utf-8", "ignore") if isinstance(n, bytes) else n


def list_windows(d) -> list:
    """(window, title, class) of every mapped application window at any depth. A reparenting window manager
    (Budgie/Mutter, KWin, ...) puts each app window inside a frame window, so the root's own children are frames."""
    out, stack = [], list(reversed(d.screen().root.query_tree().children))
    while stack:
        w = stack.pop()
        try:
            name = window_title(d, w)
            if name:
                cls = w.get_wm_class()
                if w.get_attributes().map_state == X.IsViewable:
                    out.append((w, name, cls[-1] if cls else ""))
                continue                      # an app's own child windows are not separate windows
            stack.extend(reversed(w.query_tree().children))
        except Exception:
            continue
    return out


def find_window(d, title_part: str, wait_s: float = 0.0):
    """Depth-first search for a mapped window whose title contains title_part (case-insensitive).
    wait_s > 0: keep looking that long (a game may still be creating its window)."""
    end = time.perf_counter() + wait_s
    while True:
        w = _find_window(d, title_part)
        if w is not None or time.perf_counter() >= end:
            return w
        time.sleep(0.2)


def _find_window(d, title_part: str):
    want = title_part.lower()
    stack = [d.screen().root]
    while stack:
        w = stack.pop()
        try:
            name = window_title(d, w)
            if want in name.lower() and w.get_attributes().map_state == X.IsViewable:
                return w
            stack.extend(w.query_tree().children)
        except Exception:
            continue
    return None


class XTestKeyboard(Keyboard):
    name = "xtest"

    def __init__(self, keys=None, display: str | None = None, window: str | None = None):
        super().__init__(keys)
        self.d = xdisplay.Display(display)
        if not self.d.has_extension("XTEST"):
            raise RuntimeError("X server has no XTEST extension")
        self.window_title, self.window, self._focus_t = window, None, 0.0
        self._codes: dict[str, int] = {}

    def _code(self, key: str) -> int:
        if key not in self._codes:
            sym = XK.string_to_keysym(x_keysym(key))
            code = self.d.keysym_to_keycode(sym)
            if not code:
                raise ValueError(f"no keycode for {key}")
            self._codes[key] = code
        return self._codes[key]

    def focus(self):
        if not self.window_title:
            return
        now = time.perf_counter()
        if self.window is None or now - self._focus_t > 2.0:
            self.window = find_window(self.d, self.window_title) or self.window
            self._focus_t = now
        if self.window is not None:
            try:
                self.window.set_input_focus(X.RevertToParent, X.CurrentTime)
            except Exception:
                self.window = None

    def _press(self, key):
        if not self.down:
            self.focus()
        xtest.fake_input(self.d, X.KeyPress, self._code(key))

    def _release(self, key):
        xtest.fake_input(self.d, X.KeyRelease, self._code(key))

    def _flush(self):
        self.d.sync()

    def close(self):
        super().close()
        try:
            self.d.close()
        except Exception:
            pass

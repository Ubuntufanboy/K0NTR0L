"""Direct X11 capture (no OBS): grabs a window's screen rectangle with mss. Useful for quick tests; OBS is the default."""
from __future__ import annotations

import numpy as np

from . import Capture


class X11Capture(Capture):
    name = "x11"

    def __init__(self, window: str | None = None, display: str | None = None, max_fps: float = 60.0, width=None):
        super().__init__(float(max_fps))
        import mss
        from Xlib import display as xdisplay
        from ..input.xtest import find_window
        self.mss = None
        self._mss_mod, self.display_name = mss, display
        d = xdisplay.Display(display)
        root = d.screen().root
        if window:
            w = find_window(d, window)
            if w is None:
                raise RuntimeError(f"no X window containing {window!r}")
            g = w.get_geometry()
            pos = w.translate_coords(root, 0, 0)
            self.box = {"left": -pos.x, "top": -pos.y, "width": g.width, "height": g.height}
        else:
            g = root.get_geometry()
            self.box = {"left": 0, "top": 0, "width": g.width, "height": g.height}
        d.close()
        self.width = int(width) if width else None

    def _read(self):
        if self.mss is None:                       # mss handles are per-thread
            self.mss = self._mss_mod.mss(display=self.display_name) if self.display_name else self._mss_mod.mss()
        img = np.asarray(self.mss.grab(self.box))[:, :, 2::-1]
        if self.width and img.shape[1] != self.width:
            from PIL import Image
            h = round(img.shape[0] * self.width / img.shape[1])
            img = np.asarray(Image.fromarray(img).resize((self.width, h), Image.BILINEAR))
        return np.ascontiguousarray(img)

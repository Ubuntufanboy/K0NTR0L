"""OBS capture through the obs-websocket plugin (bundled with OBS Studio 28+; enable it in Tools > WebSocket Server).

K0NTR0L asks OBS for screenshots of one source (usually a Window/Game Capture of the game) as fast as OBS returns them.
OBS does the capturing, cropping and scaling, so anything OBS can capture K0NTR0L can play.

Password lookup order: argument, $K0NTR0L_OBS_PASSWORD, OBS's own obs-websocket config file (same machine only).
"""
from __future__ import annotations

import base64
import io
import json
import os
import platform
import time

import numpy as np
from PIL import Image

from . import Capture

OBS_WS_CONFIG = os.path.expanduser("~/.config/obs-studio/plugin_config/obs-websocket/config.json")

# Window-capture input kinds per platform and the settings key that selects the window.
WINDOW_KINDS = {"Linux": ("xcomposite_input", "capture_window"), "Windows": ("window_capture", "window"),
                "Darwin": ("screen_capture", "window")}
SCREEN_KINDS = {"Linux": "xshm_input_v2", "Windows": "monitor_capture", "Darwin": "screen_capture"}


def obs_password(password: str | None = None) -> str | None:
    if password:
        return password
    if os.environ.get("K0NTR0L_OBS_PASSWORD"):
        return os.environ["K0NTR0L_OBS_PASSWORD"]
    try:
        cfg = json.load(open(OBS_WS_CONFIG))
        if cfg.get("auth_required", True):
            return cfg.get("server_password")
    except Exception:
        pass
    return None


def x11_window_setting(title: str, x_display: str | None = None) -> str:
    """OBS xcomposite 'capture_window' value ("<id>\\r\\n<name>\\r\\n<class>") for the first window whose title contains
    `title`. OBS must run on the same X display (default $DISPLAY)."""
    from Xlib import display as xdisplay
    from ..input.xtest import find_window, window_title
    d = xdisplay.Display(x_display)
    try:
        w = find_window(d, title, wait_s=8.0)
        if w is None:
            raise RuntimeError(f"no X window whose title contains {title!r} on {x_display or os.environ.get('DISPLAY')}")
        name = window_title(d, w) or title
        cls = (w.get_wm_class() or ("", ""))[-1]
        g = w.get_geometry()
        print(f"K0NTR0L: capturing window {name!r} (class {cls!r}, {g.width}x{g.height})", flush=True)
        return f"{w.id}\r\n{name}\r\n{cls}"
    finally:
        d.close()


class OBS:
    """Thin control wrapper: list sources, create a window capture for a game, read the canvas size."""

    def __init__(self, host="127.0.0.1", port=4455, password=None, timeout=5):
        import obsws_python as obsws
        self.host, self.port = host, int(port)
        self.cl = obsws.ReqClient(host=host, port=self.port, password=obs_password(password), timeout=timeout)

    def version(self) -> str:
        v = self.cl.get_version()
        return f"OBS {v.obs_version}, obs-websocket {v.obs_web_socket_version}"

    def scene(self) -> str:
        return self.cl.get_current_program_scene().current_program_scene_name

    def inputs(self) -> list[dict]:
        return [{"name": i["inputName"], "kind": i["inputKind"]} for i in self.cl.get_input_list().inputs]

    def canvas(self) -> tuple[int, int]:
        v = self.cl.get_video_settings()
        return v.base_width, v.base_height

    def windows(self, kind: str | None = None) -> list[tuple[str, str]]:
        """(label, value) of every window OBS can capture (uses a temporary window-capture input)."""
        kind, prop = WINDOW_KINDS.get(platform.system(), WINDOW_KINDS["Linux"]) if kind is None else (kind, "capture_window")
        if kind == "xcomposite_input":                     # see ensure_window_capture: list via Xlib instead
            from Xlib import display as xdisplay
            from ..input.xtest import list_windows
            d = xdisplay.Display()
            out = [(f"[{cls}] {nm}", f"{w.id}\r\n{nm}\r\n{cls}") for w, nm, cls in list_windows(d) if cls]
            d.close()
            return out
        name = "__k0ntr0l_probe__"
        try:
            self.cl.create_input(self.scene(), name, kind, {}, False)
            items = self.cl.get_input_properties_list_property_items(name, prop).property_items
            return [(i["itemName"], i["itemValue"]) for i in items if i.get("itemEnabled", True)]
        finally:
            try:
                self.cl.remove_input(name)
            except Exception:
                pass

    def ensure_window_capture(self, title: str, name: str = "K0NTR0L Game", fit: bool = True,
                              x_display: str | None = None, method: str = "auto") -> str:
        """Create (or retarget) an OBS input that captures the window whose title contains `title`.

        method: "window" (XComposite / Window Capture), "crop" (Linux: XSHM screen capture of `x_display`, cropped to
        the window - works on headless Xvfb where XComposite's EGL path fails and OBS can live on another display),
        "auto": window capture, falling back to crop if it only yields black frames (Linux).
        """
        kind, prop = WINDOW_KINDS.get(platform.system(), WINDOW_KINDS["Linux"])
        if kind == "xcomposite_input" and method == "auto":
            if kind not in self.cl.get_input_kind_list(False).input_kinds:   # OBS disables it without an EWMH WM
                method = "crop"
        if name in {i["name"] for i in self.inputs()}:
            self.cl.remove_input(name)                    # never reuse a stale source (old crop rectangle / window)
            time.sleep(0.2)
        if kind == "xcomposite_input" and method == "crop":
            return self.ensure_crop_capture(title, name, x_display, fit)
        if kind == "xcomposite_input":
            # Build the setting ourselves: OBS 32's GetInputPropertiesListPropertyItems for xcomposite can abort OBS
            # (null std::string), so never ask OBS for its window list on Linux.
            value = x11_window_setting(title, x_display)
        else:
            if name not in {i["name"] for i in self.inputs()}:
                self.cl.create_input(self.scene(), name, kind, {}, True)
            items = self.cl.get_input_properties_list_property_items(name, prop).property_items
            match = [i for i in items if title.lower() in i["itemName"].lower()]
            if not match:
                raise RuntimeError(f"OBS sees no window containing {title!r}; windows: {[i['itemName'] for i in items]}")
            value = match[0]["itemValue"]
        if name not in {i["name"] for i in self.inputs()}:
            self.cl.create_input(self.scene(), name, kind, {prop: value}, True)
        settings = {prop: value}
        if kind == "xcomposite_input":
            settings.update({"show_cursor": False, "include_border": False, "exclude_alpha": True})
        self.cl.set_input_settings(name, settings, True)
        if fit:
            self.fit_to_canvas(name)
        if kind == "xcomposite_input" and method == "auto":
            time.sleep(0.6)
            img = self.screenshot(name, 64, 48, "png")
            if img.max() == 0:                          # XComposite unusable here (e.g. Xvfb + EGL): crop instead
                self.cl.remove_input(name)
                return self.ensure_crop_capture(title, name, x_display, fit)
        return name

    def ensure_crop_capture(self, title: str, name: str = "K0NTR0L Game", x_display: str | None = None,
                            fit: bool = True) -> str:
        """XSHM capture of the X display holding the window, cropped to the window's rectangle."""
        from Xlib import display as xdisplay
        from ..input.xtest import find_window
        disp = x_display or os.environ.get("DISPLAY") or ":0"
        d = xdisplay.Display(disp)
        try:
            w = find_window(d, title, wait_s=8.0)
            if w is None:
                raise RuntimeError(f"no X window whose title contains {title!r} on {disp}")
            root = d.screen().root
            g, rg = w.get_geometry(), root.get_geometry()
            from ..input.xtest import window_title as _wt
            print(f"K0NTR0L: capturing window {_wt(d, w)!r} (class {(w.get_wm_class() or ('', ''))[-1]!r}, "
                  f"{g.width}x{g.height}) via screen crop", flush=True)
            pos = w.translate_coords(root, 0, 0)
            x, y = -pos.x, -pos.y
            if x < 0 or y < 0 or x + g.width > rg.width or y + g.height > rg.height:
                # partly off-screen (no window manager on a virtual display): screen capture would miss it
                w.configure(x=0, y=0)
                d.sync()
                time.sleep(0.3)
                g = w.get_geometry()
                pos = w.translate_coords(root, 0, 0)
                x, y = -pos.x, -pos.y
        finally:
            d.close()
        settings = {"show_cursor": False, "advanced": True, "server": disp, "screen": 0,
                    "cut_left": max(0, x), "cut_top": max(0, y),
                    "cut_right": max(0, rg.width - x - g.width), "cut_bot": max(0, rg.height - y - g.height)}
        kind = SCREEN_KINDS["Linux"]
        if name in {i["name"] for i in self.inputs()}:
            self.cl.remove_input(name)
            time.sleep(0.2)
        self.cl.create_input(self.scene(), name, kind, settings, True)
        if fit:
            self.fit_to_canvas(name)
        return name

    def ensure_screen_capture(self, name: str = "K0NTR0L Screen") -> str:
        kind = SCREEN_KINDS.get(platform.system(), "xshm_input")
        if name not in {i["name"] for i in self.inputs()}:
            self.cl.create_input(self.scene(), name, kind, {"show_cursor": False}, True)
        return name

    def fit_to_canvas(self, name: str):
        try:
            scene = self.scene()
            item = self.cl.get_scene_item_id(scene, name).scene_item_id
            w, h = self.canvas()
            self.cl.set_scene_item_transform(scene, item, {"boundsType": "OBS_BOUNDS_SCALE_INNER", "boundsWidth": w,
                                                            "boundsHeight": h, "positionX": 0, "positionY": 0})
        except Exception:
            pass

    def source_size(self, name: str) -> tuple[int, int] | None:
        try:
            scene = self.scene()
            item = self.cl.get_scene_item_id(scene, name).scene_item_id
            t = self.cl.get_scene_item_transform(scene, item).scene_item_transform
            return int(t["sourceWidth"]), int(t["sourceHeight"])
        except Exception:
            return None

    def screenshot(self, name: str, width: int | None = None, height: int | None = None, fmt: str = "jpg",
                   quality: int = 85) -> np.ndarray:
        r = self.cl.get_source_screenshot(name, fmt, width, height, quality)
        data = r.image_data
        raw = base64.b64decode(data[data.index(",") + 1:])
        return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))

    def close(self):
        try:
            self.cl.disconnect()
        except Exception:
            pass


class OBSCapture(Capture):
    """Newest-frame capture of one OBS source. `source` defaults to the first window capture in the current scene.

    width/height: size OBS scales the screenshot to before encoding (smaller = faster). If only width is given,
    height follows the source's aspect ratio.
    """
    name = "obs"

    def __init__(self, source: str | None = None, host="127.0.0.1", port=4455, password=None, width=None,
                 height=None, fmt="jpg", quality=85, max_fps=60.0, window: str | None = None,
                 method: str = "auto", x_display: str | None = None):
        super().__init__(float(max_fps))
        self.obs = OBS(host, port, password)
        if window and not source:
            source = self.obs.ensure_window_capture(window, method=method, x_display=x_display)
        if not source:
            caps = [i["name"] for i in self.obs.inputs()
                    if i["kind"] in ("xcomposite_input", "window_capture", "game_capture", "xshm_input",
                                     "monitor_capture", "screen_capture", "pipewire-window-capture-source")]
            if not caps:
                raise RuntimeError("no capture source in OBS; pass source=<name> or window=<title>")
            source = caps[0]
        self.source, self.fmt, self.quality = source, fmt, int(quality)
        self.width = int(width) if width else None
        self.height = int(height) if height else None
        if self.width and not self.height:
            size = self.obs.source_size(source)
            if size and size[0] > 0:
                self.height = max(2, round(self.width * size[1] / size[0]))

    def _read(self):
        return self.obs.screenshot(self.source, self.width, self.height, self.fmt, self.quality)

    def close(self):
        super().close()
        self.obs.close()

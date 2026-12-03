"""uinput keyboard: a kernel-level virtual keyboard (python-evdev). Works under X11 and Wayland and for games that read
raw input devices. Needs write access to /dev/uinput, e.g. a udev rule:

    KERNEL=="uinput", SUBSYSTEM=="misc", TAG+="uaccess", OPTIONS+="static_node=uinput"

(or `sudo setfacl -m u:$USER:rw /dev/uinput` for the current boot). Events go to whatever window has focus on the
seat's real display server, so this backend does not work for Xvfb virtual displays (use XTest there).
"""
from __future__ import annotations

from . import Keyboard
from .keys import EVDEV, evdev_code


class UInputKeyboard(Keyboard):
    name = "uinput"

    def __init__(self, keys=None):
        super().__init__(keys)
        from evdev import UInput, ecodes
        self.ecodes = ecodes
        names = set(EVDEV.values()) | {f"KEY_{c}" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"}
        codes = sorted(getattr(ecodes, n) for n in names if hasattr(ecodes, n))
        self.ui = UInput({ecodes.EV_KEY: codes}, name="k0ntr0l-virtual-keyboard")

    def _code(self, key):
        return getattr(self.ecodes, evdev_code(key))

    def _press(self, key):
        self.ui.write(self.ecodes.EV_KEY, self._code(key), 1)

    def _release(self, key):
        self.ui.write(self.ecodes.EV_KEY, self._code(key), 0)

    def _flush(self):
        self.ui.syn()

    def close(self):
        super().close()
        try:
            self.ui.close()
        except Exception:
            pass

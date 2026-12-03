"""Headless displays for running games + OBS on a machine nobody is logged into.

    python -m k0ntr0l.display start --display :99 --size 1280x720     # Xvfb + minimal EWMH helper
    python -m k0ntr0l.display ewmh --display :99                      # only the helper (Xvfb already running)

OBS's Window Capture (XComposite) refuses to work without an EWMH window manager. The helper is not a window
manager: it only publishes the root-window properties EWMH clients look for (_NET_SUPPORTING_WM_CHECK,
_NET_CLIENT_LIST, _NET_ACTIVE_WINDOW) and keeps the client list current, which is all OBS needs.
On a normal desktop session none of this is needed.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time


def ewmh_helper(display: str | None = None):
    from Xlib import X, Xatom, display as xdisplay
    from .input.xtest import window_title
    d = xdisplay.Display(display)
    root = d.screen().root
    A = lambda n: d.intern_atom(n)
    NET_SUPPORTED, NET_CHECK, NET_CLIENTS = A("_NET_SUPPORTED"), A("_NET_SUPPORTING_WM_CHECK"), A("_NET_CLIENT_LIST")
    NET_ACTIVE, NET_NAME, UTF8 = A("_NET_ACTIVE_WINDOW"), A("_NET_WM_NAME"), A("UTF8_STRING")
    NET_STACK = A("_NET_CLIENT_LIST_STACKING")
    check = root.create_window(-10, -10, 1, 1, 0, X.CopyFromParent)
    for w in (root, check):
        w.change_property(NET_CHECK, Xatom.WINDOW, 32, [check.id])
    check.change_property(NET_NAME, UTF8, 8, b"k0ntr0l-ewmh")
    root.change_property(NET_SUPPORTED, Xatom.ATOM, 32, [NET_SUPPORTED, NET_CHECK, NET_CLIENTS, NET_ACTIVE, NET_NAME,
                                                         NET_STACK])
    root.change_attributes(event_mask=X.SubstructureNotifyMask)

    def refresh():
        ids = []
        for w in root.query_tree().children:
            try:
                # OBS's XComposite code crashes on windows without a name or class: list only proper app windows
                if (w.id != check.id and w.get_attributes().map_state == X.IsViewable and window_title(d, w)
                        and w.get_wm_class()):
                    ids.append(w.id)
            except Exception:
                pass
        root.change_property(NET_CLIENTS, Xatom.WINDOW, 32, ids)
        root.change_property(NET_STACK, Xatom.WINDOW, 32, ids)
        if ids:
            root.change_property(NET_ACTIVE, Xatom.WINDOW, 32, [ids[-1]])
        d.flush()

    refresh()
    print(f"ewmh helper running on {display or os.environ.get('DISPLAY')}", flush=True)
    while True:
        ev = d.next_event()
        if ev.type in (X.MapNotify, X.UnmapNotify, X.DestroyNotify, X.CreateNotify, X.ReparentNotify):
            refresh()


def start(display=":99", size="1280x720"):
    """Start Xvfb (unless running) and the EWMH helper as detached processes. Returns the display name."""
    num = display.lstrip(":")
    if not os.path.exists(f"/tmp/.X11-unix/X{num}"):
        xvfb = shutil.which("Xvfb") or "/usr/bin/Xvfb"
        subprocess.Popen([xvfb, display, "-screen", "0", f"{size}x24", "-nolisten", "tcp", "+extension", "GLX",
                          "+extension", "RANDR", "+extension", "Composite"], start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(50):
            if os.path.exists(f"/tmp/.X11-unix/X{num}"):
                break
            time.sleep(0.1)
    subprocess.Popen([sys.executable, "-m", "k0ntr0l.display", "ewmh", "--display", display], start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return display


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["start", "ewmh"])
    ap.add_argument("--display", default=":99")
    ap.add_argument("--size", default="1280x720")
    a = ap.parse_args()
    if a.cmd == "ewmh":
        ewmh_helper(a.display)
    else:
        print(start(a.display, a.size))


if __name__ == "__main__":
    main()

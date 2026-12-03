"""Check K0NTR0L's capture + keyboard path against a wine window (bench/d3d9_wine/keytest.exe running):
OBS window capture must return a non-black frame, and XTest key taps must reach the window.
    python -m bench.d3d9_wine.capture_keys_check "K0 keytest" --display :0
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from k0ntr0l.capture.obs import OBSCapture
from k0ntr0l.input import make_keyboard


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("window")
    ap.add_argument("--display", default=":0")
    ap.add_argument("--keys", default="left,right,up,down,space,z,enter,ctrl")
    ap.add_argument("--save", default=None, help="write the captured frame to this PNG")
    a = ap.parse_args()
    cap = OBSCapture(window=a.window, x_display=a.display, width=640).start()
    fid, frame, _ = cap.grab(timeout=8)
    print(f"capture: frame {frame.shape}, mean {frame.mean():.1f}, std {frame.std():.1f}")
    if a.save:
        from PIL import Image
        Image.fromarray(frame).save(a.save)
    keys = a.keys.split(",")
    kb = make_keyboard(f"xtest:display={a.display},window={a.window}", keys)
    for k in keys:
        kb.tap(k, 0.12)
        time.sleep(0.4)
    # while a key is held the test window turns yellow: the capture should see that too
    kb.set({"space"})
    time.sleep(0.5)
    fid, held, _ = cap.grab(newer_than=fid, timeout=3)
    kb.release_all()
    yellow = (held[..., 0].astype(int) > 180) & (held[..., 2].astype(int) < 80)
    print(f"capture while a key is held: {yellow.mean() * 100:.0f}% yellow pixels")
    cap.close()
    print("sent:", keys)


if __name__ == "__main__":
    main()

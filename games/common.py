"""Shared helpers for the K0NTR0L test games (rendering text with PIL: pygame.font is broken on some Python builds)."""
from __future__ import annotations

import os

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

_FONTS: dict = {}
_CACHE: dict = {}


def font(size: int):
    if size not in _FONTS:
        _FONTS[size] = ImageFont.load_default(size)
    return _FONTS[size]


def text(txt: str, size: int, color=(255, 255, 255), shadow=(0, 0, 0)) -> "pygame.Surface":
    """Render text to a pygame surface (cached). A 1-px shadow keeps HUD text readable on any background."""
    key = (txt, size, color, shadow)
    s = _CACHE.get(key)
    if s is None:
        f = font(size)
        l, t, r, b = f.getbbox(txt)
        w, h = r + 2, b + 2
        img = Image.new("RGBA", (max(w, 1), max(h, 1)), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        if shadow is not None:
            d.text((1, 1), txt, font=f, fill=shadow + (255,))
        d.text((0, 0), txt, font=f, fill=tuple(color) + (255,))
        s = pygame.image.frombytes(img.tobytes(), img.size, "RGBA")
        if len(_CACHE) > 4000:
            _CACHE.clear()
        _CACHE[key] = s
    return s


def blit_center(dst, surf, cx, cy):
    dst.blit(surf, (int(cx - surf.get_width() / 2), int(cy - surf.get_height() / 2)))


def to_array(surf) -> np.ndarray:
    return pygame.surfarray.array3d(surf).swapaxes(0, 1).copy()


def init_headless():
    if not pygame.get_init():
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        pygame.init()


ORD = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th", 5: "5th", 6: "6th", 7: "7th", 8: "8th"}

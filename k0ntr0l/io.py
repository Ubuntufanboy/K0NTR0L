"""Game I/O for K0NTR0L: the ONLY channel between K0NTR0L and a game is pixels in, buttons out.

SharedMemoryGameIO talks to any game process that publishes frames into a shared-memory block and reads a
button block (see games/tumble/server.py for the producer side). A screen-capture + virtual-gamepad backend
would implement the same three methods for off-the-shelf games.
"""
from __future__ import annotations

from multiprocessing import shared_memory
from typing import Protocol

import numpy as np

HEADER = 16  # int64 frame counter + int64 flags (bit0 = running, bit1 = finished)


class GameIO(Protocol):
    def grab(self) -> tuple[int, np.ndarray]: ...
    def press(self, buttons: dict[str, bool]) -> None: ...
    def running(self) -> bool: ...


class SharedMemoryGameIO:
    def __init__(self, frame_name: str, button_name: str, frame_shape: tuple[int, int, int], buttons: list[str]):
        self.fshm = shared_memory.SharedMemory(name=frame_name)
        self.bshm = shared_memory.SharedMemory(name=button_name)
        self.shape = frame_shape
        self.hdr = np.ndarray((2,), np.int64, buffer=self.fshm.buf[:HEADER])
        self.frame = np.ndarray(frame_shape, np.uint8, buffer=self.fshm.buf[HEADER:HEADER + int(np.prod(frame_shape))])
        self.btn = np.ndarray((len(buttons),), np.uint8, buffer=self.bshm.buf[:len(buttons)])
        self.buttons = buttons

    def grab(self) -> tuple[int, np.ndarray]:
        # copy-then-check to avoid torn frames
        for _ in range(3):
            n0 = int(self.hdr[0])
            img = self.frame.copy()
            if int(self.hdr[0]) == n0:
                return n0, img
        return n0, img

    def press(self, buttons: dict[str, bool]) -> None:
        for i, b in enumerate(self.buttons):
            self.btn[i] = 1 if buttons.get(b) else 0

    def running(self) -> bool:
        return bool(int(self.hdr[1]) & 1)

    def finished(self) -> bool:
        return bool(int(self.hdr[1]) & 2)

    def close(self):
        del self.hdr, self.frame, self.btn
        self.fshm.close()
        self.bshm.close()

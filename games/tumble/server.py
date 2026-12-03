"""Run Turbo Tumble in its own process on the wall clock (30 Hz physics), publishing frames to shared memory.

K0NTR0L only ever sees the shared-memory frame and writes the shared-memory buttons. The judge (eval harness)
receives the privileged event log through a pipe after the race; that never reaches K0NTR0L or the LLM.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
import uuid
from multiprocessing import shared_memory

import numpy as np

BUTTONS = ["left", "right", "accel", "brake", "item"]
FRAME_SHAPE = (256, 256, 3)
HEADER = 16


def _child(conn, fname, bname, seed, countdown, com_skill, time_limit, render_hz, display, laps, cpus):
    os.environ.setdefault("SDL_VIDEODRIVER", "x11" if display else "dummy")
    if cpus:
        os.sched_setaffinity(0, set(cpus))
    from .game import DT, TumbleGame

    fshm = shared_memory.SharedMemory(name=fname)
    bshm = shared_memory.SharedMemory(name=bname)
    hdr = np.ndarray((2,), np.int64, buffer=fshm.buf[:HEADER])
    frame = np.ndarray(FRAME_SHAPE, np.uint8, buffer=fshm.buf[HEADER:HEADER + int(np.prod(FRAME_SHAPE))])
    btn = np.ndarray((len(BUTTONS),), np.uint8, buffer=bshm.buf[:len(BUTTONS)])
    g = TumbleGame(seed=seed, countdown=countdown, com_skill=com_skill, time_limit=time_limit, laps=laps)
    screen = None
    if display:
        import pygame
        screen = pygame.display.set_mode((512, 512))
        pygame.display.set_caption(f"Turbo Tumble (seed {seed}) - driven by K0NTR0L")

    def publish():
        img = g.frame()
        frame[:] = img
        hdr[0] += 1
        if screen is not None:
            import pygame
            pygame.event.pump()
            surf = pygame.surfarray.make_surface(img.swapaxes(0, 1))
            screen.blit(pygame.transform.scale(surf, (512, 512)), (0, 0))
            pygame.display.flip()

    publish()
    hdr[1] = 1
    conn.send("ready")
    # wait for GO (keep publishing the grid so K0NTR0L can look at the start)
    while not conn.poll(0.1):
        publish()
    assert conn.recv() == "go"
    every = max(1, int(round(1.0 / (DT * render_hz))))
    hist = []
    nxt = time.perf_counter()
    lag_ticks = 0
    while not g.done:
        b = {name: bool(btn[i]) for i, name in enumerate(BUTTONS)}
        g.step(player_buttons=b)
        if g.tick % 15 == 0:
            pl = g.places()
            hist.append((round(g.t, 2), pl[0], g.cars[0].lap, g.cars[0].item))
        nxt += DT
        now = time.perf_counter()
        if g.tick % every == 0:
            if now < nxt + 0.05:          # skip rendering only if badly behind schedule
                publish()
            else:
                lag_ticks += 1
        slack = nxt - time.perf_counter()
        if slack > 0:
            time.sleep(slack)
        if conn.poll():
            if conn.recv() == "stop":
                g._end("stopped")
    publish()
    hdr[1] = 2
    conn.send({"result": g.result, "events": g.events, "history": hist, "seed": seed,
               "track_len": g.track.length, "lag_frames": lag_ticks})
    time.sleep(0.2)
    fshm.close()
    bshm.close()


class GameServer:
    def __init__(self, seed: int, countdown: float = 3.0, com_skill=(0.80, 0.93), time_limit: float = 200.0,
                 render_hz: float = 15.0, display: bool = False, laps: int = 3, cpus: list[int] | None = None):
        self.args = (seed, countdown, com_skill, time_limit, render_hz, display, laps, cpus)
        tag = uuid.uuid4().hex[:8]
        self.frame_name, self.button_name = f"tumble_f_{tag}", f"tumble_b_{tag}"
        self.fshm = shared_memory.SharedMemory(name=self.frame_name, create=True, size=HEADER + int(np.prod(FRAME_SHAPE)))
        self.bshm = shared_memory.SharedMemory(name=self.button_name, create=True, size=16)
        np.ndarray((2,), np.int64, buffer=self.fshm.buf[:HEADER])[:] = 0
        np.ndarray((16,), np.uint8, buffer=self.bshm.buf[:16])[:] = 0
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_child, args=(child, self.frame_name, self.button_name, *self.args), daemon=True)

    def start(self):
        self.proc.start()
        assert self.conn.recv() == "ready"
        return self

    def go(self):
        self.conn.send("go")

    def result(self, timeout: float = 400.0) -> dict | None:
        if self.conn.poll(timeout):
            return self.conn.recv()
        return None

    def stop(self):
        try:
            self.conn.send("stop")
        except Exception:
            pass

    def close(self):
        if self.proc.is_alive():
            self.proc.join(timeout=2)
            if self.proc.is_alive():
                self.proc.terminate()
        for s in (self.fshm, self.bshm):
            try:
                s.close()
                s.unlink()
            except Exception:
                pass

"""Only one TADPro at a time does work that two would spoil for each other: making the standing reports, joining videos
and deleting their pieces, writing the settings. Two windows can be open, the expert tools run as a
program of their own, and a command can run beside them.

The lock is on a small file next to what it protects. It goes by itself when its program ends, also after a crash, so
nobody is ever left waiting for a program that is gone; the file itself may stay and means nothing.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path


class Busy(RuntimeError):
    """Another TADPro (a second window, the expert tools, a command) is doing this right now."""


def _take(h) -> None:
    h.seek(0)
    if sys.platform == "win32":
        import msvcrt

        msvcrt.locking(h.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _give_back(h) -> None:
    if sys.platform == "win32":
        import msvcrt

        h.seek(0)
        msvcrt.locking(h.fileno(), msvcrt.LK_UNLCK, 1)


@contextmanager
def alone(lock_file: str | Path, message: str, wait: float = 0.0):
    """Hold `lock_file` while the block runs. Busy(message) when another program still has it after `wait` seconds."""
    f = Path(lock_file)
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, "a+b") as h:
        end = time.monotonic() + wait
        while True:
            try:
                _take(h)
                break
            except OSError as e:
                if time.monotonic() >= end:
                    raise Busy(message) from e
                time.sleep(0.05)
        try:
            yield
        finally:
            _give_back(h)


class Alone:
    """The same for work whose steps call each other (joining a session, joining one recording, deleting its pieces):
    `with lock:` inside `with lock:` in the same thread is fine."""

    def __init__(self, lock_file, message: str):
        self.file, self.message = lock_file, message  # lock_file: a function that gives the path
        self._here, self._held = threading.RLock(), []

    def __enter__(self):
        if not self._here.acquire(blocking=False):  # another thread of this program
            raise Busy(self.message)
        try:
            lock = None if self._held else alone(self.file(), self.message)
            if lock is not None:
                lock.__enter__()
        except BaseException:
            self._here.release()
            raise
        self._held.append(lock)
        return self

    def __exit__(self, *what):
        try:
            lock = self._held.pop()
            if lock is not None:
                lock.__exit__(*what)
        finally:
            self._here.release()
        return False


def write_whole(path: str | Path, text: str) -> None:
    """Write a small file so that it is always the earlier one or the new one, never half: a full disk, a power cut or
    a program that ends while writing cannot leave it empty or cut off."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as h:
            h.write(text)
            h.flush()
            os.fsync(h.fileno())
        for wait in (0.05, 0.2, 0.5, 1.0, None):  # Windows refuses it for a moment while another program reads it
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if wait is None:
                    raise
                time.sleep(wait)
    finally:
        tmp.unlink(missing_ok=True)

"""Leaving a process that has threads, without losing what they were saying or aborting on the way out.

CPython kills daemon threads rather than waiting for them, and finalises the interpreter as it does: it flushes
stdout, and a lock held by a daemon thread mid-`print()` is not something it will wait for at that point - the
flush reports `Fatal Python error: _enter_buffered_busy: ... possibly due to daemon threads` and aborts. So an
orderly stop that returns with one of its threads still talking either loses that thread's last lines or takes an
abort on the way out, and the difference between the two is a scheduling accident.
"""
from __future__ import annotations

import os
import sys
import threading
import time

# What an exit waits for the threads of its own process. Long enough for a thread to write what it already has and
# notice it is done; short enough that one stuck thread cannot turn a stop into a hang.
JOIN_S = 3.0


def daemon_threads() -> list[threading.Thread]:
    """The threads this interpreter will kill rather than wait for, besides the caller."""
    here = threading.current_thread()
    return [t for t in threading.enumerate() if t is not here and t.daemon]


def join_daemons(seconds: float) -> list[threading.Thread]:
    """Wait up to `seconds` in total for them; -> the ones still running when the wait ran out."""
    threads, left = daemon_threads(), []
    deadline = time.monotonic() + seconds
    for t in threads:
        t.join(max(0.0, deadline - time.monotonic()))
        if t.is_alive():
            left.append(t)
    return left


def leave(rc: int = 0, limit: float = JOIN_S) -> None:
    """End the process, keeping what its threads had left to say. Never returns.

    With every thread finished, this is an ordinary exit: the buffers are flushed and the interpreter shuts down the
    way it would anyway. With one still running there is no safe way through finalisation - flushing stdout can wait
    on a lock that thread holds forever, and not flushing it is what aborts - so the buffered text goes: everything
    the server prints itself is printed with `flush=True`, and a hang or an abort is worth more than a last line.
    """
    if join_daemons(limit):
        os._exit(rc)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (OSError, ValueError):
            pass
    sys.exit(rc)

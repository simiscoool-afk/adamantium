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

# What an exit waits for the threads of its own process. A thread that is merely mid-`print()`, or that has one line
# left before it notices the server stopped, is a few milliseconds behind; the bound is kept low because a real
# server always has threads that outlive the stop on purpose (the engine anchor, waiting on its queue so a killed
# server takes its engine with it; the engine-log tail, polling a file), and their wait is the stop's own delay.
JOIN_S = 0.5


def daemon_threads() -> list[threading.Thread]:
    """The threads this interpreter will kill rather than wait for, besides the caller."""
    here = threading.current_thread()
    return [t for t in threading.enumerate() if t is not here and t.daemon]


def join_daemons(seconds: float) -> list[threading.Thread]:
    """Wait up to `seconds` in total for them; -> the ones still running when the wait ran out.

    A Ctrl+C that lands during the wait ends the wait rather than the exit: the stop has already been asked for and
    answered by the time this runs, and SIGINT is not one of the signals the server ignores. Letting it raise here
    would print a traceback over a clean stop and leave by the interpreter's own code instead of the one asked for.
    """
    threads = daemon_threads()
    deadline = time.monotonic() + seconds
    try:
        for t in threads:
            t.join(max(0.0, deadline - time.monotonic()))
    except KeyboardInterrupt:
        pass
    return [t for t in threads if t.is_alive()]


def leave(rc: int = 0, limit: float = JOIN_S) -> None:
    """End the process, keeping what its threads had left to say. Never returns.

    With every thread finished this is an ordinary exit: buffers flushed, the interpreter shutting down the way it
    would anyway. With one still running there is no safe way through finalisation - flushing stdout can wait forever
    on a lock that thread holds - so the buffered text goes: the server prints its own lines with `flush=True`, and
    a hang or an abort costs more than a last line. A running server usually takes that second path, because the
    engine anchor and the engine-log tail outlive the stop on purpose. What is given up is finalisation's atexit
    callbacks and its joins of non-daemon threads: this process registers one atexit callback, `logging.shutdown`,
    which flushes the logging handlers, and the server creates none - its warnings go through the stdlib's
    last-resort stderr handler, the stream flushed above - and every thread still alive here is a daemon, the closers
    having ended the engines, the sockets and the temp dirs before this was called.
    """
    if join_daemons(limit):
        os._exit(rc)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (OSError, ValueError):
            pass
    sys.exit(rc)

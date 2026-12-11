"""Recent server and engine output for GET /api/logs: LogBuffer, TeeStream, and tail_file with its start/stop pair."""
from __future__ import annotations

import collections
import os
import re
import threading
import time
import uuid

from serve.util.loglevel import ERR, WARN, LevelReader

CAPACITY = 2000
MAX_LINE = 2000
ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
SERVER_PREFIX = "[server] "


class LogBuffer:
    """A thread-safe ring of the last CAPACITY lines with rising ids."""

    def __init__(self, capacity: int = CAPACITY):
        self.lock = threading.Lock()
        self.lines: collections.deque = collections.deque(maxlen=capacity)
        self.last = 0
        self.readers: dict[str, LevelReader] = {}      # per source: a traceback spans lines
        self.instance_id = uuid.uuid4().hex            # this process's logs; a new one after a restart
        self.clients = threading.BoundedSemaphore(8)   # live /api/logs/stream readers

    def add(self, src: str, text: str) -> None:
        """Add each non-empty line of `text` (ANSI codes removed, long lines cut) from source `src`. A line's level is
        read from its marker (serve/util/loglevel.py); a `[server] ` prefix is dropped after that."""
        now = round(time.time(), 3)
        for raw in ANSI.sub("", text or "").splitlines():
            msg = raw.rstrip()[:MAX_LINE]
            if not msg.strip():
                continue
            with self.lock:
                lvl = self.readers.setdefault(src, LevelReader()).read(msg)
                self.last += 1
                self.lines.append({"id": self.last, "t": now, "src": src, "lvl": lvl,
                                   "msg": msg.removeprefix(SERVER_PREFIX)})

    def since(self, after_id: int = 0, limit: int = 500) -> tuple[list[dict], int]:
        """Return (the newest `limit` lines above `after_id`, oldest first; the newest id)."""
        with self.lock:
            fresh = [dict(x) for x in self.lines if x["id"] > after_id]
            last = self.last
        return (fresh[-limit:] if limit > 0 else []), last


    def snapshot(self, after: int | None, limit: int, instance: str | None = None) -> dict:
        """The cursor a log stream follows: page forward without skipping lines, and notice a restart.

        `reset` says the reader's place is from another server (a new process, or an id ahead of ours, which can only
        mean it read a different ring); it starts over. `dropped` says the ring already rolled past that id, so the
        reader missed lines it will never get back — said once, rather than silently serving a shorter list.
        """
        with self.lock:
            reset = (instance is not None and instance != self.instance_id) or \
                (after is not None and after > self.last)
            if reset:
                after = None
            dropped = after is not None and bool(self.lines) and after < self.lines[0]["id"] - 1
            lines = list(self.lines)
            lines = lines[-limit:] if after is None else [x for x in lines if x["id"] > after][:limit]
            return {"lines": [dict(x) for x in lines], "last": self.last,
                    "next": lines[-1]["id"] if lines else self.last,
                    "instance_id": self.instance_id, "reset": reset, "dropped": dropped}


class TeeStream:
    """Wraps sys.stdout/stderr: passes everything through and adds each complete line to the buffer as `src`."""

    def __init__(self, stream, buffer: LogBuffer, src: str):
        self._stream, self._buffer, self._src = stream, buffer, src
        self._partial = ""
        self._lock = threading.Lock()

    def write(self, text):
        n = self._stream.write(text)
        if isinstance(text, str):
            with self._lock:
                self._partial += text
                *done, self._partial = self._partial.split("\n")
            for line in done:
                self._buffer.add(self._src, line)
        return n

    def __getattr__(self, name):
        return getattr(self._stream, name)


class ColorStream:
    """Wraps a terminal stream: error lines are red and warning lines yellow, by the markers of serve/util/loglevel.py.
    Off a terminal, or with NO_COLOR set, the stream is returned unwrapped. Text that moves the cursor (escape
    codes, carriage returns) is passed through at once so in-place redraws keep working."""

    RED, YELLOW, RESET = "\x1b[31m", "\x1b[33m", "\x1b[0m"

    @classmethod
    def wrap(cls, stream):
        try:
            tty = stream.isatty()
        except (AttributeError, ValueError):
            tty = False
        return cls(stream) if tty and not os.environ.get("NO_COLOR") else stream

    def __init__(self, stream):
        self._stream = stream
        self._partial = ""
        self._lock = threading.Lock()
        self._reader = LevelReader()

    def paint(self, line: str) -> str:
        lvl = self._reader.read(ANSI.sub("", line))
        color = self.RED if lvl == ERR else self.YELLOW if lvl == WARN else ""
        return color + line + self.RESET if color else line

    def write(self, text):
        if not isinstance(text, str):
            return self._stream.write(text)
        with self._lock:
            *done, rest = (self._partial + text).split("\n")
            self._partial = ""
            if "\x1b" in rest or "\r" in rest:        # a redraw in progress: no waiting for its newline
                done.append(rest)
                out = "\n".join(self.paint(x) if i < len(done) - 1 else x for i, x in enumerate(done))
            else:
                self._partial = rest
                out = "".join(self.paint(x) + "\n" for x in done)
            if out:
                self._stream.write(out)
        return len(text)

    def flush(self):
        with self._lock:
            if self._partial:
                self._stream.write(self._partial)
                self._partial = ""
        self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def tail_file(buffer: LogBuffer, path: str, src: str = "eng", poll_s: float = 0.25,
              stop: threading.Event | None = None, pos: int | None = None) -> None:
    """Follow a file from `pos` (its end, when none is given), adding complete lines to the buffer; waits for a
    missing file and rereads a shrunk one from the start.

    `stop`, when given, ends the tail: the event's own wait replaces the sleep, so a stop is noticed at once instead
    of up to `poll_s` later, and the file is drained once more on the way out so a line written just before the stop
    is logged rather than lost with the thread. With no flag the loop runs until its process ends.

    `pos` is a parameter rather than something read here because of the gap between asking for a tail and this
    thread first running: whoever asks knows where the file ended at that moment, and anything appended since then
    has to be ahead of the tail, not behind a position the scheduler got to late."""
    if pos is None:
        try:
            pos = os.path.getsize(path)
        except OSError:
            pos = 0
    partial = b""

    def drain() -> bool:
        """One read pass; -> whether it read anything, which is what decides whether to wait."""
        nonlocal pos, partial
        try:
            size = os.path.getsize(path)
            if size < pos:
                pos, partial = 0, b""
            if size > pos:
                with open(path, "rb") as f:
                    f.seek(pos)
                    data = f.read(min(size - pos, 1 << 20))
                pos += len(data)
                *done, partial = (partial + data).split(b"\n")
                for line in done:
                    buffer.add(src, line.decode("utf-8", "replace"))
                return True
        except OSError:
            pass
        return False

    while stop is None or not stop.is_set():
        while drain():                # a busy engine: keep reading rather than polling at an interval
            pass
        if stop is None:
            time.sleep(poll_s)
        elif stop.wait(poll_s):
            break
    while drain():                    # the last pass: what arrived before the stop is still delivered
        pass


def start_tail(buffer: LogBuffer, path: str, src: str = "eng",
               poll_s: float = 0.25) -> tuple[threading.Event, threading.Thread]:
    """Run `tail_file` on a daemon thread the caller can actually end; -> (the stop flag, the thread).

    The thread is named: an exit that leaves tailers behind should say `log-tail` in a thread listing rather than
    `Thread-1`.

    The starting position is taken here, before the thread exists. Taken inside it, the tail would follow from
    wherever the file had grown to by the time the scheduler got round, and every line the engine wrote in between -
    its goodbye among them - would be behind the tail: the stop would report no stuck tailer over an empty buffer."""
    try:
        pos = os.path.getsize(path)
    except OSError:
        pos = 0
    stop = threading.Event()
    th = threading.Thread(target=tail_file, args=(buffer, path, src, poll_s),
                          kwargs={"stop": stop, "pos": pos}, daemon=True, name="log-tail")
    th.start()
    return stop, th


def stop_tail(stop: threading.Event, th, timeout: float = 2.0) -> bool:
    """Ask the tail to end and wait a moment for it; -> whether it finished.

    Waiting is capped by `timeout` and a second Ctrl+C is absorbed: a log tailer is never a reason for a stop to keep
    going, and an interrupt raised here would skip the stop's own goodbye line. The thread drains the file on the way
    out, so the engine's last lines are in the buffer before this returns."""
    stop.set()
    try:
        th.join(timeout)
    except (KeyboardInterrupt, RuntimeError):      # forced stop, or a thread that never started
        pass
    return not th.is_alive()

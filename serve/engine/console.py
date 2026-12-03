"""The engine's console line (``XSLOT``) and what ``/slots`` shows of it.

The engine writes these on its protocol channel only after the server sends ``STATS``; the counts are the slot's current
or last engine run, from its start (``src/program/serve/console_stats.hpp``):

    XSLOT <slot> <windows> <tokens> <hits> <lookups> <offloaded> <files> <accepted>/<offered>,...

The window's shape and the derived figures (acceptance by draft position, the expert split, tokens per window per
second, the lookup rates) follow upstream's ``serve/engine/console.py``, so the fields land under the names the web
console already reads (``accept_pos``, ``accept_hist``, ``hit``, ``drafts_accepted`` / ``drafts_offered``).

Two of upstream's three lines are deliberately not carried here, because this fork's engine writes neither: ``XMAP``
(the expert map's sample - there is no sampled expert map to read) and ``XGAP`` (the decode-gap warning - no
``decode_gaps.hpp`` here). Each arrives with the engine feature that produces it, and its parser with it; a parser for
a line no code writes would only hide the day one of them stops being sent.
"""
from __future__ import annotations

import collections
import threading
import time

LINES = ("XSLOT ",)
HISTORY = 60            # seconds of tokens-per-window kept per slot
RATE_SPAN_S = 2.0       # the lookup rates are over the lines of the last seconds
STALE_S = 2.5           # no line for this long: no window runs (a prompt read, or idle), the rates are 0

COUNTS = ("windows", "tokens", "hits", "lookups", "offloaded", "files")


def parse_xslot(line: str) -> tuple[int, dict] | None:
    """An XSLOT line as (slot, counts); None when it is not one."""
    f = line.split()
    if len(f) < 9 or f[0] != "XSLOT":
        return None
    try:
        counts = dict(zip(COUNTS, (int(x) for x in f[2:8])))
        accept = [] if f[8] == "-" else [tuple(int(v) for v in p.split("/")) for p in f[8].split(",")]
        return int(f[1]), {**counts, "accept": accept}
    except ValueError:
        return None


class ConsoleLines:
    """The latest XSLOT counts of each slot, and the recent deltas behind their rates."""

    def __init__(self, clock=time.time):
        self.clock = clock
        self.lock = threading.Lock()
        self.slots: dict[int, dict] = {}
        self.runs: dict[int, collections.deque] = {}        # slot -> (start time, its latest counts) per engine run
        self.deltas: dict[int, collections.deque] = {}      # slot -> (time, d counts)
        self.per_s: dict[int, collections.deque] = {}       # slot -> (second, d tokens, d windows)
        self.seen = False                                   # any console line at all (so a reader can tell None from 0)

    def feed(self, line: str) -> bool:
        """Take an XSLOT line; False for any other line (the caller keeps routing those)."""
        if not line.startswith(LINES):
            return False
        self.seen = True
        now = self.clock()
        got = parse_xslot(line)
        if got is not None:
            self._slot(got[0], got[1], now)
        return True

    def _slot(self, b: int, c: dict, now: float) -> None:
        with self.lock:
            prev = self.slots.get(b)
            # an engine run starts from zero: its first line counts from there
            runs = self.runs.setdefault(b, collections.deque(maxlen=16))
            if prev is None or c["windows"] < prev["windows"]:
                prev = dict.fromkeys(COUNTS, 0)
                runs.append((now, c))
            else:
                runs[-1] = (runs[-1][0], c)
            d = {k: c[k] - prev[k] for k in COUNTS}
            self.slots[b] = c
            self.deltas.setdefault(b, collections.deque(maxlen=16)).append((now, d))
            if d["windows"] > 0:
                q = self.per_s.setdefault(b, collections.deque(maxlen=HISTORY * 3))
                sec = int(now)
                if q and q[-1][0] == sec:                    # one second's lines add up to one sample
                    _, t, w = q[-1]
                    q[-1] = (sec, t + d["tokens"], w + d["windows"])
                else:
                    q.append((sec, d["tokens"], d["windows"]))

    def slot(self, b: int, since: float | None = None) -> dict:
        """Slot ``b``'s console fields: acceptance by draft position and its own expert split over the engine runs that
        started at ``since`` (a request may take several: theirs are added up; None: the last run), tokens per window a
        second and the lookup rates; each None when the engine sent nothing for it."""
        now = self.clock()
        with self.lock:
            runs = list(self.runs.get(b) or [])
            deltas = list(self.deltas.get(b) or [])
            per_s = list(self.per_s.get(b) or [])
        # a request with no run of its own yet (still waiting or reading) has no figures: not the slot's last request's
        mine = [r for t, r in runs if t >= since] if since is not None else [r for _, r in runs[-1:]]
        if not mine:
            return {"accept_pos": None, "accept_hist": None, "hit": None}
        c = {k: sum(r[k] for r in mine) for k in COUNTS}
        n = max(len(r["accept"]) for r in mine)
        c["accept"] = [tuple(sum(r["accept"][j][i] for r in mine if j < len(r["accept"])) for i in (0, 1))
                       for j in range(n)]
        accept = [round(a / o, 3) for a, o in c["accept"] if o > 0] or None
        by_sec = {s: t / w for s, t, w in per_s if w > 0}
        last = int(now)
        hist = [round(by_sec[s], 2) if s in by_sec else None for s in range(last - HISTORY + 1, last + 1)]
        out = {"accept_pos": accept, "accept_hist": hist if any(v is not None for v in hist) else None,
               "hit": self._hit(c, deltas, now)}
        if c["accept"]:     # the drafts a window offers count at each position they reach: their sum is all of them
            out["drafts_accepted"] = sum(a for a, _ in c["accept"])
            out["drafts_offered"] = sum(o for _, o in c["accept"])
        return out

    @staticmethod
    def _hit(c: dict, deltas: list, now: float) -> dict | None:
        routed = c["lookups"] + c["offloaded"]
        if routed <= 0:
            return None                         # a dense model, or no window yet
        cpu = c["lookups"] - c["hits"]
        out = {"vram": round(c["hits"] / routed, 3), "peer": round(c["offloaded"] / routed, 3),
               "cpu": round(cpu / routed, 3), "lookups_s": None, "peer_s": None, "ram_s": None}
        recent = [(t, d) for t, d in deltas if now - t <= RATE_SPAN_S]
        if deltas and now - deltas[-1][0] > STALE_S:
            out.update(lookups_s=0, peer_s=0, ram_s=0)          # the slot's windows stopped
        elif len(recent) >= 2:
            span = recent[-1][0] - recent[0][0]
            if span > 0:
                d = {k: sum(x[1][k] for x in recent[1:]) for k in ("hits", "lookups", "offloaded")}
                out.update(lookups_s=round((d["lookups"] + d["offloaded"]) / span),
                           peer_s=round(d["offloaded"] / span), ram_s=round((d["lookups"] - d["hits"]) / span))
        return out

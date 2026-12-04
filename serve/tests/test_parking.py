"""The pieces of model parking that stand alone: the budget books, the driver's process checkpoint, and who holds
which GPU's memory. The router's use of them - parking a model it switches away from instead of ending it - comes with
the wiring, so nothing here is called by the server yet.

`Books` is upstream's, taken with `serve/parking.py`. `Suspend` and `WhoHolds` are this fork's: both modules talk to a
library that a test machine may not have, so their refusal paths are the behaviour that matters, and each is tested
against a stub instead of a driver.
"""
from __future__ import annotations

import ctypes
import io
import json
import sys
import threading
import time
import unittest
from unittest import mock

from serve.engine import suspend
from serve.engine.errors import EngineDied
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.parking import ModelCache
from serve.router import Router
from serve.service import Service
from serve.tests.test_router import TEMPLATE, Base, SwapEngine
from serve.util import vram
from serve.util.text import ByteTokenizer


class Books(unittest.TestCase):
    def test_a_budget_below_one_mib_is_refused(self):
        with self.assertRaises(ValueError):
            ModelCache(0)

    def test_what_fits_evicts_nothing(self):
        c = ModelCache(1000)
        c.add("a", 400)
        self.assertEqual(c.eviction_for(600), [])
        self.assertEqual(c.total_mib(), 400)

    def test_the_least_recently_used_goes_first_and_only_as_many_as_needed(self):
        c = ModelCache(1000)
        for k, mib in (("a", 300), ("b", 300), ("c", 300)):
            c.add(k, mib)
        self.assertEqual(c.eviction_for(200), ["a"])
        self.assertEqual(c.eviction_for(500), ["a", "b"])
        self.assertEqual(c.eviction_for(1000), ["a", "b", "c"])

    def test_parking_again_makes_it_the_most_recent(self):
        c = ModelCache(1000)
        c.add("a", 300)
        c.add("b", 300)
        c.add("a", 350)
        self.assertEqual(c.keys(), ["b", "a"])
        self.assertEqual(c.total_mib(), 650)

    def test_more_than_the_budget_never_fits(self):
        c = ModelCache(1000)
        c.add("a", 100)
        self.assertIsNone(c.eviction_for(1001))
        self.assertEqual(c.eviction_for(1000), ["a"])

    def test_taking_a_model_returns_what_it_held(self):
        c = ModelCache(1000)
        c.add("a", 300)
        self.assertEqual(c.take("a"), 300)
        self.assertNotIn("a", c)
        self.assertEqual(c.total_mib(), 0)

    def test_over_budget_names_the_oldest_until_it_fits(self):
        c = ModelCache(1000)
        for k, mib in (("a", 500), ("b", 500), ("c", 500)):
            c.add(k, mib)
        self.assertEqual(c.over_budget(), ["a"])
        c.add("d", 900)
        self.assertEqual(c.over_budget(), ["a", "b", "c"])

    def test_low_ram_names_the_oldest_only_when_it_is_low_and_known(self):
        c = ModelCache(1000)
        self.assertIsNone(c.short_of_ram(10, 100))            # nothing parked
        c.add("a", 300)
        c.add("b", 300)
        self.assertEqual(c.short_of_ram(99, 100), "a")
        self.assertIsNone(c.short_of_ram(100, 100))
        self.assertIsNone(c.short_of_ram(None, 100))          # unreadable: nothing is guessed


class _Fn:
    """One entry point: records the call, returns the code the test asked for, and can carry `argtypes`/`restype`
    the way a ctypes function does (the module sets both, so a plain function would be refused)."""

    def __init__(self, log, name, code):
        self.log, self.name, self.code = log, name, code

    def __call__(self, *_args):
        if self.name.startswith("cuCheckpoint"):      # the probe's cuInit is not part of what a test asserts
            self.log.append(self.name)
        return self.code


class Driver:
    """A stand-in for the four checkpoint entry points: each returns what the test says, and every call is recorded."""

    def __init__(self, codes=None):
        self.codes = dict(codes or {})
        self.calls = []

    def __getattr__(self, name):
        fn = _Fn(self.calls, name, self.codes.get(name, 0))
        setattr(self, name, fn)                    # cached, so the probe's argtypes/restype survive
        return fn


class Suspend(unittest.TestCase):
    """The driver checkpoint's own decisions: what it tries, what it says when a step fails, and what it cleans up."""

    def setUp(self):
        for name in ("_cu", "_tried"):
            self.addCleanup(setattr, suspend, name, getattr(suspend, name))

    def try_with(self, driver, platform="linux"):
        """Run `available()`/`suspend()`/`resume()` against `driver` (None: no usable driver), freshly unset."""
        suspend._cu, suspend._tried = None, False
        with mock.patch.object(sys, "platform", platform), mock.patch.object(ctypes, "CDLL", lambda _n: driver):
            return suspend.available()

    def test_a_non_linux_platform_never_offers_it(self):
        self.assertFalse(self.try_with(Driver(), platform="win32"))
        self.assertEqual(suspend.suspend(1), "the driver cannot suspend a process here")
        self.assertEqual(suspend.resume(1), "the driver cannot resume a process here")

    def test_a_driver_without_the_entry_points_is_not_a_driver(self):
        self.assertFalse(self.try_with(object()))          # getattr raises AttributeError, which is a refusal
        self.assertFalse(self.try_with(None))              # and so is a library that cannot be loaded at all

    def test_an_unusable_driver_is_refused_and_remembered_once(self):
        cdll = mock.Mock(side_effect=OSError("no libcuda"))
        suspend._cu, suspend._tried = None, False
        with mock.patch.object(ctypes, "CDLL", cdll):
            self.assertFalse(suspend.available())
            self.assertFalse(suspend.available())
        self.assertEqual(cdll.call_count, 1, "the probe is done once, not on every question")

    def test_suspend_moves_the_state_and_says_nothing_when_it_worked(self):
        d = Driver()
        self.assertTrue(self.try_with(d))
        self.assertIsNone(suspend.suspend(4242))
        self.assertEqual(d.calls, ["cuCheckpointProcessLock", "cuCheckpointProcessCheckpoint"])

    def test_a_refused_lock_does_not_try_to_checkpoint(self):
        d = Driver({"cuCheckpointProcessLock": 1})
        self.assertTrue(self.try_with(d))
        self.assertIn("could not lock", suspend.suspend(4242))
        self.assertEqual(d.calls, ["cuCheckpointProcessLock"])

    def test_a_failed_checkpoint_unlocks_the_process_it_locked(self):
        d = Driver({"cuCheckpointProcessCheckpoint": 3})
        self.assertTrue(self.try_with(d))
        why = suspend.suspend(4242)
        self.assertIn("could not save", why)
        # the process is still running and holds its VRAM: leaving it locked would freeze it there
        self.assertEqual(d.calls, ["cuCheckpointProcessLock", "cuCheckpointProcessCheckpoint",
                                   "cuCheckpointProcessUnlock"])

    def test_resume_unlocks_only_after_the_state_is_back(self):
        d = Driver()
        self.assertTrue(self.try_with(d))
        self.assertIsNone(suspend.resume(4242))
        self.assertEqual(d.calls, ["cuCheckpointProcessRestore", "cuCheckpointProcessUnlock"])

    def test_a_failed_resume_leaves_the_process_locked_for_its_caller_to_end(self):
        d = Driver({"cuCheckpointProcessRestore": 4})
        self.assertTrue(self.try_with(d))
        self.assertIn("could not restore", suspend.resume(4242))
        self.assertEqual(d.calls, ["cuCheckpointProcessRestore"], "an unlock without a restore is not a valid order")


class Nvml:
    """A stand-in for `serve.util.telemetry._Nvml` over given per-GPU process lists."""

    def __init__(self, by_gpu, ok=True):
        self.by_gpu, self._ok = by_gpu, ok
        self.index = None
        self.dev = 1                               # a handle: vram.py only hands it back to the library

    def __call__(self, index=0):
        self.index = index
        return self

    def ok(self):
        return self._ok and self.index in self.by_gpu

    def Mem(self):
        class M(ctypes.Structure):                    # byref() needs a ctypes instance, as the real _Nvml.Mem is
            _fields_ = [("free", ctypes.c_ulonglong), ("total", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

        return M(4 << 30, 12 << 30, 8 << 30)

    class lib:                                                           # only the calls vram.py makes
        @staticmethod
        def nvmlDeviceGetMemoryInfo(dev, _byref):
            return 0


class WhoHolds(unittest.TestCase):
    """`serve/util/vram.py`: the counts, and the rule that an unreadable amount is None, never zero."""

    def patch(self, by_gpu, ok=True):
        return mock.patch.object(vram, "_Nvml", Nvml(by_gpu, ok))

    def test_gpu_count_stops_at_the_first_index_nvml_does_not_have(self):
        with self.patch({0: [], 1: []}):
            self.assertEqual(vram.gpu_count(), 2)
        with self.patch({}, ok=False):
            self.assertEqual(vram.gpu_count(), 0)

    def test_no_nvml_lists_no_processes_rather_than_an_empty_card(self):
        with self.patch({0: []}, ok=False):
            self.assertEqual(vram.processes(0), [])

    def test_a_card_without_the_process_calls_is_not_an_error(self):
        class NoCalls:
            pass

        with mock.patch.object(vram, "_Nvml", lambda index=0: type("N", (), {"ok": lambda s: True,
                                                                             "lib": NoCalls(), "dev": 1})()):
            self.assertEqual(vram.processes(0), [])

    def test_the_memory_of_one_process_across_cards_is_summed(self):
        with mock.patch.object(vram, "process_by_gpu", lambda pid, gpus=None: {0: 6000, 1: 2000}):
            self.assertEqual(vram.process_mib(7), 8000)

    def test_an_unreadable_amount_is_none_and_not_zero(self):
        # the caller decides whether a card has room: guessing 0 MiB would park a model that cannot fit
        with mock.patch.object(vram, "process_by_gpu", lambda pid, gpus=None: None):
            self.assertIsNone(vram.process_mib(7))

    def test_holders_names_the_processes_that_hold_memory_and_skips_our_own(self):
        with mock.patch.object(vram, "gpu_count", lambda: 2), \
                mock.patch.object(vram, "processes", lambda g: [(111, 3 << 30), (222, None)] if g == 0
                                  else [(333, 1 << 30)]), \
                mock.patch.object(vram.os, "getpid", lambda: 333), \
                mock.patch.object(vram, "_command", lambda pid: f"cmd{pid}"):
            out = vram.holders(ignore=111)
        self.assertNotIn("111", out)                     # the caller's own pid, ignored on request
        self.assertNotIn("333", out)                     # and this process, always
        self.assertIn("(cmd222) an unreadable amount", out)

    def test_free_memory_reports_none_when_nvml_cannot_say(self):
        with self.patch({0: []}):
            self.assertEqual(vram.free_mib(0), 4096)
        with self.patch({}, ok=False):
            self.assertIsNone(vram.free_mib(0))


class ParkEngine(SwapEngine):
    """A swap engine that can sleep: sleeping, waking and eviction are recorded, and an evicted one is gone."""

    def can_sleep(self):
        return True

    def sleep(self, ram_check=None, timeout=120.0):
        why = ram_check() if ram_check is not None else None
        if why is not None:
            raise ValueError(why)                      # the caller's reason, unchanged, is what the router prints
        self.asleep = True
        self.events.append(("sleep", self.name))

    def wake(self, timeout=120.0):
        self.asleep = False
        self.events.append(("wake", self.name))

    def discard(self):
        self.events.append(("evict", self.name))
        self.up, self.unloaded, self.asleep = False, True, False

    def held_mib(self):
        return 0

    def close(self):
        self.events.append(("close", self.name))
        self.up, self.asleep = False, False


class Parking(Base):
    """The router's switch: the model it leaves sleeps in RAM instead of ending, and its next turn wakes it."""

    NAMES = ("A", "B", "C")
    BUDGET = 10_000
    HELD = {"A": 3000, "B": 3000, "C": 3000}
    REFUSE = {}
    FLOOR = 3072

    def setUp(self):
        tok = ByteTokenizer()
        self.events = []
        self.engines = {n: ParkEngine(tok, n, self.events) for n in self.NAMES}
        self.svcs = {n: Service(e, tok, ChatTemplate.from_file(TEMPLATE), model_name=n) for n, e in self.engines.items()}
        for n, svc in self.svcs.items():
            self.engines[n].model_path = f"/packs/{n}.basalt"
            # what a model holds is NVML's and /proc's business; the parking decisions are what is under test here
            svc.park_need_mib = lambda n=n: self.HELD[n]
            svc.held_mib = lambda n=n: self.HELD[n]
            svc.park_refusal = lambda floor, n=n: self.REFUSE.get(n)
        self.router = Router(list(self.svcs.values()), self.BUDGET, self.FLOOR)
        self.out = io.StringIO()
        self.printing = mock.patch("builtins.print", lambda *a, **k: self.out.write(" ".join(map(str, a)) + "\n"))
        self.printing.start()
        self.addCleanup(self.printing.stop)
        self.httpd = serve(self.router, port=0)
        self.port = self.httpd.server_address[1]

    def parked(self):
        return [s.model for s in self.router.cache.keys()]

    def logged(self):
        return [e for e in self.events if e[0] in ("start", "end", "sleep", "wake", "evict")]

    def test_a_model_swapped_away_from_sleeps_and_wakes_for_its_next_turn(self):
        for name in ("A", "B", "A"):
            self.assertEqual(self.chat(name)[0], 200)
        self.assertEqual(self.logged(), [("start", "A"), ("sleep", "A"), ("start", "B"), ("sleep", "B"),
                                         ("wake", "A")])
        self.assertEqual(self.parked(), ["B"])
        self.assertIn("parked A: 2.9 GiB in RAM, 2.9 GiB of 9.8 GiB parked", self.out.getvalue())
        self.assertIn("swap: A woke in", self.out.getvalue())

    def test_the_least_recently_used_is_ended_when_the_budget_is_full(self):
        self.router.cache.budget_mib = 5000
        for name in ("A", "B", "C"):
            self.assertEqual(self.chat(name)[0], 200)
        self.assertIn(("evict", "A"), self.events)
        self.assertEqual(self.parked(), ["B"])
        self.assertIn("unparked A: the budget needs", self.out.getvalue())

    def test_a_model_over_the_whole_budget_is_ended_and_says_so(self):
        self.router.cache.budget_mib = 2000
        self.chat("A")
        self.chat("B")
        self.assertEqual(self.parked(), [])
        self.assertIn(("end", "A"), self.events)         # the old way: QUIT, conversations to disk
        self.assertIn("not parked: A: it holds 2.9 GiB, over the 2.0 GiB budget, ended", self.out.getvalue())

    def test_a_ram_refusal_ends_the_model_and_says_why(self):
        self.REFUSE = {"A": "RAM: 100 MiB free"}
        self.chat("A")
        self.chat("B")
        self.assertIn(("end", "A"), self.events)
        self.assertIn("not parked: A: RAM: 100 MiB free, ended", self.out.getvalue())

    def test_a_busy_model_ends_without_locking_the_parked_books_behind_it(self):
        """The park's one branch where there is no moment to park: a request still holds the model's FIFO. So the wait
        is bounded, and the fallback is the pre-cache behaviour - end the model, because the next one needs its VRAM.

        Two things are asserted, and the second is the reason the test exists. The first is the visible outcome: the
        switch happens, the busy model is ended rather than left half-asleep, and it says so. The second is what the
        ending must NOT do: `swap_out` waits for the model's own FIFO, so if it ran under `park_lock` a request that
        never ends would hold the parked books - and with them `guard_once`, every other model's turn and `stop()` -
        behind a stuck stream. Hence a FIFO that is given back from a timer: while it is held, the books stay open.
        """
        with mock.patch("serve.router.PARK_BUSY_WAIT_S", 0.2):
            self.assertEqual(self.chat("A")[0], 200)
            self.svcs["A"].fifo.acquire()             # a request in flight: sleep() can only answer "busy"
            self.addCleanup(self._give_fifo_back, "A")
            back = threading.Timer(1.2, self._give_fifo_back, ["A"])
            back.daemon = True
            back.start()
            got = []
            turn = threading.Thread(target=lambda: got.append(self.chat("B")[0]))
            turn.daemon = True
            turn.start()
            time.sleep(0.6)                           # the park waited its 0.2 s; it is in `swap_out`, waiting on me
            open_books = self.router.park_lock.acquire(blocking=False)
            if open_books:
                self.router.park_lock.release()
            self.assertTrue(open_books, "the parked books were locked behind a request that had not ended")
            turn.join(60)
            self.assertEqual(got, [200], "the model that waited for its turn never got it")
        self.assertIn(("end", "A"), self.events)
        self.assertNotIn(("sleep", "A"), self.events)  # nothing was left half-asleep
        self.assertEqual(self.parked(), [])
        self.assertIn("not parked: A: busy, ended", self.out.getvalue())

    def _give_fifo_back(self, name):
        """Release a FIFO this test took by hand - once, whether the timer or the cleanup gets there first."""
        try:
            self.svcs[name].fifo.release()
        except RuntimeError:
            pass

    def test_low_ram_ends_the_least_recently_used_parked_model(self):
        self.chat("A")
        self.chat("B")                                   # A is parked now
        self.assertEqual(self.parked(), ["A"])
        with mock.patch("serve.router.available_ram_mib", lambda: self.FLOOR - 1):
            self.router.guard_once()
        self.assertEqual(self.parked(), [])
        self.assertIn(("evict", "A"), self.events)
        self.assertIn(f"under the {self.FLOOR} MiB floor", self.out.getvalue())

    def test_a_parked_engine_that_ended_by_itself_leaves_the_books(self):
        self.chat("A")
        self.chat("B")
        self.engines["A"].up = False                     # it died while parked: nobody is watching it
        with self.router.park_lock:
            self.router.prune()
        self.assertEqual(self.parked(), [])
        self.assertIn("unparked A: its engine ended", self.out.getvalue())

    def test_unloading_a_parked_model_ends_it_without_waking_it(self):
        # waking would ask for the VRAM the current model holds now, so an unload has to end it where it sleeps
        self.chat("A")
        self.chat("B")
        self.assertEqual(self.parked(), ["A"])
        code, body = self.post("/v1/unload", {"model": "A"})
        self.assertEqual((code, json.loads(body)["status"]), (200, "unloaded"))
        self.assertIn(("evict", "A"), self.events)
        self.assertNotIn(("wake", "A"), self.events)

    def test_stopping_ends_the_parked_model_where_it_sleeps(self):
        self.chat("A")
        self.chat("B")
        self.events.clear()
        self.router.stop()
        self.assertEqual(self.logged(), [("evict", "A")])
        self.assertNotIn(("wake", "A"), self.events)

    def test_a_wake_that_was_refused_leaves_the_model_parked(self):
        # a driver that will not give the state back is not a reason to lose the model: it stays in the books and the
        # next turn tries again (or the guard ends it), rather than being silently dropped
        self.chat("A")
        self.chat("B")                                   # A parked
        def refuses():
            raise EngineDied("the driver would not give the state back")
        self.svcs["A"].load = refuses
        self.assertEqual(self.chat("A")[0], 503)         # the request is told the model is unavailable...
        self.assertEqual(self.parked(), ["B", "A"])
        self.assertIn("A did not load", self.out.getvalue())


class NoCache(Base):
    """Parking off (the default) must behave exactly as it did: a switch ends the model it leaves."""

    def setUp(self):
        tok = ByteTokenizer()
        self.events = []
        self.engines = {n: ParkEngine(tok, n, self.events) for n in ("A", "B")}
        self.svcs = [Service(e, tok, ChatTemplate.from_file(TEMPLATE), model_name=n) for n, e in self.engines.items()]
        for e in self.engines.values():
            e.model_path = f"/packs/{e.name}.basalt"
        self.router = Router(list(self.svcs))            # no budget: off
        self.httpd = serve(self.router, port=0)
        self.port = self.httpd.server_address[1]

    def test_a_switch_still_ends_the_model_it_leaves(self):
        for name in ("A", "B", "A"):
            self.assertEqual(self.chat(name)[0], 200)
        self.assertIn(("end", "A"), self.events)
        self.assertNotIn(("sleep", "A"), self.events)
        self.assertNotIn(("wake", "A"), self.events)
        self.assertIsNone(self.router.cache)


if __name__ == "__main__":
    unittest.main()

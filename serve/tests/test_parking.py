"""The pieces of model parking that stand alone: the budget books, the driver's process checkpoint, and who holds
which GPU's memory. The router's use of them - parking a model it switches away from instead of ending it - comes with
the wiring, so nothing here is called by the server yet.

`Books` is upstream's, taken with `serve/parking.py`. `Suspend` and `WhoHolds` are this fork's: both modules talk to a
library that a test machine may not have, so their refusal paths are the behaviour that matters, and each is tested
against a stub instead of a driver.
"""
from __future__ import annotations

import ctypes
import sys
import unittest
from unittest import mock

from serve.engine import suspend
from serve.parking import ModelCache
from serve.util import vram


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


if __name__ == "__main__":
    unittest.main()

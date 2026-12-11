"""Router: one Service per configured model, one model loaded at a time, requests picking theirs by name.

A swap ends one engine process and starts the next. A request holds a turn from before its model is used until its reply
ends. Turns follow one rule, so mixed traffic cannot starve or thrash:
  * A request for the loaded model goes at once while nothing waits. Once a request for another model waits, later
    arrivals queue behind it, whatever their model.
  * The queue's head decides the next model. Its swap starts when every running request has finished.
  * A loaded model takes all the requests queued for it at that moment, in one batch.
  * A failed load fails that batch with the load's error and the queue moves on; the next request for it tries again.
"""
from __future__ import annotations

import collections
import threading
import time

from serve.engine.errors import EngineDied, EngineStartError, EngineStuck, GpuBusy
from serve.live import LiveRequests
from serve.parking import ModelCache
from serve.service import available_ram_mib

WAITING, GRANTED, FAILED, LEFT = "waiting", "granted", "failed", "left"
PARK_BUSY_WAIT_S = 3.0      # a model's last request may still be closing its books when its turn ends
GUARD_BEAT_S = 2.0          # how often the RAM floor is looked at while models are parked


def gib(mib: int) -> str:
    """MiB as the size a person reads: `gib(8192)` is "8.0 GiB"."""
    return f"{mib / 1024:.1f} GiB"


class Turn:
    """A request's place: waiting in the queue, then granted until it leaves. A preload holds nothing once granted."""
    __slots__ = ("svc", "state", "error", "holds", "at")

    def __init__(self, svc, holds: bool = True):
        self.svc, self.holds, self.state, self.error, self.at = svc, holds, WAITING, None, time.time()


def load_failure(name: str, e: Exception) -> Exception:
    """The error a waiting request gets for a failed load: the kind the API maps to its status, naming the model."""
    # A swap fails in one of two halves and `_swap` records which on the exception: blaming the model the caller asked
    # for is wrong when that model never started because the one being displaced refused to end. With no note this is
    # the load-side wording, which is what a plain failed load does mean.
    text = f"{getattr(e, 'swap_failure', None) or f'{name} did not load'}: {e}"
    if isinstance(e, EngineStartError):
        return EngineStartError(text, e.log)
    return (type(e) if isinstance(e, (GpuBusy, EngineStuck)) else EngineDied)(text)


class Router:
    def __init__(self, services: list, cache_mib: int = 0, ram_floor_mib: int = 0):
        self.services = list(services)
        self.front = self.services[0]                   # holds the settings every model shares: key, hosts, image sources
        self.current = self.front if len(self.services) == 1 else None
        # models put to sleep instead of ended when the router switches away from them, against one RAM budget; None
        # (the default) keeps the old behaviour of ending the engine and loading it back from weights
        self.cache = ModelCache(cache_mib) if cache_mib else None
        self.ram_floor_mib = ram_floor_mib
        self.park_lock = threading.Lock()               # the parked books; the turn queue has its own condition
        self.cv = threading.Condition()
        self.queue: collections.deque[Turn] = collections.deque()
        self.running = 0                                # granted requests that have not left
        self.swap = None                                # the swap under way: {"from", "to", "phase", "since"}
        self.swaps = 0                                  # swaps done since start
        self.errors: dict[int, str] = {}                # id(service) -> its last load's failure, until one succeeds
        self.stopping = False
        self.worker = None
        self.live = LiveRequests()                      # the running requests, for answer now

    @property
    def multi(self) -> bool:
        return len(self.services) > 1

    def service_for(self, name) -> object | None:
        """The service answering to `name`: a listed name or a model file's name."""
        if isinstance(name, str):
            for svc in self.services:
                if name in svc.served_names():
                    return svc
        return None

    def shown(self):
        """The service the status routes describe: the swap's target, else the loaded model, else the first."""
        with self.cv:
            target = self.swap["svc"] if self.swap else self.current
        return target or self.front

    def models(self) -> list[dict]:
        """What /v1/models lists: every configured model, loaded or not."""
        out = []
        for svc in self.services:
            model = svc.model_entry()
            why = self.errors.get(id(svc))
            if why and model["status"]["value"] == "unloaded":
                model["status"] = {"value": "failed", "error": why}
            out.append(model)
        return out

    def swap_status(self) -> dict | None:
        """The swap under way, for /metrics and /health."""
        with self.cv:
            s = self.swap
            if not s:
                return None
            return {"from": s["from"], "to": s["svc"].model, "phase": s["phase"],
                    "elapsed_s": round(time.time() - s["since"], 1), "waiting": len(self.queue)}

    def metrics(self, svc, include_slots: bool = False) -> dict:
        """GET /metrics for `svc`, with the requests waiting for any model's turn and every model's row.

        `include_slots` adds the per-slot table `/slots` answers with. The JSON endpoint leaves it off — a client that
        wants the table asks for it — while the UI's state stream turns it on, because that page shows both at once and
        one frame per refresh is the point of the stream."""
        m = svc.metrics(include_slots=include_slots)
        now = time.time()
        with self.cv:
            waiting = [{"api": None, "model": t.svc.model, "prompt_tokens": None, "waited_s": round(now - t.at, 1)}
                       for t in self.queue if t.holds]
        m["live"]["queued"] += len(waiting)
        m["live"]["queue"] = m["live"]["queue"] + waiting
        return {**m, "models": self.models(), "swap": self.swap_status()}

    def join(self, svc) -> Turn:
        """Take a turn for `svc`: granted at once when its model is loaded and nothing waits, else queued."""
        turn = Turn(svc)
        with self.cv:
            if self.stopping:
                turn.state, turn.error = FAILED, EngineDied("the server is stopping")
            elif self.current is svc and not self.swap and not self.queue:
                turn.state = GRANTED
                self.running += 1
            else:
                self.queue.append(turn)
                self._start_worker()
                self.cv.notify_all()
        return turn

    def preload(self, svc) -> None:
        """Load `svc` through the queue, with no request behind it."""
        with self.cv:
            self.queue.append(Turn(svc, holds=False))
            self._start_worker()
            self.cv.notify_all()

    def wait(self, turn: Turn, timeout: float | None) -> bool:
        """Whether `turn` is granted after up to `timeout` seconds; raises the load's error when it failed."""
        with self.cv:
            self.cv.wait_for(lambda: turn.state != WAITING, timeout)
            if turn.state == FAILED:
                raise turn.error
            return turn.state == GRANTED

    def leave(self, turn: Turn) -> None:
        """The request ended, or left while queued."""
        with self.cv:
            if turn.state == GRANTED and turn.holds:
                self.running -= 1
            elif turn.state == WAITING:
                self.queue.remove(turn)
            turn.state = LEFT
            self.cv.notify_all()

    def begin_drain(self) -> None:
        """Stop taking work: what is queued gets an error and no swap starts. A reply that is already running keeps
        its slot - it is why the drain waits rather than closes."""
        with self.cv:
            self.stopping = True
            for turn in self.queue:
                turn.state, turn.error = FAILED, EngineDied("the server is stopping")
            self.queue.clear()
            self.cv.notify_all()
        # The same act reaches the engines: `Service.stop()` only comes later, with the first closer, so a start that
        # dies before READY during the drain would otherwise sleep its retry wait and spawn an engine that nothing
        # is left to close. Refusing the restart here is what makes "nothing new starts" cover the processes too.
        for svc in self.services:
            svc.no_new_engine()

    def wait_for_drain(self, seconds: float, abort=None) -> int:
        """Let the replies that are running finish, up to `seconds`. -> how many were still running after.

        `abort` is the stop's `forced` flag: -> -1 the moment it is set, which is what tells the caller the wait
        was cut short. It is read here rather than raised into this loop because a second press must be able to
        shorten the stop without any chance of abandoning it.
        """
        deadline = time.monotonic() + seconds
        with self.cv:
            while self.running and time.monotonic() < deadline:
                self.cv.wait(min(0.05 if abort is not None else 0.5, max(0.0, deadline - time.monotonic())))
                if abort is not None and abort.is_set():
                    return -1
            return self.running

    def stop(self) -> None:
        """Shutdown: the waiting requests get an error and no swap starts. A parked model is ended WHERE IT SLEEPS:
        waking it would need the VRAM another model is holding by now, and its state is worth nothing to anyone
        leaving."""
        self.begin_drain()
        for svc in self.services:
            svc.stop()
        if self.cache is not None:
            with self.park_lock:
                self.prune()
                for svc in self.cache.keys():
                    self._evict(svc, "the server is stopping")
        self.stop_telemetry()

    def join_worker(self, seconds: float, abort=None) -> bool:
        """Wait up to `seconds` for a swap that is in progress; -> whether that thread is finished.

        `stopping` only keeps the worker from taking the *next* turn: a load it is already inside keeps running while
        the closers end its engine, which is what turns that load into an error it did not cause. Ending the engine
        closes the stream its READY wait reads, so this returns quickly; it is the last step of a stop because the
        worker prints what it found, and a line after "[server] stopped" reads as a broken model rather than as a
        stop - while the thread that prints it can be killed inside that print by the interpreter shutting down.

        The wait cannot deadlock: the caller holds nothing the worker needs. The queue's condition is released before
        a swap begins, and what a swap holds is the model's fifo - wanted only by another load or request, and a stop
        starts no new one. `abort` is the stop's `forced` flag, polled rather than raised into the join: the second
        press cuts this wait too, and must not be able to end the process on its way through - the engine's goodbye
        is one of the steps that would then be skipped.
        """
        worker = self.worker
        if worker is None:
            return True
        try:
            if abort is None:
                worker.join(seconds)
            else:
                deadline = time.monotonic() + seconds
                while worker.is_alive() and time.monotonic() < deadline:
                    if abort.is_set():
                        return True     # forced: stop waiting, and do not warn about the load we chose not to wait for
                    time.sleep(0.05)
        except KeyboardInterrupt:
            return True             # an interrupt already on its way: stop waiting, there is nothing left to warn about
        return not worker.is_alive()

    def vram(self, reserve_mib):
        """POST /v1/vram: the reserve is the machine's, so a model loaded later applies it too."""
        active = self.shown()
        for svc in self.services:
            if svc is not active:
                svc.vram_reserve = reserve_mib
        return active.vram(reserve_mib)

    def start_telemetry(self) -> None:
        """One hardware sampler over the cards of every model; the speeds are the shown model's."""
        current = getattr(self.front, "telemetry", None)
        if current is None or current.stopped():
            from serve.util.telemetry import Telemetry
            cards = list(dict.fromkeys(i for svc in self.services for i in (getattr(svc, "gpu_indices", None) or [0])))
            sampler = Telemetry(extra=lambda: self.shown().telemetry_extra(), gpu_indices=cards)
            for svc in self.services:
                svc.telemetry = sampler

    def stop_telemetry(self) -> None:
        sampler = getattr(self.front, "telemetry", None)
        if sampler is not None:
            sampler.stop()

    def _start_worker(self) -> None:
        if self.worker is None:
            self.worker = threading.Thread(target=self._run, daemon=True, name="router")
            self.worker.start()

    def _grant_batch(self, svc) -> None:
        """Every queued request for `svc` goes now. Caller holds the lock."""
        for turn in [t for t in self.queue if t.svc is svc]:
            self.queue.remove(turn)
            turn.state = GRANTED
            self.running += bool(turn.holds)
        self.cv.notify_all()

    def _fail_batch(self, svc, error: Exception) -> None:
        for turn in [t for t in self.queue if t.svc is svc]:
            self.queue.remove(turn)
            turn.state, turn.error = FAILED, error
        self.cv.notify_all()

    def _run(self) -> None:
        while True:
            with self.cv:
                while True:
                    if self.stopping:
                        return
                    head = self.queue[0].svc if self.queue else None
                    if head is not None and head is self.current:
                        self._grant_batch(head)
                    elif head is not None and self.running == 0:
                        break
                    else:
                        self.cv.wait()
                self.swap = {"svc": head, "from": self.current.model if self.current else None,
                             "phase": "unloading" if self.current else "loading", "since": time.time()}
                old, waiting = self.current, len(self.queue)
            failure = self._swap(old, head, waiting)
            with self.cv:
                if failure is None:
                    self.current = head
                    self.swaps += 1
                    self.errors.pop(id(head), None)
                    self._grant_batch(head)
                else:
                    self.errors[id(head)] = str(failure)
                    self._fail_batch(head, load_failure(head.model, failure))
                self.swap = None
                self.cv.notify_all()

    def _swap(self, old, new, waiting: int) -> Exception | None:
        """End `old` (park it, with a cache), start `new` (wake it, when it is parked); the failure, or None."""
        t = time.time()
        waking, parked_mib = False, 0
        if self.cache is not None:
            with self.park_lock:
                self.prune()
                if new in self.cache:
                    parked_mib = self.cache.take(new)
                    waking = True
        new.load_kind, new.loading = "wake" if waking else "weights", True    # the status routes show the load from now on
        if hasattr(new.engine, "load_status"):
            new.engine.load_status = {}
        print(f"[server] {f'swap {old.model} ->' if old else 'loading'} {new.model} ({waiting} waiting)"
              f"{', waking it' if waking else ''}", flush=True)
        stage = "loading"                            # which half of the swap the try below is in; see the except
        try:
            if old is not None:
                stage = "parking"
                if self.cache is not None:
                    self._park(old)
                else:
                    old.swap_out()                      # at its QUIT the engine spills its conversations to disk
                with self.cv:
                    self.current = None
                    self.swap["phase"] = "loading"
                stage = "loading"
            new.load()
        except Exception as e:  # noqa: BLE001 - any failure ends in the batch's error, and the server stays up for the others
            if self.stopping:      # this stop's closers ended its engine: that is not a model that failed to load
                print(f"[server] {new.model}: its load ended with the server ({e})", flush=True)
            else:
                if stage == "parking":
                    # The model being displaced is what failed; the requested one was never started. Kept on the
                    # exception because load_failure() builds the client's message from the requested name.
                    e.swap_failure = f"{old.model} would not end, so {new.model} was not started"
                print(f"[server] error: {getattr(e, 'swap_failure', f'{new.model} did not load')}: {e}", flush=True)
            if waking and getattr(new.engine, "asleep", False) is True:     # a wake that was refused leaves it parked
                with self.park_lock:
                    self.cache.add(new, new.held_mib() or parked_mib)
            return e
        finally:
            new.loading = False
        print(f"[server] swap: {new.model} {'woke' if waking else 'ready'} in {time.time() - t:.1f} s", flush=True)
        return None

    def _park(self, svc) -> None:
        """Leave `svc` asleep in RAM if its state fits the cache and the machine's RAM; else end it, saying why."""
        why = []

        def fits():
            reason = svc.park_refusal(self.ram_floor_mib)
            if reason is None:
                need = svc.park_need_mib()
                if need is None:
                    reason = "its RAM use cannot be read"
                elif need > self.cache.budget_mib:
                    reason = f"it holds {gib(need)}, over the {gib(self.cache.budget_mib)} budget"
            if reason:
                why.append(reason)
            return reason

        deadline = time.time() + PARK_BUSY_WAIT_S
        while True:
            out = svc.park(fits)
            if out != "busy" or time.time() >= deadline:
                break
            time.sleep(0.1)
        end_it = False
        with self.park_lock:                          # the books only: what is ended below is ended outside them
            held = svc.held_mib() if out == "asleep" else None
            if held is not None:
                over = self.cache.eviction_for(held)
                if over is None:
                    why.append(f"it holds {gib(held)}, over the {gib(self.cache.budget_mib)} budget")
                    held = None
                else:
                    for other in over:
                        self._evict(other, f"the budget needs {gib(held)} for {svc.model}")
            if held is None:
                end_it = True
            else:
                self.cache.add(svc, held)
                print(f"[server] parked {svc.model}: {gib(held)} in RAM, {gib(self.cache.total_mib())} of "
                      f"{gib(self.cache.budget_mib)} parked", flush=True)
                for other in self.cache.over_budget():  # it held more than the estimate said
                    self._evict(other, "over the budget")
        if end_it:
            # Ended the way a model was ended before there was a cache. Not under `park_lock`: `swap_out` waits for the
            # model's own FIFO, and a request that never ends would otherwise hold the parked books - and with them
            # the RAM guard, every other model's turn and the server's shutdown - behind it.
            print(f"[server] not parked: {svc.model}: {why[0] if why else out}, ended", flush=True)
            svc.swap_out()

    def _evict(self, svc, why: str) -> None:
        """End a parked model: the books first, then its engine. Caller holds `park_lock`."""
        held = self.cache.take(svc)
        try:
            svc.evict()
        except Exception as e:  # noqa: BLE001 - one engine that will not end must not stop the others from being ended
            print(f"[server] warning: ending parked {svc.model} failed ({e})", flush=True)
        print(f"[server] unparked {svc.model}: {why}, {gib(held)} freed, {gib(self.cache.total_mib())} of "
              f"{gib(self.cache.budget_mib)} parked", flush=True)

    def prune(self) -> None:
        """Forget parked models whose engine ended by itself. Caller holds `park_lock`."""
        for svc in self.cache.keys():
            if not svc.engine.alive():
                held = self.cache.take(svc)
                print(f"[server] unparked {svc.model}: its engine ended, {gib(held)} freed", flush=True)

    def unload(self, svc, idle_for: float | None = None) -> str:
        """Unload `svc`. A parked model is ended WHERE IT SLEEPS: waking it first would ask for the VRAM another
        model is holding now, and an unload that has to fail is worse than one that only loses its conversations."""
        if self.cache is not None:
            with self.park_lock:
                self.prune()
                if svc in self.cache:
                    self._evict(svc, "unloaded" if idle_for is None else f"idle {idle_for:.0f} s")
                    return "unloaded"
        return svc.unload(idle_for=idle_for)

    def guard_once(self) -> None:
        """One look at the RAM: the least recently used parked model is ended when what is available is under the
        floor. A parked model's RAM is not reserved, so something else can take it; this is the back stop."""
        if self.cache is None:
            return
        with self.park_lock:
            self.prune()
            avail = available_ram_mib()
            key = self.cache.short_of_ram(avail, self.ram_floor_mib)
            if key is not None:
                self._evict(key, f"RAM: {avail} MiB available, under the {self.ram_floor_mib} MiB floor")

    def start_guard(self) -> None:
        """Keep the machine's RAM above the floor while models are parked; does nothing without a cache."""
        if self.cache is None:
            return

        def loop():
            while not self.stopping:
                time.sleep(GUARD_BEAT_S)
                try:
                    self.guard_once()
                except Exception as e:  # noqa: BLE001 - the guard outlives any one bad look at the machine
                    print(f"[server] warning: the parked-model guard: {e}", flush=True)

        threading.Thread(target=loop, daemon=True, name="park-guard").start()

"""How long Python threads wait for the GIL, measured from the outside.

A tiny thread sleeps 1 ms again and again and notes how late it wakes up: after the sleep it has to
take the GIL back, so the delay is (almost all) the time some other thread kept it. Python asks a
thread to let go every sys.getswitchinterval() (5 ms), but a C call that does not release it (a big
numpy copy, bytes(), ...) keeps everyone waiting until it ends.

    probe = GilProbe()        # starts its thread
    ...
    probe.take()              # {"n", "avg_ms", "p50_ms", "p95_ms", "max_ms", "late5_pct", "late20_pct"}

The baseline on an idle machine is ~0.1-1 ms (timer granularity); a busy CPU also delays it a
little, so read it together with each thread's CPU.
"""
import threading
import time


class GilProbe:
    def __init__(self, period=0.001):
        self.period = period
        self._lock = threading.Lock()
        self._late = []
        self._stop = False
        threading.Thread(target=self._run, daemon=True, name="gil-probe").start()

    def _run(self):
        pc, sleep, period = time.perf_counter, time.sleep, self.period
        while not self._stop:
            t = pc()
            sleep(period)
            late = (pc() - t - period) * 1000
            with self._lock:
                self._late.append(late if late > 0 else 0.0)

    def take(self):
        """Delays since the last call (ms)."""
        with self._lock:
            v, self._late = self._late, []
        if not v:
            return {"n": 0}
        v.sort()
        n = len(v)
        return {"n": n, "avg_ms": round(sum(v) / n, 2), "p50_ms": round(v[n // 2], 2),
                "p95_ms": round(v[min(n - 1, int(n * 0.95))], 2), "max_ms": round(v[-1], 2),
                "late5_pct": round(100 * sum(1 for x in v if x >= 5) / n, 1),
                "late20_pct": round(100 * sum(1 for x in v if x >= 20) / n, 1),
                # share of the time the probe spent waiting past its sleep (ms per second)
                "ms_waited_per_s": round(sum(v) / (n * self.period + sum(v) / 1000), 1)}

    def stop(self):
        self._stop = True

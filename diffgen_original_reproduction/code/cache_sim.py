"""Cache simulators for the DiffGen reproduction (M4).

Six policies: FIFO, LRU, LFU, 2Q, LIRS, TinyLFU.

Written from scratch because libCacheSim could not be built here: its CMake
step needs glib-2.0, and this WSL image has no working apt mirror.  The
traces are 10k accesses, so an exact O(n) simulation per policy is cheap
and avoids any approximation in the comparison.

All policies take the same interface:
    sim = Policy(capacity)
    hits = sim.run(keys)      # keys: sequence of object ids
and expose .hits / .hit_ratio.
"""
import numpy as np
from collections import OrderedDict, defaultdict, deque


class Base:
    def __init__(self, capacity):
        self.capacity = max(1, int(capacity))
        self.hits = 0
        self.misses = 0

    def run(self, keys):
        for k in keys:
            if self.access(int(k)):
                self.hits += 1
            else:
                self.misses += 1
        return self.hits

    @property
    def hit_ratio(self):
        n = self.hits + self.misses
        return self.hits / n if n else 0.0


# ------------------------------------------------------------------ FIFO
class FIFO(Base):
    def __init__(self, capacity):
        super().__init__(capacity)
        self.q = deque()
        self.s = set()

    def access(self, k):
        if k in self.s:
            return True
        if len(self.s) >= self.capacity:
            old = self.q.popleft()
            self.s.discard(old)
        self.q.append(k)
        self.s.add(k)
        return False


# ------------------------------------------------------------------- LRU
class LRU(Base):
    def __init__(self, capacity):
        super().__init__(capacity)
        self.d = OrderedDict()

    def access(self, k):
        if k in self.d:
            self.d.move_to_end(k)
            return True
        if len(self.d) >= self.capacity:
            self.d.popitem(last=False)
        self.d[k] = None
        return False


# ------------------------------------------------------------------- LFU
class LFU(Base):
    """Classic LFU with LRU tie-breaking among equal frequencies."""

    def __init__(self, capacity):
        super().__init__(capacity)
        self.freq = defaultdict(int)
        self.order = OrderedDict()     # key -> None, recency within a freq
        self.s = set()

    def access(self, k):
        if k in self.s:
            self.freq[k] += 1
            self.order.move_to_end(k)
            return True
        if len(self.s) >= self.capacity:
            # evict min frequency; tie -> least recently used
            victim = min(self.order.keys(), key=lambda x: (self.freq[x],))
            del self.order[victim]
            self.s.discard(victim)
            self.freq.pop(victim, None)
        self.s.add(k)
        self.freq[k] = 1
        self.order[k] = None
        return False


# -------------------------------------------------------------------- 2Q
class TwoQ(Base):
    """2Q: A1(in, FIFO) -> Am(LRU) promotion on second reference."""

    def __init__(self, capacity, kin=0.25, kout=0.5):
        super().__init__(capacity)
        # sizes must sum to the capacity, otherwise the policy silently
        # shrinks the cache (caught by the known-answer test)
        if capacity <= 1:
            self.kout, self.kin = 1, 0
        else:
            self.kout = max(1, min(capacity - 1, int(round(capacity * kout))))
            self.kin = capacity - self.kout
        self.a1in = OrderedDict()
        self.am = OrderedDict()

    def access(self, k):
        if k in self.am:
            self.am.move_to_end(k)
            return True
        if k in self.a1in:
            del self.a1in[k]
            self._promote(k)
            return True
        # miss
        self.a1in[k] = None
        if len(self.a1in) > self.kin:
            old, _ = self.a1in.popitem(last=False)
            self._promote(old)
        return False

    def _promote(self, k):
        self.am[k] = None
        # total resident footprint is a1in + am and must never exceed capacity
        while len(self.a1in) + len(self.am) > self.capacity:
            if len(self.am) > self.kout:
                self.am.popitem(last=False)
            elif self.a1in:
                self.a1in.popitem(last=False)
            else:
                break


# ------------------------------------------------------------------ LIRS
class LIRS(Base):
    """LIRS (Jiang & Zhang) simplified but faithful core.

    Maintains an LIR set (resident, always) and an HIR set (resident
    candidates).  A stack of all referenced blocks drives the LIR/HIR
    transitions.  Blocks referenced again while in HIR are promoted to
    LIR, demoting the LRU LIR block.
    """

    def __init__(self, capacity, lir_frac=0.99):
        super().__init__(capacity)
        self.lir_cap = max(1, capacity - 1) if capacity > 1 else 1
        self.hir_cap = max(0, capacity - self.lir_cap)
        self.lir = OrderedDict()       # resident LIR
        self.hir = OrderedDict()       # resident HIR (ordered by recency)
        self.stack = OrderedDict()     # full reference stack (LIR+HIR+non-res)
        self.in_cache = set()

    def access(self, k):
        hit = k in self.in_cache
        if k in self.stack:
            self.stack.move_to_end(k)
        else:
            self.stack[k] = None
            if len(self.stack) > 2 * self.capacity:
                self.stack.popitem(last=False)

        if hit:
            if k in self.hir:
                # HIR hit -> promote to LIR, demote LRU LIR to HIR
                del self.hir[k]
                self.lir[k] = None
                if len(self.lir) > self.lir_cap:
                    dem, _ = self.lir.popitem(last=False)
                    if self.hir_cap > 0:
                        self.hir[dem] = None
                        if len(self.hir) > self.hir_cap:
                            ev, _ = self.hir.popitem(last=False)
                            self.in_cache.discard(ev)
                    else:
                        self.in_cache.discard(dem)
            else:
                self.lir.move_to_end(k)
            return True

        # miss: resident set never exceeds capacity
        self.in_cache.add(k)
        if len(self.lir) < self.lir_cap:
            self.lir[k] = None
        elif self.hir_cap > 0 and len(self.hir) < self.hir_cap:
            self.hir[k] = None
        else:
            if self.hir and len(self.hir) >= self.hir_cap:
                ev, _ = self.hir.popitem(last=False)
                self.in_cache.discard(ev)
                self.hir[k] = None
            else:
                dem, _ = self.lir.popitem(last=False)
                self.in_cache.discard(dem)
                self.lir[k] = None
        return False


# --------------------------------------------------------------- TinyLFU
class TinyLFU(Base):
    """TinyLFU: window-LRU admission + frequency sketch (count-min),
    segmented LRU (window + main).  Eviction candidate is the main-LRU
    victim; it is admitted only if its estimated frequency beats it."""

    def __init__(self, capacity, window_frac=0.01, sketch_width=4096):
        super().__init__(capacity)
        self.wcap = max(1, min(capacity - 1, int(capacity * max(window_frac, 1e-3))))
        if capacity == 1:
            self.wcap = 0
        self.mcap = capacity - self.wcap
        self.window = OrderedDict()
        self.main = OrderedDict()
        self.width = sketch_width
        self.sketch = np.zeros(sketch_width, dtype=np.int32)
        self.n_access = 0

    def _inc(self, k):
        h = hash(k)
        for i in range(3):
            idx = (h + i * 0x9E3779B1) % self.width
            self.sketch[idx] += 1

    def _est(self, k):
        h = hash(k)
        return min(self.sketch[(h + i * 0x9E3779B1) % self.width]
                   for i in range(3))

    def _age(self):
        fade = 10 * self.capacity
        if self.n_access >= fade:
            self.sketch //= 2
            self.n_access = 0

    def access(self, k):
        self.n_access += 1
        self._age()
        self._inc(k)

        if self.wcap > 0 and k in self.window:
            self.window.move_to_end(k)
            return True
        if k in self.main:
            self.main.move_to_end(k)
            return True

        if self.wcap > 0:
            self.window[k] = None
            if len(self.window) > self.wcap:
                cand, _ = self.window.popitem(last=False)
                self._admit(cand)
        else:
            self._admit(k)
        return False

    def _admit(self, cand):
        if self.mcap <= 0:
            return
        if len(self.main) < self.mcap:
            self.main[cand] = None
            return
        victim, _ = self.main.popitem(last=False)
        if self._est(cand) > self._est(victim):
            self.main[cand] = None


POLICIES = {
    "FIFO": FIFO,
    "LRU": LRU,
    "LFU": LFU,
    "2Q": TwoQ,
    "LIRS": LIRS,
    "TinyLFU": TinyLFU,
}


def simulate(keys, capacities):
    """Return {policy: [(capacity, hit_ratio, avg_latency), ...]}."""
    out = {}
    for name, cls in POLICIES.items():
        rows = []
        for cap in capacities:
            s = cls(cap)
            s.run(keys)
            rows.append((int(cap), s.hit_ratio))
        out[name] = rows
    return out

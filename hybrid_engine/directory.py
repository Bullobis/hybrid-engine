"""Three-tier expert directory + reuse ranking.

A faithful *behavioural* abstraction of Magnitude's
  executor/src/experts/directory/mod.rs  (Directory, promotions, exit, seeds)
  executor/src/experts/reuse.rs         (Reuse / Ranker / Ranking)
  executor/src/experts/host_records.rs  (HostRecords::surrender)

Invariants kept from the Rust code:
  * bank and host tier hold DISJOINT sets of experts;
  * every miss reaches the host tier first, then a background promotion
    copies into the bank and the tier surrenders its copy;
  * the ranking alone decides which experts the bank keeps (no per-layer share);
  * file reads are strictly read-only -- eviction never writes back to disk.
"""
from __future__ import annotations
from collections import Counter
from .config import ModelCfg, HardwareCfg

BANK, HOST, FILE = 0, 1, 2
TIER_NAME = ("BANK(VRAM)", "HOST(RAM)", "FILE(SSD)")


class ReuseRanking:
    """Decayed expected-use ranking over a turnover window (horizon.rs spirit).

    v0.2.0: the global decay is a scalar applied lazily on read (which is what
    the old comment already claimed but the code did not do -- it rebuilt an
    N-element list every round, O(N) per token for 15872 records).  Scores are
    stored as `contribution / m`, and `m` decays by `decay` per round; a rebase
    keeps `m` away from underflow.  Numerically this is the same quantity as
    before, at O(1) per round instead of O(N).
    """

    def __init__(self, n: int, decay: float = 0.995, prior: list[float] | None = None):
        self.n = n
        self.decay = decay
        self._raw = list(prior) if prior is not None else [0.0] * n
        self._m = 1.0
        self.rebases = 0

    def tick(self, expert: int, weight: float = 1.0):
        self._raw[expert] += weight / self._m

    def advance(self):
        """One global turnover step (cheap: a scalar multiply)."""
        self._m *= self.decay
        if self._m < 1e-3:
            self.rebase()

    def rebase(self):
        m = self._m
        self._raw = [x * m for x in self._raw]
        self._m = 1.0
        self.rebases += 1

    # Backwards-compatible name: it used to mean "multiply every score".
    def decay_all(self):
        self.advance()

    def value(self, e: int) -> float:
        return self._raw[e] * self._m

    @property
    def score(self) -> list[float]:
        return [x * self._m for x in self._raw]

    def order(self, candidates) -> list[int]:
        m = self._m
        return sorted(candidates, key=lambda e: (-self._raw[e] * m, e))

    def coldest(self, candidates, k: int) -> list[int]:
        """The k lowest-ranked records (eviction victims), one pass."""
        if k <= 0:
            return []
        m = self._m
        return sorted(candidates, key=lambda e: (self._raw[e] * m, e))[:k]


class ExpertDirectory:
    def __init__(self, m: ModelCfg, hw: HardwareCfg, ranking: ReuseRanking | None = None,
                 prior: list[float] | None = None):
        self.m, self.hw = m, hw
        self.ranking = ranking or ReuseRanking(m.expert_records)
        # v0.2.0: seed by measured popularity.  Before, every score was 0.0 and
        # `order()` fell back to record id, so the bank was seeded with ids
        # 0..767 -- the comment said "hottest experts", the code picked the
        # lowest ids.  A `prior` (e.g. Zipf mass per record, or counts from a
        # calibration trace) makes the seeding claim true.
        if prior is not None:
            assert len(prior) == m.expert_records, "prior must cover every record"
            for e, w in enumerate(prior):
                if w:
                    self.ranking.tick(e, w)
        self.bank: set[int] = set()
        self.host: set[int] = set()
        self.file: set[int] = set(range(m.expert_records))
        self.stats = Counter()
        # Seed the bank with the hottest experts ("most used experts" in README).
        hot = self.ranking.order(self.file)[:hw.vram_records]
        for e in hot:
            self._move(e, FILE, BANK)
        warm = self.ranking.order(self.file)[:hw.ram_records]
        for e in warm:
            self._move(e, FILE, HOST)
        self._check()

    def _move(self, e: int, frm: int, to: int):
        assert e in (self.bank, self.host, self.file)[frm], (e, frm, to)
        (self.bank, self.host, self.file)[frm].remove(e)
        (self.bank, self.host, self.file)[to].add(e)
        self.stats[f"{TIER_NAME[frm]}->{TIER_NAME[to]}"] += 1

    def _check(self):
        assert self.bank.isdisjoint(self.host)
        assert self.bank.isdisjoint(self.file)
        assert self.host.isdisjoint(self.file)
        assert len(self.bank | self.host | self.file) == self.m.expert_records
        assert len(self.bank) <= self.hw.vram_records
        assert len(self.host) <= self.hw.ram_records

    def tier(self, e: int) -> int:
        if e in self.bank: return BANK
        if e in self.host: return HOST
        return FILE

    def touch(self, e: int, weight: float = 1.0):
        self.ranking.tick(e, weight)

    def claim_landing(self, e: int) -> int | None:
        """A FILE miss lands into a ready HOST record. Returns evicted expert (to FILE)."""
        if self.tier(e) != FILE:
            return None
        evicted = None
        if len(self.host) >= self.hw.ram_records:
            victim = self.ranking.order(self.host)[-1]
            self._move(victim, HOST, FILE)
            evicted = victim
        self._move(e, FILE, HOST)
        self.stats["file_misses_landed"] += 1
        self._check()
        return evicted

    def land_many(self, experts) -> list[int]:
        """Batch version of claim_landing: one eviction decision for the wave.

        Mirrors experts/conveyor.rs -- a prompt group's cold experts are read
        once as its steps publish requests -- and avoids an O(n log n) ranking
        per individual record.
        """
        es = [e for e in experts if self.tier(e) == FILE]
        if not es:
            return []
        free = self.hw.ram_records - len(self.host)
        victims = self.ranking.coldest(self.host, max(0, len(es) - free))
        for v in victims:
            self._move(v, HOST, FILE)
        for e in es:
            self._move(e, FILE, HOST)
        self.stats["file_misses_landed"] += len(es)
        self._check()
        return victims

    def promote(self, e: int) -> int | None:
        """Background promotion HOST -> BANK; tier surrenders its copy. Returns demoted expert."""
        if self.tier(e) != HOST:
            return None
        demoted = None
        if len(self.bank) >= self.hw.vram_records:
            victim = self.ranking.order(self.bank)[-1]
            # exit: write back into the tier only while the ranking pays for it;
            # otherwise release straight to FILE (weights are read-only).
            if len(self.host) < self.hw.ram_records:
                self._move(victim, BANK, HOST)
            else:
                self._move(victim, BANK, FILE)
                demoted = victim
            self.stats["bank_exits"] += 1
        self._move(e, HOST, BANK)
        self.stats["promotions"] += 1
        self._check()
        return demoted

    def residency(self) -> dict:
        return {"bank": len(self.bank), "host": len(self.host), "file": len(self.file)}

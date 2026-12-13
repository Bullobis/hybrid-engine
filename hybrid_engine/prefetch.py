"""MTP-extended expert prefetch horizon.

This is the novel junction of the three projects:

 * MiniMax-M2/M2.5/M2.7 train MTP modules (K=1 -> K=3) whose draft tokens are
   meant for multi-step speculative decoding; MNN realises the same contract in
   speculative_decoding/mtp.cpp (mDraftLength, draftVerify, mMtpMeta->remove).
 * Magnitude's executor predicts and prefetches "upcoming experts" and owns a
   token-clock horizon: experts/horizon.rs (Tokens, Window, Tier, RegimeEpoch),
   experts/conveyor.rs (a prompt group's cold experts read once),
   experts/watcher/* (DEPTHS, AheadOf, DecodeRow).
 * Here a K-step draft turns the 1-token lookahead into a (K+1)-token
   prefetch window, which is exactly what makes asynchronous tier DMA useful.

A verification failure rolls back the speculative window: the in-flight /
landed experts of rejected tokens become ordinary residency candidates rather
than committed work (mirrors `mMtpMeta->remove = drafts.size() - i_dft`).
"""
from __future__ import annotations
import random
from .config import ModelCfg, HardwareCfg
from .directory import ExpertDirectory, FILE


class RouterPredictor:
    """Zipf-skewed router plus a lookahead predictor of given accuracy."""

    def __init__(self, m: ModelCfg, accuracy: float, seed: int,
                 inertia: float = 0.0):
        self.m, self.accuracy, self.inertia = m, accuracy, inertia
        self.rng = random.Random(seed)
        n = m.experts
        self.weights = [1.0 / (i + 1) ** m.zipf_alpha for i in range(n)]
        self.prev: dict[int, list[int]] = {}

    def sample_topk(self, k: int) -> list[int]:
        chosen = set()
        while len(chosen) < k:
            chosen.add(self.rng.choices(range(self.m.experts), weights=self.weights, k=1)[0])
        return sorted(chosen)

    def routes_for(self, step: int) -> dict[int, list[int]]:
        # Global record id = layer * experts_per_layer + local expert index.
        out = {}
        for layer in range(self.m.layers):
            if self.prev.get(layer) and self.rng.random() < self.inertia:
                carry = self.rng.sample(self.prev[layer],
                                        max(1, self.m.topk // 2))
                fresh = [e for e in self.sample_topk(self.m.topk)
                         if e not in carry]
                local = (carry + fresh)[: self.m.topk]
            else:
                local = self.sample_topk(self.m.topk)
            out[layer] = [layer * self.m.experts + e for e in local]
        self.prev = {k: [e - k * self.m.experts for e in v]
                     for k, v in out.items()}
        return out

    def prior_records(self) -> list[float]:
        """Cold-start prior: Zipf mass of each expert record id (layer-major).

        Used to seed the host/bank tiers by measured-style popularity instead of
        by record id.  In a deployed engine this vector comes from a calibration
        trace; here it is the same Zipf prior the router samples from.
        """
        out = [0.0] * self.m.expert_records
        for layer in range(self.m.layers):
            base = layer * self.m.experts
            for i, w in enumerate(self.weights):
                out[base + i] = w
        return out

    def predict(self, truth: dict, rng: random.Random) -> dict:
        if rng.random() < self.accuracy:
            return {k: list(v) for k, v in truth.items()}
        return {k: [k * self.m.experts + e for e in self.sample_topk(self.m.topk)]
                for k in truth}


class PrefetchHorizon:
    """Prefetch issue queue whose *landing* happens at completion time.

    v0.2.0: landing used to happen synchronously inside `schedule()`, so a
    prefetched expert was already in HOST the instant the read was issued --
    the simulator could not represent a late arrival at all, and every
    prefetched request counted as a hit even when its DMA finished after the
    step that needed it.  Now `schedule()` only records `ready[e] = issue +
    read_ms`; `drain(now)` lands everything that has completed by `now`, and
    anything still in `ready` when the step starts is a *late* request.
    """

    def __init__(self, m: ModelCfg, hw: HardwareCfg, directory: ExpertDirectory,
                 steps: int, reader):
        self.m, self.hw, self.dir = m, hw, directory
        self.steps = max(1, steps)
        self.reader = reader
        self.ready: dict[int, float] = {}      # expert -> completion time (still in flight)
        self.issued_set: set[int] = set()      # every expert a read was issued for
        self.used_set: set[int] = set()        # every expert some step actually needed
        self.issued = 0
        self.landed = 0
        self.rollback_events = 0               # rejected-only waves (mMtpMeta->remove)
        self.reuse_hits = 0

    # -- completion clock -------------------------------------------------
    def drain(self, now: float) -> list[int]:
        """Land every pending expert whose DMA has completed by `now`."""
        done = [e for e, t in self.ready.items() if t <= now]
        if done:
            done.sort(key=lambda e: self.ready[e])
            self.dir.land_many(done)
            for e in done:
                del self.ready[e]
            self.landed += len(done)
        return done

    def land_at(self, e: int, t: float):
        """Synchronous landing (a blocking read): usable at time `t`."""
        self.ready[e] = t
        self.issued_set.add(e)
        self.issued += 1
        self.used_set.add(e)

    def late(self, now: float) -> set[int]:
        """Issued, not yet completed: these are the requests that became stalls."""
        return {e for e, t in self.ready.items() if t > now}

    @property
    def wasted(self) -> int:
        """Issued reads whose expert no step ever needed (rejected drafts, mispredict)."""
        return len(self.issued_set - self.used_set)

    @staticmethod
    def file_range(e: int, m: ModelCfg) -> tuple[int, int]:
        start = e * m.expert_bytes
        return (start, start + m.expert_bytes)

    def _dma_ms(self) -> float:
        return self.m.expert_bytes / (self.hw.dma_bw_GBs * 1e9) * 1000.0

    def schedule(self, now: float, future: list[dict]) -> list[tuple[int, float]]:
        """Issue reads for experts in the horizon; return (expert, ready_time)."""
        out = []
        # Conveyor semantics: collect cold experts of the whole window, read once.
        cold = []
        for routes in future[: self.steps]:
            for layer in routes.values():
                for e in layer:
                    if self.dir.tier(e) == FILE and e not in self.ready:
                        cold.append(e)
        if cold:
            read_ms = self.reader.request([self.file_range(e, self.m) for e in cold])
            # Landing is deferred to `drain()`: the bytes are in flight, not in
            # the host tier.  Promotion into the bank is a separate background
            # decision, so a mispredicted prefetch cannot evict a hot record.
            for e in cold:
                t = now + read_ms
                self.ready[e] = t
                self.issued_set.add(e)
                self.issued += 1
                out.append((e, t))
        return out

    def usable(self, e: int, now: float) -> bool:
        t = self.dir.tier(e)
        if t != FILE:
            return True
        return e in self.ready and self.ready[e] <= now

    def rollback(self, experts: set[int]):
        """Rejected draft tokens: their speculative work is not committed.

        v0.2.0: `wasted` is no longer incremented here.  The old version counted
        only experts still stuck in FILE and then cleared the whole inflight
        set, so (a) a read that had already landed into HOST was not billed,
        and (b) clearing inflight let the same expert be re-issued next round,
        double counting the bytes.  Waste is now a property computed from
        `issued_set - used_set`, which is invariant to tier and to landing
        order; this method only records that a rollback happened.
        """
        self.rollback_events += 1

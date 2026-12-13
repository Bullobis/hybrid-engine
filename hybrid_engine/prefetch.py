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

    def predict(self, truth: dict, rng: random.Random) -> dict:
        if rng.random() < self.accuracy:
            return {k: list(v) for k, v in truth.items()}
        return {k: [k * self.m.experts + e for e in self.sample_topk(self.m.topk)]
                for k in truth}


class PrefetchHorizon:
    def __init__(self, m: ModelCfg, hw: HardwareCfg, directory: ExpertDirectory,
                 steps: int, reader):
        self.m, self.hw, self.dir = m, hw, directory
        self.steps = max(1, steps)
        self.reader = reader
        self.ready: dict[int, float] = {}      # expert -> time it is usable in BANK
        self.inflight: set[int] = set()
        self.issued = 0
        self.wasted = 0                         # issued for eventually-rejected drafts
        self.reuse_hits = 0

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
                    if self.dir.tier(e) == FILE and e not in self.inflight:
                        self.inflight.add(e)
                        cold.append(e)
        if cold:
            read_ms = self.reader.request([self.file_range(e, self.m) for e in cold])
            # Land into the HOST tier (staging -> host tier), one ranking
            # decision for the whole conveyor wave.  Promotion into the bank
            # is a separate background decision, so a mispredicted prefetch
            # cannot evict a hot bank record.
            self.dir.land_many(cold)
            for e in cold:
                t = now + read_ms
                self.ready[e] = t
                self.issued += 1
                out.append((e, t))
        return out

    def usable(self, e: int, now: float) -> bool:
        t = self.dir.tier(e)
        if t != FILE:
            return True
        return e in self.ready and self.ready[e] <= now

    def rollback(self, experts: set[int]):
        """Rejected draft tokens: their speculative work is not committed."""
        for e in experts:
            if e in self.inflight and self.dir.tier(e) == FILE:
                self.wasted += 1
        self.inflight.clear()

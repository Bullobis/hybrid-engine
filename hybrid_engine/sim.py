"""Event-driven decode simulator combining all three projects.

Pipeline per verification round:
  [MTP draft window] -> [router lookahead] -> [expert prefetch over
  VRAM/RAM/SSD tiers] -> [async DMA landing] -> [one parallel verify pass]
  -> [accept / rollback (mMtpMeta->remove semantics)].

All times are milliseconds; everything is deterministic given SimCfg.seed.
"""
from __future__ import annotations
import random
from dataclasses import dataclass, field
from .config import ModelCfg, HardwareCfg, SimCfg
from .directory import ExpertDirectory, ReuseRanking, FILE
from .prefetch import RouterPredictor, PrefetchHorizon
from .ssd import make_reader


def worst_case_toks_per_s(m: ModelCfg, hw: HardwareCfg) -> float:
    """If every activated expert record had to come from SSD, no reuse at all."""
    bytes_per_token = m.layers * m.topk * m.expert_bytes
    return hw.ssd_bw_GBs * 1e9 / bytes_per_token


@dataclass
class Result:
    cfg: dict
    tokens: int = 0
    elapsed_ms: float = 0.0
    compute_ms: float = 0.0
    stall_ms: float = 0.0
    sync_ms: float = 0.0
    ssd_bytes: int = 0
    issued: int = 0
    wasted: int = 0
    expert_requests: int = 0
    hit_requests: int = 0
    rounds: int = 0
    accepted: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def toks_per_s(self) -> float:
        return self.tokens / (self.elapsed_ms / 1000.0) if self.elapsed_ms else 0.0

    @property
    def hit_rate(self) -> float:
        return self.hit_requests / self.expert_requests if self.expert_requests else 0.0

    @property
    def ssd_GB_per_token(self) -> float:
        return self.ssd_bytes / 1e9 / self.tokens if self.tokens else 0.0

    def as_dict(self) -> dict:
        return {
            **self.cfg,
            "tokens": self.tokens,
            "toks_per_s": round(self.toks_per_s, 2),
            "elapsed_ms": round(self.elapsed_ms, 1),
            "hit_rate": round(self.hit_rate, 4),
            "ssd_GB_per_token": round(self.ssd_GB_per_token, 4),
            "ssd_bytes": self.ssd_bytes,
            "issued": self.issued,
            "wasted": self.wasted,
            "rounds": self.rounds,
            "accepted": self.accepted,
            "compute_ms": round(self.compute_ms, 1),
            "stall_ms": round(self.stall_ms, 1),
            "sync_ms": round(self.sync_ms, 1),
            "worst_case_bound_toks_per_s": round(self.extra.get("worst_case_bound", 0), 3),
            "residency": self.extra.get("residency"),
            "directory_moves": self.extra.get("directory_moves"),
            "page_cache_MB": self.extra.get("page_cache_MB", 0),
        }


class Simulation:
    def __init__(self, m: ModelCfg, hw: HardwareCfg, s: SimCfg):
        self.m, self.hw, self.s = m, hw, s
        self.rng = random.Random(s.seed)
        # Independent streams: prefetch prediction must not perturb acceptance
        # sampling (otherwise A/B comparisons differ for the wrong reason).
        self.predict_rng = random.Random(s.seed ^ 0x5EED)
        self.predictor = RouterPredictor(m, s.predict_accuracy, s.seed,
                                         s.route_inertia)
        self.dir = ExpertDirectory(m, hw, ReuseRanking(m.expert_records))
        self.reader = make_reader(hw)
        self.window = s.draft_len + 1 if s.enable_mtp else 1
        horizon_steps = s.prefetch_steps or (self.window if s.enable_prefetch else 1)
        self.horizon = PrefetchHorizon(m, hw, self.dir, horizon_steps, self.reader)
        self.routes = [self.predictor.routes_for(i) for i in range(s.tokens + horizon_steps + 4)]

    @staticmethod
    def _union(routes: dict) -> set[int]:
        out = set()
        for v in routes.values():
            out.update(v)
        return out

    def run(self) -> Result:
        m, hw, s = self.m, self.hw, self.s
        r = Result(cfg={
            "model": m.name, "hardware": hw.name, "ssd_policy": hw.ssd_policy,
            "ssd_bw_GBs": hw.ssd_bw_GBs, "prefetch_steps": self.horizon.steps,
            "predict_accuracy": s.predict_accuracy, "accept_rate": s.accept_rate,
            "draft_len": s.draft_len if s.enable_mtp else 0,
            "kv_mode": s.kv_mode, "kv_quant": s.kv_quant,
            "vram_records": hw.vram_records, "ram_records": hw.ram_records,
        })
        now, step, produced = 0.0, 0, 0
        dma_ms = m.expert_bytes / (hw.dma_bw_GBs * 1e9) * 1000.0
        compute_base = hw.compute_ms(m)

        while produced < s.tokens:
            w = self.window
            # 1) Lookahead: while this verification pass runs, prefetch the
            # experts of the *next* window (MTP draft tokens widen the horizon).
            # Reads issued now overlap the compute below; ready[] is absolute.
            if s.enable_prefetch:
                future = [self.predictor.predict(self.routes[min(step + w + i, len(self.routes) - 1)], self.predict_rng)
                          for i in range(self.horizon.steps)]
                self.horizon.schedule(now, future)

            # 2) Experts needed by this verification pass.
            needed = set()
            for i in range(w):
                needed |= self._union(self.routes[min(step + i, len(self.routes) - 1)])

            prefetched_wait = 0.0
            sync = []
            for e in needed:
                t = self.dir.tier(e)
                if t != FILE:
                    continue
                if e in self.horizon.ready and self.horizon.ready[e] > now:
                    prefetched_wait = max(prefetched_wait, self.horizon.ready[e] - now)
                else:
                    # Never prefetched, or evicted back to FILE after landing.
                    sync.append(e)

            sync_wait = 0.0
            if sync:
                sync_wait = self.reader.request([self.horizon.file_range(e, m) for e in sync])
                self.dir.land_many(sync)
                for e in sync:
                    self.horizon.ready[e] = now + sync_wait
            wait = max(prefetched_wait, sync_wait)
            r.stall_ms += prefetched_wait
            r.sync_ms += sync_wait
            now += wait

            # 3) One parallel verify pass (MNN mtp.cpp: forwardVec(drafts)).
            c = compute_base * (1.0 + 0.20 * (w - 1))
            now += c
            r.compute_ms += c

            # 4) Accept / reject draft tokens.
            i_dft = 1
            if s.enable_mtp:
                while i_dft < w and self.rng.random() < s.accept_rate:
                    i_dft += 1
            rejected = set()
            for i in range(i_dft, w):
                rejected |= self._union(self.routes[min(step + i, len(self.routes) - 1)])
            # Accepted tokens' experts are never "wasted" work.
            accepted_experts = set()
            for i in range(i_dft):
                accepted_experts |= self._union(self.routes[min(step + i, len(self.routes) - 1)])
            self.horizon.rollback(rejected - accepted_experts)

            # 5) Feed the reuse ranking (Magnitude: measured from completed steps).
            if s.enable_reuse_ranking:
                self.dir.ranking.decay_all()
                for e in accepted_experts:
                    self.dir.touch(e)

            r.expert_requests += len(needed)
            r.hit_requests += len(needed) - len(sync)
            r.rounds += 1
            r.accepted += i_dft
            produced += i_dft
            step += i_dft
            now += 0.0

        r.tokens = produced
        r.elapsed_ms = now
        r.ssd_bytes = self.reader.bytes_read
        r.issued = self.horizon.issued
        r.wasted = self.horizon.wasted
        r.extra = {
            "worst_case_bound": worst_case_toks_per_s(m, hw),
            "residency": self.dir.residency(),
            "directory_moves": dict(self.dir.stats),
            "page_cache_MB": getattr(self.reader, "page_bytes", 0) / (1024 ** 2),
        }
        return r


def run(m: ModelCfg | None = None, hw: HardwareCfg | None = None,
        s: SimCfg | None = None) -> Result:
    return Simulation(m or ModelCfg(), hw or HardwareCfg(), s or SimCfg()).run()

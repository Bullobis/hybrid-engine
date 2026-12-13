"""Router-lookahead predictor trained on measured route traces.

Corresponds to Magnitude's `experts/reuse.rs` idea of "every row's router keys
and their measured carry forward", and to the drafter-calibration step in the
design doc: replace a fixed Zipf prior with a measured transition table, then
check whether the prefetch hit rate actually improves.

The trace generator carries *inertia* (an expert selected at step t is more
likely to be selected again at t+1), which is what makes carry-forward useful.
With independent Zipf draws a transition table degenerates to the global
popularity ranking -- that negative result is also tested explicitly.
"""
from __future__ import annotations
import random
from collections import defaultdict
from .config import ModelCfg


class TraceGenerator:
    """Zipf popularity + step-to-step carry (inertia), deterministic by seed."""

    def __init__(self, m: ModelCfg, seed: int = 7, inertia: float = 0.55,
                 experts_per_layer: int | None = None):
        self.m, self.inertia = m, inertia
        self.rng = random.Random(seed)
        self.n = experts_per_layer or m.experts
        self.weights = [1.0 / (i + 1) ** m.zipf_alpha for i in range(self.n)]

    def step(self, prev: list[int] | None = None) -> list[int]:
        k = self.m.topk
        if prev and self.rng.random() < self.inertia:
            # Carry forward a few of the previous step's experts.
            carry = self.rng.sample(prev, min(len(prev), max(1, k // 2)))
            rest = [e for e in self._draw(k) if e not in carry]
            return sorted((carry + rest)[:k])
        return self._draw(k)

    def _draw(self, k: int) -> list[int]:
        out = set()
        while len(out) < k:
            out.add(self.rng.choices(range(self.n), weights=self.weights, k=1)[0])
        return sorted(out)

    def trace(self, steps: int) -> list[list[int]]:
        out, prev = [], None
        for _ in range(steps):
            prev = self.step(prev)
            out.append(prev)
        return out


class PopularityBaseline:
    """Magnitude-free baseline: always predict the globally hottest experts."""

    def fit(self, trace: list[list[int]], n: int, k: int):
        cnt = defaultdict(int)
        for row in trace:
            for e in row: cnt[e] += 1
        self.pred = [e for e, _ in sorted(cnt.items(), key=lambda x: (-x[1], x[0]))[:k]]
        return self

    def predict(self, prev: list[int] | None) -> list[int]:
        return list(self.pred)


class WindowedReusePredictor:
    """Magnitude reuse.rs in miniature: decayed expected uses over a turnover
    window (horizon.rs's Window/Tally), not the whole history."""

    def __init__(self, window: int = 32, decay: float = 0.97):
        from collections import deque
        self.window, self.decay = window, decay
        self.rows: deque = deque(maxlen=window)
        self.k, self.n = 0, 0

    def fit(self, trace: list[list[int]], n: int, k: int):
        self.n, self.k = n, k
        for row in trace[-self.window:]:
            self.observe(row)
        return self

    def observe(self, row: list[int]):
        self.rows.append(list(row))

    def _score(self) -> dict[int, float]:
        s: dict[int, float] = defaultdict(float)
        for age, row in enumerate(reversed(self.rows)):
            w = self.decay ** age
            for e in row: s[e] += w
        return s

    def predict(self, prev: list[int] | None) -> list[int]:
        s = self._score()
        if len(s) < self.k:
            for e in range(self.n):
                if e not in s: s[e] = 0.0
        return [e for e, _ in sorted(s.items(), key=lambda x: (-x[1], x[0]))[:self.k]]


class CooccurrencePredictor:
    """First-order carry-forward table: P(next expert | previous expert set)."""

    def __init__(self, decay: float = 0.9, floor: int = 2):
        self.decay, self.floor = decay, floor
        self.table: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
        self.global_cnt: dict[int, float] = defaultdict(float)
        self.k, self.n = 0, 0

    def fit(self, trace: list[list[int]], n: int, k: int):
        self.n, self.k = n, k
        for prev, cur in zip(trace, trace[1:]):
            # v0.2.0: dropped `self.global_cnt.update()` -- defaultdict.update()
            # with no argument is a no-op that only looked like accounting.
            for e in cur: self.global_cnt[e] += 1.0
            for p in prev:
                row = self.table[p]
                for e in row: row[e] *= self.decay
                for e in cur: row[e] += 1.0
        return self

    def predict(self, prev: list[int] | None) -> list[int]:
        score = defaultdict(float)
        if prev:
            for p in prev:
                for e, w in self.table.get(p, {}).items():
                    score[e] += w
        # Blend with the global prior for unseen experts (smoothing).
        for e, w in self.global_cnt.items():
            score[e] += w * 0.02
        if len(score) < self.k:
            for e in range(self.n):
                if e not in score: score[e] = 0.0
        return [e for e, _ in sorted(score.items(), key=lambda x: (-x[1], x[0]))[:self.k]]


def evaluate(trace: list[list[int]], n: int, k: int, train_frac: float = 0.6) -> dict:
    """Top-k precision of the predicted set against the true next step."""
    cut = int(len(trace) * train_frac)
    train, test = trace[:cut], trace[cut:]
    models = {"popularity": PopularityBaseline().fit(train, n, k),
              "cooccurrence": CooccurrencePredictor().fit(train, n, k),
              "windowed_reuse": WindowedReusePredictor().fit(train, n, k)}
    out = {}
    for name, mdl in models.items():
        hits = 0
        for prev, cur in zip(test, test[1:]):
            p = set(mdl.predict(prev))
            hits += len(p & set(cur))
            if hasattr(mdl, "observe"):
                mdl.observe(cur)   # online turnover window, as in reuse.rs
        out[name] = round(hits / (len(test) - 1) / k, 4)
    out["random_baseline"] = round(k / n, 4)
    out["train_steps"], out["test_steps"] = len(train), len(test)
    return out

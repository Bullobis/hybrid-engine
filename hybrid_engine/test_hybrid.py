"""Run: python3 -m unittest hybrid_engine.test_hybrid -v"""
import unittest, os, tempfile
from .config import ModelCfg, HardwareCfg, SimCfg
from .directory import ExpertDirectory, ReuseRanking, BANK, HOST
from .ssd import align, UncachedReader, MmapReader
from .kv import kv_bytes, prefix_cacheable
from .sim import Simulation, worst_case_toks_per_s
from .store import ExpertStore, FileReader, DirectFileReader, io_benchmark
from .kernel import make_packed, dequant_ref, fused_dequant_gemv, naive_gemv, packed_bytes
from .router import TraceGenerator, evaluate, WindowedReusePredictor


class TestDirectory(unittest.TestCase):
    def setUp(self):
        self.m = ModelCfg(layers=4, experts=32, topk=2)
        self.hw = HardwareCfg(vram_records=16, ram_records=48)
        self.d = ExpertDirectory(self.m, self.hw, ReuseRanking(self.m.expert_records))

    def test_invariants_on_init(self):
        self.assertEqual(len(self.d.bank), 16)
        self.assertEqual(len(self.d.host), 48)
        self.assertTrue(self.d.bank.isdisjoint(self.d.host))
        self.assertEqual(len(self.d.bank | self.d.host | self.d.file),
                         self.m.expert_records)

    def test_landing_then_promotion_surrenders(self):
        e = next(iter(self.d.file))
        self.d.claim_landing(e)
        self.assertEqual(self.d.tier(e), HOST)
        self.d.promote(e)
        self.assertEqual(self.d.tier(e), BANK)
        self.assertTrue(self.d.bank.isdisjoint(self.d.host))
        self.assertEqual(self.d.stats["promotions"], 1)

    def test_eviction_is_read_only(self):
        for e in sorted(self.d.file)[:self.hw.ram_records + 20]:
            self.d.claim_landing(e)
            self.assertTrue(self.d.bank.isdisjoint(self.d.host))
            self.assertLessEqual(len(self.d.host), self.hw.ram_records)
        self.assertEqual(len(self.d.bank | self.d.host | self.d.file),
                         self.m.expert_records)

    def test_batch_landing_matches_sequential_invariants(self):
        self.d.land_many(sorted(self.d.file)[:40])
        self.assertLessEqual(len(self.d.host), self.hw.ram_records)
        self.assertEqual(self.d.stats["file_misses_landed"] >= 40, True)
        self.assertEqual(len(self.d.bank | self.d.host | self.d.file),
                         self.m.expert_records)


class TestRanking(unittest.TestCase):
    def test_lazy_decay_equals_explicit_rebuild(self):
        from hybrid_engine.directory import ReuseRanking
        import random
        rng = random.Random(5)
        a = ReuseRanking(16, decay=0.9)
        ref = [0.0] * 16
        for step in range(40):
            for _ in range(3):
                e = rng.randrange(16)
                a.tick(e, 1.0)
                ref[e] += 1.0
            a.advance()
            ref = [x * 0.9 for x in ref]
        self.assertLess(max(abs(a.value(e) - ref[e]) for e in range(16)), 1e-9)
        expect = sorted(range(16), key=lambda e: (-ref[e], e))
        self.assertEqual(a.order(range(16)), expect)

    def test_lazy_decay_does_not_rebuild_every_round(self):
        from hybrid_engine.directory import ReuseRanking
        r = ReuseRanking(4096, decay=0.995)
        ids = [id(r._raw)]
        for _ in range(500):
            r.advance()
        self.assertEqual(ids[0], id(r._raw))   # same list object: O(1) per round

    def test_cold_start_seeded_by_prior(self):
        from hybrid_engine.directory import ExpertDirectory
        m = ModelCfg(layers=4, experts=8, topk=2)
        hw = HardwareCfg(vram_records=4, ram_records=8)
        prior = [0.0] * m.expert_records
        for layer in range(m.layers):
            prior[layer * m.experts + 5] = 100.0     # expert 5 of each layer is hot
        d = ExpertDirectory(m, hw, prior=prior)
        self.assertEqual(len(d.bank), 4)
        self.assertTrue(all(e % m.experts == 5 for e in d.bank))


class TestSSD(unittest.TestCase):
    def test_align_coalesce(self):
        self.assertEqual(align([(1, 5000), (4096, 9000)], 4096), [(0, 12288)])

    def test_uncached_has_no_page_cache(self):
        hw = HardwareCfg(ssd_policy="uncached")
        rd = UncachedReader(hw)
        ms = rd.request([(0, 8 * 1024 * 1024)])
        self.assertGreater(ms, 0)
        self.assertEqual(rd.page_bytes, 0)
        self.assertEqual(rd.bytes_read, 8 * 1024 * 1024)

    def test_mmap_eviction_is_fifo_not_arbitrary(self):
        hw = HardwareCfg(ssd_policy="mmap", page_cache_MB=0)
        rd = MmapReader(hw)
        rd.capacity = 2 * 4096            # exactly two pages
        rd.request([(0, 4096)])
        rd.request([(4096, 8192)])
        rd.request([(8192, 12288)])       # evicts page 0 (oldest)
        self.assertEqual(list(rd.cache), [1, 2])
        before = rd.bytes_read
        rd.request([(0, 4096)])           # page 0 is gone -> one disk read
        self.assertEqual(rd.bytes_read - before, 4096)

    def test_mmap_cache_hits_cost_no_disk_read(self):
        hw = HardwareCfg(ssd_policy="mmap", page_cache_MB=64)
        rd = MmapReader(hw)
        a = rd.request([(0, 4096)])
        b = rd.request([(0, 4096)])
        self.assertGreaterEqual(a, b)
        self.assertEqual(rd.bytes_read, 4096)
        self.assertEqual(rd.page_bytes, 4096)


class TestKV(unittest.TestCase):
    def setUp(self):
        self.m = ModelCfg()

    def test_linear_state_is_length_independent(self):
        self.assertEqual(kv_bytes(self.m, 1000, "linear"),
                         kv_bytes(self.m, 100000, "linear"))

    def test_full_attention_grows_linearly(self):
        self.assertAlmostEqual(kv_bytes(self.m, 20000, "full") /
                               kv_bytes(self.m, 10000, "full"), 2.0, places=3)

    def test_mnn_quant_reduces_kv(self):
        self.assertLess(kv_bytes(self.m, 65536, "full", "mnn"),
                        kv_bytes(self.m, 65536, "full", "fp16"))

    def test_prefix_cache_tradeoff(self):
        self.assertTrue(prefix_cacheable("full"))
        self.assertFalse(prefix_cacheable("hybrid_linear"))


class TestSimulation(unittest.TestCase):
    def setUp(self):
        self.m = ModelCfg(layers=8, experts=32, topk=2)
        # 8*32 = 256 records; only 128 fit in VRAM+RAM => real FILE misses.
        self.hw = HardwareCfg(vram_records=32, ram_records=96, ssd_bw_GBs=3.5)
        self.s = SimCfg(tokens=60, seed=7)

    def test_deterministic(self):
        a = Simulation(self.m, self.hw, self.s).run().as_dict()
        b = Simulation(self.m, self.hw, self.s).run().as_dict()
        self.assertEqual(a, b)

    def test_prefetch_beats_no_prefetch(self):
        off = Simulation(self.m, self.hw,
                         SimCfg(tokens=60, seed=7, enable_prefetch=False)).run()
        on = Simulation(self.m, self.hw,
                        SimCfg(tokens=60, seed=7, enable_prefetch=True)).run()
        self.assertGreaterEqual(on.toks_per_s, off.toks_per_s)

    def test_beats_no_reuse_bound(self):
        r = Simulation(self.m, self.hw, self.s).run()
        bound = worst_case_toks_per_s(self.m, self.hw)
        self.assertGreater(r.toks_per_s, bound)
        self.assertGreater(r.hit_rate, 0.5)

    def test_wider_window_issues_more_and_late_hits_rise(self):
        """v0.2.0: the v0.1.0 claim "wider window => higher hit rate" was an
        artifact of counting late arrivals as hits.  Under strict accounting the
        strict rate is flat-to-slightly-worse while the *issued* bytes and the
        late fraction both go up -- i.e. a wider window buys arrival, not
        readiness, and the cost is real."""
        base = dict(tokens=120, seed=7, predict_accuracy=1.0, accept_rate=1.0,
                    draft_len=2)
        w1 = Simulation(self.m, self.hw, SimCfg(**base, prefetch_steps=1)).run()
        w3 = Simulation(self.m, self.hw, SimCfg(**base, prefetch_steps=3)).run()
        self.assertGreater(w3.issued, w1.issued)
        self.assertGreater(w3.late_requests, w1.late_requests)
        self.assertGreater(w3.hit_rate_incl_late, w1.hit_rate_incl_late)
        self.assertLessEqual(abs(w3.hit_rate - w1.hit_rate), 0.10)

    def test_accounting_partitions_every_request(self):
        r = Simulation(self.m, self.hw, self.s).run()
        self.assertEqual(r.hit_requests + r.late_requests + r.miss_requests,
                         r.expert_requests)
        self.assertLessEqual(r.hit_rate, r.hit_rate_incl_late)
        self.assertGreater(r.expert_requests, 0)

    def test_time_axis_charges_every_wait(self):
        """A read that was issued but had not landed must show up as stall time."""
        m = ModelCfg(layers=4, experts=16, topk=2)
        hw = HardwareCfg(vram_records=8, ram_records=16, ssd_bw_GBs=0.5)
        r = Simulation(m, hw, SimCfg(tokens=40, seed=3, draft_len=2,
                                     prefetch_steps=3, predict_accuracy=1.0)).run()
        self.assertGreater(r.late_requests, 0)
        self.assertGreater(r.stall_ms, 0)
        # elapsed = compute + waits (stall and sync overlap, so this is a bound)
        self.assertGreaterEqual(r.elapsed_ms + 1e-6, r.compute_ms)
        self.assertLessEqual(max(r.stall_ms, r.sync_ms), r.elapsed_ms + 1e-6)

    def test_promotion_reaches_the_bank(self):
        r = Simulation(self.m, self.hw, self.s).run()
        self.assertGreater(r.extra["promotions"], 0)
        self.assertEqual(r.extra["residency"]["bank"], self.hw.vram_records)

    def test_window_has_a_bandwidth_limited_optimum(self):
        base = dict(tokens=120, seed=7, predict_accuracy=1.0, accept_rate=1.0,
                    draft_len=2)
        speeds = [Simulation(self.m, self.hw,
                             SimCfg(**base, prefetch_steps=k)).run().toks_per_s
                  for k in (1, 2, 3, 6)]
        self.assertGreater(max(speeds), speeds[-1])
        self.assertGreater(max(speeds), speeds[0])


class TestStore(unittest.TestCase):
    """Real on-disk backend: 4 KiB aligned records, read-only session streams."""

    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".bin")
        self.tmp.close()
        self.path = self.tmp.name
        self.st = ExpertStore(self.path, records=32, record_bytes=8192, seed=3)

    def tearDown(self):
        self.st.close()
        for p in (self.path, self.path.replace(".bin", ".index.json")):
            if os.path.exists(p):
                os.unlink(p)

    def test_create_open_and_layout(self):
        meta = self.st.create()
        self.assertEqual(meta["align"], 4096)
        self.assertEqual(meta["total_bytes"], 32 * 8192)
        self.assertEqual(os.path.getsize(self.path), 32 * 8192)
        m2 = self.st.open()
        self.assertEqual(m2["records"], 32)
        self.assertEqual(self.st.range_of(5), (5 * 8192, 6 * 8192))

    def test_uncached_and_cached_reads_return_full_bytes(self):
        self.st.create()
        self.st.open()
        rs = self.st.ranges([0, 1, 7, 31])
        for policy in ("cached", "uncached"):
            rd = FileReader(self.st, policy)
            ms, n = rd.request(rs)
            self.assertEqual(n, 4 * 8192)
            self.assertGreaterEqual(ms, 0)
            self.assertEqual(rd.bytes_read, n)
        unc = FileReader(self.st, "uncached")
        unc.request(rs)
        self.assertGreater(unc.cache_drops, 0)
        self.assertEqual(FileReader(self.st, "cached").cache_drops, 0)

    def test_direct_reader_falls_back_without_crashing(self):
        self.st.create()
        self.st.open()
        rd = DirectFileReader(self.st)
        ms, n = rd.request(self.st.ranges([2, 3]))
        self.assertEqual(n, 2 * 8192)
        self.assertGreaterEqual(rd.direct_ok + rd.direct_failed, 0)
        rd.close()

    def test_io_benchmark_runs(self):
        d = io_benchmark(self.path, records=32, record_bytes=8192,
                         rounds=2, reads_per_round=4)
        self.assertEqual(len(d["runs"]), 4)
        self.assertIn("coalesce", d)
        self.assertTrue(all(r["bytes"] > 0 for r in d["runs"]))
        self.assertIn("policy", d["runs"][0])


class TestKernel(unittest.TestCase):
    """MNN-style dequant + fused GEMV must agree with the materialised reference."""

    def test_pack_dequant_roundtrip_all_bit_widths(self):
        import random
        rng = random.Random(1)
        for bits in (8, 4, 2, 3):
            n, maxv = 137, (1 << bits) - 1
            v = [rng.randint(0, maxv) for _ in range(n)]
            b = make_packed(v, bits)
            self.assertEqual(len(b), packed_bytes(n, bits))
            got = dequant_ref(b, n, 1.0, 0.0, bits)
            self.assertTrue(all(abs(g - t) < 1e-9 for g, t in zip(got, v)))

    def test_scale_and_zero(self):
        b = make_packed([0, 3, 7, 15], 4)
        got = dequant_ref(b, 4, 0.25, -0.5, 4)
        self.assertTrue(all(abs(g - (v * 0.25 - 0.5)) < 1e-9
                            for g, v in zip(got, [0, 3, 7, 15])))

    def test_fused_gemv_equals_naive(self):
        import random
        rng = random.Random(2)
        rows, cols = 8, 16
        for bits in (8, 4, 2, 3):
            w = [rng.randint(0, (1 << bits) - 1) for _ in range(rows * cols)]
            src = make_packed(w, bits)
            x = [rng.random() for _ in range(cols)]
            a = fused_dequant_gemv(src, x, rows, cols, 0.25, -0.5, bits, block=5)
            b = naive_gemv(src, x, rows, cols, 0.25, -0.5, bits)
            self.assertLess(max(abs(i - j) for i, j in zip(a, b)), 1e-9)


class TestRouter(unittest.TestCase):
    def test_popularity_beats_random_and_fields_complete(self):
        m = ModelCfg()
        tr = TraceGenerator(m, seed=7, inertia=0.55).trace(300)
        d = evaluate(tr, m.experts, m.topk)
        self.assertGreater(d["popularity"], d["random_baseline"])
        for k in ("popularity", "cooccurrence", "windowed_reuse"):
            self.assertIn(k, d)
        self.assertGreater(d["train_steps"], 0)

    def test_inertia_increases_predictability(self):
        m = ModelCfg()
        lo = evaluate(TraceGenerator(m, seed=7, inertia=0.0).trace(300),
                      m.experts, m.topk)
        hi = evaluate(TraceGenerator(m, seed=7, inertia=0.9).trace(300),
                      m.experts, m.topk)
        self.assertGreater(hi["popularity"], lo["popularity"])

    def test_windowed_reuse_keeps_bounded_window(self):
        m = ModelCfg()
        tr = TraceGenerator(m, seed=7).trace(200)
        p = WindowedReusePredictor(window=16).fit(tr[:100], m.experts, m.topk)
        self.assertLessEqual(len(p.rows), 16)
        self.assertEqual(len(p.predict(tr[100])), m.topk)
        for row in tr[100:120]:
            p.observe(row)
        self.assertLessEqual(len(p.rows), 16)


if __name__ == "__main__":
    unittest.main()

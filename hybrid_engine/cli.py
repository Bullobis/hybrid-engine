"""Unified CLI.  Run: python3 -m hybrid_engine.cli --help"""
from __future__ import annotations
import argparse, json, sys
from .config import ModelCfg, HardwareCfg, SimCfg
from .sim import Simulation


def cmd_test(args):
    import unittest
    from . import test_hybrid
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_hybrid)
    ok = unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()
    return 0 if ok else 1


def cmd_run(args):
    m = ModelCfg(expert_bytes=args.mb * 1024 * 1024)
    hw = HardwareCfg(ssd_bw_GBs=args.bw, ssd_policy=args.policy,
                     page_cache_MB=args.cache_mb)
    s = SimCfg(tokens=args.tokens, seed=args.seed, draft_len=args.K,
               prefetch_steps=args.W, predict_accuracy=args.acc,
               accept_rate=args.accept, kv_mode=args.kv_mode,
               kv_quant=args.kv_quant, route_inertia=args.inertia)
    d = Simulation(m, hw, s).run().as_dict()
    print(json.dumps(d, ensure_ascii=False, indent=2))
    return 0


def cmd_io(args):
    from .store import io_benchmark
    d = io_benchmark(args.path, records=args.records,
                     record_bytes=args.record_kb * 1024,
                     rounds=args.rounds, reads_per_round=args.reads)
    print(json.dumps(d, ensure_ascii=False, indent=2))
    return 0


def cmd_bench(args):
    from .benchmark import main
    main()
    return 0


def cmd_calibrate(args):
    from .calibrate import main
    main()
    return 0


def cmd_phase(args):
    from .phase import main
    main()
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="hybrid_engine", description="三项目结合原型")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("test", help="运行不变量/行为测试")
    t.set_defaults(fn=cmd_test)

    r = sub.add_parser("run", help="单次仿真")
    r.add_argument("--tokens", type=int, default=120)
    r.add_argument("--seed", type=int, default=20261213)
    r.add_argument("--K", type=int, default=2, help="MTP 草稿长度")
    r.add_argument("--W", type=int, default=0, help="预取步数，0=K+1")
    r.add_argument("--acc", type=float, default=0.85, help="路由预测精度（外生假设值）")
    r.add_argument("--inertia", type=float, default=0.55,
                   help="跨步路由局部性，0=独立 Zipf")
    r.add_argument("--accept", type=float, default=0.80, help="投机接受率")
    r.add_argument("--bw", type=float, default=3.5, help="SSD GB/s")
    r.add_argument("--mb", type=int, default=8, help="专家记录 MiB")
    r.add_argument("--policy", default="uncached", choices=["uncached", "mmap"])
    r.add_argument("--cache-mb", type=int, default=0)
    r.add_argument("--kv-mode", default="full", choices=["full", "hybrid_linear", "linear"])
    r.add_argument("--kv-quant", default="fp16", choices=["fp16", "mnn"])
    r.set_defaults(fn=cmd_run)

    io = sub.add_parser("io-bench", help="真实文件 IO 实测")
    io.add_argument("--path", default="/tmp/hybrid_experts.bin")
    io.add_argument("--records", type=int, default=2048)
    io.add_argument("--record-kb", type=int, default=64)
    io.add_argument("--rounds", type=int, default=6)
    io.add_argument("--reads", type=int, default=64)
    io.set_defaults(fn=cmd_io)

    b = sub.add_parser("bench", help="39 组参数扫描")
    b.set_defaults(fn=cmd_bench)
    c = sub.add_parser("calibrate", help="联合校准 + 交叉验证")
    c.set_defaults(fn=cmd_calibrate)
    ph = sub.add_parser("phase", help="MTP 扩窗成立条件相图")
    ph.set_defaults(fn=cmd_phase)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())

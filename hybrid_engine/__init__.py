"""hybrid_engine: a runnable prototype joining Magnitude's tiered expert
streaming, MiniMax's sparse-MoE/MTP architecture, and MNN's execution kernels.

Layers (all runnable on CPU, no GPU/NVMe required):
  config/directory/prefetch/sim  -- policy: residency, prefetch, speculative rollback
  store                          -- real 4 KiB-aligned expert files, uncached reads
  kernel                         -- MNN-style low-bit dequant + fused GEMV
  kv/router/calibrate/phase      -- KV states, route-lookahead, joint calibration
  benchmark/test_hybrid/cli      -- sweeps, 33 tests, unified CLI

Not a GPU kernel implementation: the upstream Rust/C++ engines need CUDA/Metal/
Vulkan toolchains and real NVMe devices.  The prototype isolates the question
that decides whether the join works -- prefetch hit rate vs speculative read
amplification -- and makes it measurable.
"""
__version__ = "0.2.0"

from .config import ModelCfg, HardwareCfg, SimCfg
from .sim import Simulation, run, worst_case_toks_per_s
from .kv import kv_bytes, report as kv_report
from .store import ExpertStore, FileReader, DirectFileReader, io_benchmark
from .kernel import dequant_ref, fused_dequant_gemv, make_packed
from .router import TraceGenerator, evaluate

__all__ = ["__version__", "ModelCfg", "HardwareCfg", "SimCfg", "Simulation", "run",
           "worst_case_toks_per_s", "kv_bytes", "kv_report", "ExpertStore",
           "FileReader", "DirectFileReader", "io_benchmark", "dequant_ref",
           "fused_dequant_gemv", "make_packed", "TraceGenerator", "evaluate"]

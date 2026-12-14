"""runtime: a real, runnable MoE inference engine (not a simulation).

Differences from `hybrid_engine` (which stays as the *policy* simulator):
  * real weights on disk, real pread, real int8 dequantisation, real matmul;
  * a real token loop: prompt in, tokens out, KV cache, sampling;
  * real MTP: draft -> verify -> accept/reject -> KV rollback;
  * every byte and every millisecond in the report comes from a measurement.

There is no GPU here.  The "device tier" is a fixed-size arena in RAM; it is a
capacity and copy-cost model of VRAM, and the docs say so everywhere.
"""
__version__ = "1.0.0"

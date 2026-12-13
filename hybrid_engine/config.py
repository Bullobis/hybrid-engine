"""Hardware / model configuration for the hybrid engine prototype.

Values are deliberately explicit so every number in the benchmark can be
traced back to one line here.  Sources for the *shape* of the design:

  magnitude-main/inference/engine/executor/src/experts/{mod,directory/mod,horizon,source}.rs
  MNN-master/transformers/llm/engine/src/speculative_decoding/mtp.cpp
  MiniMax-M2/README.md (230B total / 10B active), MiniMax-M2 technical report
  (62 layers, 256 experts, top-8, GQA 48/8, 192K context)
"""
from dataclasses import dataclass


@dataclass
class ModelCfg:
    name: str = "MiniMax-M2-like"
    layers: int = 62
    experts: int = 256
    topk: int = 8                 # 256 fine-grained experts, top-8 sigmoid gate
    active_params_B: float = 9.8  # billions of active params (M2)
    total_params_B: float = 229.9
    q_heads: int = 48
    kv_heads: int = 8            # GQA
    head_dim: int = 64           # 3072 / 48
    context: int = 65536
    # Stored bytes of one expert record, 2-bit-class quantisation on SSD.
    # Magnitude's 552B/IQ2_XXS checkpoint is 249GB over 384 experts x ~94 layers,
    # i.e. roughly 7 MiB per expert record; 8 MiB is the same order.
    expert_bytes: int = 8 * 1024 * 1024
    # Hybrid linear attention (MiniMax-01): 7 linear : 1 softmax.
    linear_ratio: tuple = (7, 1)
    zipf_alpha: float = 1.05     # expert popularity skew (router reuse ranking)

    @property
    def expert_records(self) -> int:
        """Each MoE layer owns its own set of experts (Magnitude's bank groups)."""
        return self.layers * self.experts

    @property
    def linear_layers(self):
        a, b = self.linear_ratio
        return self.layers * a // (a + b)

    @property
    def softmax_layers(self):
        return self.layers - self.linear_layers


@dataclass
class HardwareCfg:
    name: str = "RTX3090 + 64GB + PCIe4 SSD"
    vram_records: int = 768       # expert bank records (device tier)
    ram_records: int = 4096       # host tier records
    ssd_bw_GBs: float = 3.5      # sequential uncached read, PCIe 4.0
    ssd_lat_ms: float = 0.10     # per request, aligned + coalesced
    dma_bw_GBs: float = 22.0     # RAM -> VRAM over PCIe (async tier DMA)
    vram_bw_GBs: float = 900.0   # device bandwidth, for compute estimate
    compute_ms_per_token: float = 0.0  # 0 => derive from active params / vram bw
    page_cache_MB: int = 0        # >0 enables MNN-style mmap cache model
    ssd_policy: str = "uncached" # "uncached" (Magnitude) | "mmap" (MNN)
    read_align: int = 4096        # 4 KiB blocks, matches MFlashKV/Magnitude

    def compute_ms(self, m: ModelCfg) -> float:
        if self.compute_ms_per_token:
            return self.compute_ms_per_token
        # Decode is bandwidth bound: read the active weights once per token.
        bytes_per_token = m.active_params_B * 1e9 * 0.25  # ~2-bit effective
        return max(bytes_per_token / (self.vram_bw_GBs * 1e9) * 1000.0, 0.05)


@dataclass
class SimCfg:
    tokens: int = 200
    # Prefetch horizon in *steps ahead*; None => derive from MTP draft_len + 1.
    prefetch_steps: int = 0
    # Router-lookahead predictor accuracy.  NOTE: exogenous knob -- it is an
    # assumed probability, not a measurement, and 1.0 is an upper bound that no
    # deployed predictor reaches.  Reports label it as `assumed` for this reason.
    predict_accuracy: float = 0.85
    accept_rate: float = 0.80       # per-position speculative acceptance
    seed: int = 20261213
    # MTP / DFlash draft length: draft tokens verified in one forward pass.
    draft_len: int = 2
    # Step-to-step carry of routed experts (Magnitude reuse.rs "carry forward").
    # 0 = independent Zipf draws; 1 = strong locality across adjacent tokens.
    #
    # v0.2.0: default changed 0.0 -> 0.55 to match TraceGenerator's default (the
    # two used to disagree, so every conclusion inherited an unstated locality
    # level).  Measured MoE traces do carry experts across adjacent tokens --
    # that is precisely why magnitude's reuse.rs exists -- so 0.55 is the honest
    # neutral setting; the inertia=0.0 negative result now lives in the phase
    # diagram instead of being the default.
    route_inertia: float = 0.55
    enable_prefetch: bool = True
    enable_reuse_ranking: bool = True
    enable_mtp: bool = True
    # v0.2.0: HOST -> BANK promotion is a real background DMA, not a no-op.
    enable_promotion: bool = True
    kv_mode: str = "full"           # "full" | "hybrid_linear" | "linear"
    kv_quant: str = "fp16"          # "fp16" | "mnn" (Key int4 + Value fp8)
    report_every: int = 0

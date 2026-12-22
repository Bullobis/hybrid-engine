# v1.9.0 — Q4×Q8 激活量化内核（VNNI/AVX2）、多 token 权重复用、MoE 按专家分组、MTP 投机解码

目标：在 v1.8.0 的基础上继续压低单 token 的 CPU 时间与权重读取量，并把 Qwen4 仓库里已有的 MTP 层用起来。
四类改动都保持在原有数值口径之上（tiny 夹具与 HF 参考 max|d| 仍 <1e-5），`act8` 与 `--mtp` 默认关闭。

## 新增 / 改动

- **#42 Q4×Q8 激活量化内核**（`runtime/csrc/q35moe_kernels.cpp`、`runtime/q35moe/kernels.py`）
  - 新增 `q35moe_gptq4_gemv_q8` 与 `quantize_act_q8`：激活按行做 per-row int8 对称量化（`scale = max|x|/127`），
    权重 int4 解包后与 int8 激活做整数点积，最后乘 `x_scale * w_scale`。四条路径：
    AVX-512 VNNI（`_mm512_dpbusd_epi32`）、AVX-512BW 无 VNNI 回退、AVX2（`maddubs_epi16 + madd_epi16`）、标量。
  - `Kernels.gptq4_gemv(..., act8=False)` 接入 `_q8_gemv`；`Qwen4MoeModel(..., act8=...)`、CLI `--act8`。
    参考实现：llama.cpp `ggml_vec_dot_q4_0_q8_0`（nibble 拆分 + `vpmaddubsw`）、MNN `int4` 打包矩阵乘。
  - 验证：native / `-march=x86-64-v3`（AVX2）/ `-march=x86-64-v4`（AVX-512 无 VNNI）三种构建对拍结果逐位相同；
    与 f32 反量化参考的相对误差 ≤ 0.7%（int8 激活量化噪声）；tiny 模型 act8 开/关 logits 相对差 3e-5、argmax 一致。
  - 实测（2T，K=2048 N=8192 T=5，AVX-512 VNNI）：q8 25.5 GB/s vs f32 11.6 GB/s。**T=1 时大矩阵收益有限**
    （lm_head 254 MB 噪声大：q8 ~100 ms / AVX2 80.8 ms vs f32 98.5 ms），因此默认关闭。
- **#46 多 token 权重复用与 MoE 按专家分组**
  - `q35moe_gptq4_gemv` 改为 block 外层、token 内层，同一权重块读入后被所有 token 复用；q8 内核中
    TB=4/2 多 token 寄存器累加。
  - `Qwen4MoeModel._mlp` 在 T>1 时先按路由专家分组，一次 GEMV 处理所有路由到该专家的 token（prefill /
    投机验证的批量前向受益）；T=1 保持单 token 快路径。tiny 上 grouped vs per-token 差 1.2e-10。
- **#43 mmap 提示与 Python 热路径**
  - `SafetensorsDir.advise(name, advice)`（ctypes `libc.madvise`）；`_ple_setup` 对 128 个 PLE 分片设
    `MADV_RANDOM`（每 token 只随机缺页 16 行，避免内核顺序预读无效页）。
  - `kernels.gptq4_gemv` 仅在非 f32 / 非连续时才 `ascontiguousarray`。
  - `_mlp` / `_expert_gemv` / `_detect_expert_zoff` 泛化出 `p` / `zoff` 参数（供 MTP 层复用主模型代码）。
- **#45 MTP 投机解码（opt-in，`--mtp D`，默认 0）**
  - 新文件 `runtime/qwen4moe/mtp.py`：`Qwen4MoeMTP`（权重前缀 `mtp.`，draft 层 `mtp.layers.0.`；专家 GPTQ int4
    位于 `model-mtpq.safetensors`，zoff 实测为 1；`reset/snapshot/restore`，`step(ids, multi_h, p0)` 批/逐 token
    结果差 ≤6e-8）与 `generate_spec(m, mtp, ids, max_new, drafts)` 贪心验证循环。
  - 行约定参照 vLLM `vllm/models/qwen4_exp/nvidia/{mtp.py,hyperconnection.py,model.py}` 与
    `vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py`：draft 行 q 消费 `hidden[q]` 与
    `token[q+1]`、RoPE/indexer 位置 = q、预测 token q+2；draft 层下一步输入用 `multi_hidden` 反馈。
  - `model.py`：`_qsa_update` 拆成批量 qk + 逐 token `_qsa_step`；`_linear_attn/_conv1d/_attn` 支持逐 token
    状态快照（`forward(..., snap=True)` 记录 `_snaps`，`restore_snap(k)` 回滚到前 k 个 token 之后：delta 状态、
    conv 状态、KV/QSA 计数与 tail、PLE 卷积/上下文）。
  - 验证：tiny 夹具 `tests/data/qwen4_tiny_mtp/`（`tests/make_qwen4_tiny_mtp.py` 生成）上 `generate_spec` 与
    无投机贪心输出逐字一致（P=1/5/23，D=1..4，含 QSA 选择路径）；真实权重 `The capital of France is` 输出
    ` Paris, and the capital of Italy is`，D=2/3 与无投机逐字一致，接受率 3/6。
  - **实测速度（本 VM：2 vCPU / 4 GB / 105 MB/s 盘）：投机比无投机慢** —— plain 2.37 s/tok，D=2 7.35 s/tok，
    D=3 8.19 s/tok。原因是验证 batch T=4 会触碰约 1.4 GB 当前未缓存的其它专家页，4 GB 机器上全从限速盘缺页读入
    （verify forward T=3 冷态 11.48 s，而 commit T=1 仅 1.53 s）。因此 MTP 默认关闭，仅在内存/IO 足够、
    能缓存多组专家的机器上才有收益；需要用户自行 `--mtp 2` 打开并用 `-v` 查看 `mirrors/cycles/accept/accept_rate`。
- **#44 测试与夹具**
  - `tests/test_qwen4moe.py` 新增 5 项：`test_gptq4_q8_kernel_close_to_f32`、`test_act8_tiny_and_grouped_moe`、
    `test_snapshot_restore`（numpy/cpp）、`test_mtp_spec_matches_greedy`（numpy/cpp）、`test_mtp_draft_layer_batch_equals_sequential`。
  - `tests/make_qwen4_tiny_mtp.py` + `tests/data/qwen4_tiny_mtp/`（在 `qwen4_tiny` 基础上加 77 个随机 `mtp.*` 张量；
    bf16 线性 scale 0.03、零中心 norm 权重全 0、专家 `quant_q4(G=16)`；scale 调大或 norm 随机会数值爆炸）。

## 实测与验证

- `python3 -m pytest tests/test_qwen4moe.py tests/test_q35moe.py tests/test_q35.py -q`：**40 passed, 2 skipped**
  （2 skipped 为需真实权重的用例）；`pyflakes runtime/qwen4moe runtime/q35moe tests/test_qwen4moe.py tests/make_qwen4_tiny_mtp.py` 无告警。
- 真实 Qwen4-35B-A3B（`The capital of France is`，`--raw -n 4`，2T）：` Paris, and the`；load 1.18 s，
  prefill 5 tok 26.77 s（冷缓存），decode 4 tok 34.86 s（该次共享宿主抖动大，v1.8.0 同条件热态 0.42–0.71 tok/s）。
- 三轮内核构建（native / AVX2 / AVX-512 无 VNNI）q8 路径结果逐位一致。

## 已知限制

- 本 VM 磁盘与内存受限，无法验证“16 GB 机器上 MTP 是否转为净收益”；需要用户在自己的机器上用 `--mtp D -v` 实测。
- Q4×Q8 的 int8 激活量化带来约 0.7% 的逐元素噪声，对 logits 的影响（3e-5 相对）在 tiny 上不改变 argmax，但未在
  真实权重上逐 token 验证；`--act8` 默认关闭。
- MTP 只实现了贪心解码（`temperature<=0`）；采样模式自动回退到普通解码。
- `model.visual.*` 视觉塔与 Qwen4 多模态输入仍未实现，本运行时只做文本路径。
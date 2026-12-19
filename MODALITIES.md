# 多模态扩展：ASR（Whisper）、TTS（Piper VITS）、文生图（sd-turbo）与多模态服务

v1.5.0 在 v1.4.0「Qwen3.5-0.8B 文本+图像理解」之后，把另外三种模态也接进了同一个仓库：
**听得懂**（Whisper-tiny 语音识别）、**说得出**（Piper VITS 中英文语音合成）、
**画得出**（sd-turbo 文生图，numpy 运行时），并把 `runtime/serve.py` 接到了 Qwen3.5 上
（OpenAI 兼容接口，文本 + 图像 data URI + SSE 流式）。

约束没变：**2 vCPU / 4 GB RAM / 无 GPU**，能用 numpy 手写就不引入 PyTorch 运行时。
读的是 Hugging Face 权重 + diffusers/transformers 官方代码；MNN 源码（`alibaba/MNN`）作为写法参照。

---

## 1. 语音识别：Whisper-tiny（`runtime/whisper/`）

**结构**（对照 HF `transformers/models/whisper/modeling_whisper.py`）：

- `audio.py`：`load_wav`（标准库 `wave`）、`resample`（FFT 频域重采样到 16 kHz）、
  `log_mel`（pad/trim 到 30 s，512 点 STFT，hop 160，80 个 mel 滤波器，log10 + clamp，
  `(x + 4) / 4`）、`save_wav`。
- `model.py`：`Whisper`（`encode(mel)`：conv1 k3 pad1 + GELU(erf) → conv2 k3 s2 pad1 + GELU
  → + learned positional embedding → 4 层 pre-LN self-attention + GELU MLP → final LN；
  `decode_step(tokens, enc)`：KV cache + cross-attention K/V 缓存 + causal mask + tied
  `embed_tokens` 出 logits；`detect_language(enc)`：SOT 位置在语言 token 区间取 argmax；
  `transcribe_ids(mel, ...)`：贪心解码，`<|notimestamps|>` 约束下屏蔽 50364+ 的 token）。
- `cli.py`：`python -m runtime.whisper.cli AUDIO [--lang zh] [--model PATH] [--json]`。
- `tools/pack_whisper.py`：HF safetensors → `.hbe`（f32，151.3 MB，167 tensors）。
- tokenizer 查找：`models/whisper.tokenizer.json`。

**踩过的坑（都写进代码注释）**：

1. GELU 是 `erf(x/√2)` 版本，漏掉 `/√2` 会让 encoder 最大偏差到 0.08。
2. `<|notimestamps|>` 是 **50363**（不是 50364）；50364 起是 timestamp token，必须全部 ban。
3. `suppress_tokens`（config 里 90 项）**包含 eos 50257，但每步必须把 eos 剔出去**，否则停不下来
   或输出被压掉；`begin_suppress_tokens=[220, 50257]` 只作用于第 0 步；两项都照做后输出与 HF
   `generate` 逐 token 一致。
4. `k_proj` 没有 bias，q/v/out 有；用 `has(name+".bias")` 判断。

**数值对齐（对 HF transformers 5.23）：**

| 阶段 | 偏差 |
|---|---|
| log-mel（对 HF 处理器） | max 1.8e-5 |
| encoder 输出 | max 1.6e-3 / mean 2.2e-6 |
| prompt `[50258,50259,50359,50363]` logits | max < 1e-3，argmax 一致 |
| `jfk.flac` 贪心 ids | 与 HF `generate` 逐 token 一致（23 tokens） |

**实测**：`jfk.flac`（44.1 kHz 立体声）自动检测语言 = `en`，输出
`" And so my fellow Americans ask not what your country can do for you ask what you can do for your country."`
编码器 0.93 s，解码约 1.1 s（2 vCPU）。

**局限**：只支持 f32 容器（i8 抛 `NotImplementedError`）；tiny 模型对非英文音频弱
（在英文音频上强制 `--lang zh` 会退化循环）——这是模型规模限制，不是实现问题。

---

## 2. 语音合成：Piper VITS（`runtime/tts/`）

**依赖**：`piper_tts`（1.9.2，内置 espeak-ng 音素化与 `espeak-ng-data`）+ `onnxruntime`（CPU）。
仓库本身只做调度、分句、采样参数与 WAV 封装；VITS 声学模型/声码器执行在 onnxruntime。

- `piper.py`：`REGISTRY = {"zh": zh_CN-huayan-medium (22050 Hz, cmn), "en": en_US-lessac-medium (22050 Hz, en-us)}`；
  `PiperTTS(lang).synthesize(text, speed=1.0, noise_scale=None, noise_w=None)`
  → 音素 id 序列（BOS=1，音素与分隔符 0 交错，EOS=2）→ 逐句喂 ORT
  `{input, input_lengths, scales=[noise_scale, length_scale/speed, noise_w]}` → f32 波形，
  句间 0.08 s 静音；`to_pcm16` 用 `np.rint(x*32767)` 四舍五入；`save_wav` 标准库 `wave`。
- `cli.py`：`python -m runtime.tts.cli "文本" --lang zh -o out.wav [--speed] [--noise] [--noise-w] [--voice]`。
- `download.py`：`rhasspy/piper-voices` 经 hf-mirror 拉取 `.onnx` + `.onnx.json`（每个约 63 MB）到 `models/voices/<lang>/`。

**实测（2 vCPU）**：中文 6.38 s 音频（22050 Hz），**RTF 0.64**（生成 1 s 语音耗时 0.64 s）；
英文 RTF 0.94。Whisper-tiny 回转：英文逐字复原；中文返回同音字
（「一好,我是豆爆,這是一個真正的中文語音和成引擎…」）——可懂。

**局限**：必须安装 `piper_tts` 与 `onnxruntime`（`tests/test_tts.py` 在缺库/缺语音时自动跳过）；
声音质量取决于 Piper 社区音色；不支持流式输出（整句合成后返回）。

---

## 3. 文生图：sd-turbo（`runtime/diffusion/`）

**选型**：`stabilityai/sd-turbo`（SD 2.1 蒸馏，1–4 步出图，512×512），fp16 safetensors、diffusers
目录布局。整条管线用 **numpy float32** 手写，无 torch 运行时依赖：

```
prompt ──CLIPTokenizer(byte-level BPE, 77)──► ids
       ──CLIPText(ViT-L, 23 层, d=1024, causal mask)──► last_hidden_state (77,1024)
noise (1,4,64,64) × init_noise_sigma ─┐
       ──EulerDiscrete(2 steps, timesteps 999/499)──► UNet(in, t, ehs) → ε → step
       ──VAEDecoder ──► 512×512 RGB
```

| 文件 | 内容 |
|---|---|
| `nn.py` | NHWC f32 原语：`silu`（指数参数 clip 到 ±80 防溢出）、`gelu_tanh` / `gelu_erf`、`layer_norm`、`group_norm`、`linear`、`conv2d`（OIHW→HWIO，chunked im2col，1×1 直走 GEMM）、`upsample_nearest2x`、`downsample_asymmetric` |
| `st.py` | `SafeT`：`safetensors.safe_open(np)` 读取 fp16 权重，按需转 f32，带小缓存 |
| `clip.py` | `CLIPTokenizer`（`</w>` BPE，bos=49406 eos=49407 pad=0）与 `CLIPText`（LN→causal attn→out，LN→fc1→gelu_erf→fc2，最后层输出再过 `final_layer_norm` = transformers 的 `last_hidden_state`） |
| `scheduler.py` | `EulerDiscrete`：`timesteps = round(arange(1000,0,-1000/N)) - 1`（N=2→[999,499]）；`sigmas` 在训练 sigma 表上插值并补 0；`init_noise_sigma = sigmas.max()` |
| `unet.py` | SD 2.1 UNet：`DOWN=[(320,320,2,5),(320,640,2,10),(640,1280,2,20),(1280,1280,0,0)]`、`UP=[...]`（heads→64 维头）、ResNet block（GN→silu→conv→temb 投影→GN→silu→conv + shortcut）、Transformer2D（self/cross-attn + GEGLU）、`downsample_padding=1` → **对称 pad=1 stride=2**、nearest 2× 上采样 |
| `vae.py` | `VAEDecoder`：`latent/0.18215` → post_quant_conv → conv_in → mid(attn) → up_blocks(3 ResNet+upsample+conv) → GN(1e-6)+silu → conv_out → `clip(x*0.5+0.5,0,1)` |
| `pipeline.py` | `SDTurbo.generate(prompt, steps=2, seed=0, height=512, width=512)` → uint8 RGB |
| `cli.py` | `python -m runtime.diffusion.cli "prompt" -o out.png [--steps 2] [--seed 0] [--size H W]` |
| `download.py` | 从 `stabilityai/sd-turbo`（hf-mirror）下载 fp16 权重到 `models/sd-turbo/`（UNet 1.73 GB + text_encoder 681 MB + VAE 167 MB） |

**验证（对 diffusers 0.42 / torch 参考，参考数据在 `tests/data/sd_turbo_ref.npz`）：**

| 阶段 | 结果 |
|---|---|
| CLIP tokenizer ids | 与 HF 完全一致（`[49406, 320, 736, 7117, 537, 320, 1746, 3999, 525, 320, 1579, 5994, 49407, 0…]`） |
| CLIP 输出 | 与 diffusers fp16 `encode_prompt` 一致；std 1.021、mean -0.168 |
| UNet（t=999，同噪声） | 对 torch fp16：**cos 1.00000**，maxdiff 0.0128，std 0.982 vs 0.980 |
| 2 步 Euler 结束 latent | **cos 0.9999997**，std 1.092 vs 1.092 |
| VAE 解码（随机 latent） | 对 torch fp32：**maxdiff 1e-5** |

**定位并修掉的 bug：** UNet downsampler 的 padding。diffusers 0.42 的 `Downsample2D`
在 `padding == 0` 时才做非对称 `(0,1,0,1)` pad，而 sd-turbo 的 config `downsample_padding = 1`
→ `Conv2d(stride=2, padding=1)` 对称 pad。第一版按非对称做，`down_blocks.0.downsamplers.0`
cos 仅 0.355，整图退化为噪点纹理；改成对称 pad 后该层 cos → 1.00000，逐层到尾全部对齐。
（最初还误用了 CLIP `hidden_states[-2]` 而不是 `last_hidden_state`，一并修正。）

**实测（2 vCPU / 4 GB / 无 GPU，512×512，2 步）：**

| 阶段 | 耗时 |
|---|---|
| prompt 编码 | 1.8 s（热）/ 5.8 s（首次） |
| UNet 每步 | 14.5 s / 13.5 s（fp32 numpy，OpenBLAS SGEMM） |
| VAE 解码 | 38.8 s |
| 端到端 | **68.9 s / 张** |

**读参提示：** 内存 4 GB 无 swap 时**不能**把 SD 整模转 fp32 全量常驻（实测被 OOM kill）；
本实现通过 `SafeT` 按需读取 fp16 权重、逐层转换，峰值内存 ~1.5 GB 量级。SD-Turbo 的
2 步 512×512 出图本身偏粗（2 步蒸馏 + 该模型对简单几何 prompt 的能力有限；torch fp16 参考图
同样带噪点、仅出现红色图形），这是模型能力，不是数值误差——数值链路已对齐到 1e-5 / cos 1.00000。
**许可**：`stabilityai/sd-turbo` 权重受 Stability AI Community License 约束，本仓库不分发权重，
只提供 `download.py` 下载脚本；商用前请自行核对许可。

---

## 4. 多模态服务：`runtime/serve.py --engine q35`

```sh
python3 -m runtime.serve --engine q35 --port 8080    # 默认加载 models/qwen35-q8.hbe，--backend auto → C 内核
```

- `--engine auto`（默认）：`--model` 名字里含 `q35` / `qwen35` → Qwen3.5 分支；否则 Qwen2.5-0.5B 旧分支（行为不变）。
- Qwen3.5 分支：用 checkpoint 自带 `chat_template.jinja` 渲染多轮消息（jinja2），
  支持 OpenAI `image_url` **data URI**（`{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`，
  也接受裸 base64）：解码 → `Qwen2-VL smart_resize` + patch 打包 → 把 `<|image_pad|>` 展开为
  `(h/16)*(w/16)/4` 个视觉 embedding；单请求最多 1 张图（多图/坏图返回 400）。
- 生成参数：`temperature`（0=贪心）、`top_p`、`top_k`、`repetition_penalty`（q35 默认 1.0）、
  `stop`（字符串或列表）、`max_tokens`/`max_completion_tokens`、`seed`、`stream`（逐 token SSE）、
  `stream_options.include_usage`；`_engine` 字段带 `tok_per_s` / `prefill_s` / `wall_s` / `backend`。
- 所有请求串行（一把锁，单 KV cache）；`/v1/models`、`/health` 同前。
- 顺带修了 C 内核的一个线程崩溃：`q35_delta_scan` 的 ctypes `argtypes` 少写了一个 `void *`
  （`[vp]*6` → `[vp]*7`），主线程侥幸能跑，但在 `http.server` 的工作线程里调用即段错误
  （SIGSEGV，整个进程被杀）。同时去掉了 `delta_scan` 里 `aligned(64)` 的局部数组
  （改用 `loadu/storeu`），避免不同线程栈对齐差异带来的风险。

**实测（2 vCPU，C 内核，服务进程）：**
- 文本：「1+1=？」贪心取 4 token → `"2"`（先吐 `\n\n` 再给 `2` 的推理格式）；
  stream 与非 stream 在 temperature=0 下拼接结果逐字符一致；
- 图像：256×256 白底红圆+蓝方块，问「图里有什么形状和颜色？」→ 答出「红/圆」；
  `prompt_tokens` 因 16 个视觉 token 而 > 30；
- `tests/test_serve.py`：6 条 HTTP 测试（health/models、文本、stream==nonstream、图像问答、
  两图拒绝、坏图拒绝）全部通过。

---

## 5. 测试总览（v1.5.0）

```sh
python3 -m unittest tests.test_diffusion     # 12 条：4 原语 + 2 调度器 + 6 模型（需 sd-turbo 权重）
python3 -m unittest tests.test_whisper       # 7 条（需 whisper-tiny.hbe + tokenizer）
python3 -m unittest tests.test_tts           # 7 条（需 piper_tts/onnxruntime + 语音）
python3 -m unittest tests.test_serve         # 6 条（需 qwen35-q8.hbe）
python3 -m unittest tests.test_q35 tests.test_fast tests.test_qwen tests.test_runtime   # 47 条（回归）
```

无权重/无依赖时模型级测试自动 `skipUnless`，纯 numpy 原语测试始终运行。

## 6. 从 MNN 源码借了什么（本轮）

- `docs/pymnn/audio.md`、`source/backend/cpu/CPUStft.cpp`：Whisper 的 mel/fbank 特征与 STFT
  预处理链路；`docs/transformers/multimodal-encoder.md`（Qwen2Audio/Qwen3-ASR 复用 whisper 特征）
  说明「音频编码器」在多模态里是独立前端，这决定了我们把 ASR/TTS 做成独立 runtime 包而非塞进 q35。
- `apps/frameworks/mnn_tts/`（bertvits2/piper/supertonic 的 C++ TTS）：Piper 的 ONNX 输入约定
  （phoneme ids + scales）与「文本→音素→声学模型」三段式；本仓库借其形态但用 `piper_tts`
  的 espeak 音素化 + onnxruntime 执行。
- `transformers/diffusion/`、`apps/sana/`：扩散模型（SD1.5/SANA）在 CPU 侧逐算子执行 + 量化转换；
  我们的 `runtime/diffusion` 走同一路线（numpy 逐模块、NHWC 激活、GEMM 复用 OpenBLAS），
  `conv2d` 的 chunked im2col 与「1×1 直接 GEMM」即 MNN 卷积算子的常见分流策略。
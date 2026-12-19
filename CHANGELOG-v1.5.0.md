# v1.5.0 — 补齐另外三种模态：Whisper ASR、Piper TTS、sd-turbo 文生图，serve 接 Qwen3.5

v1.4.0 有「看得懂图」的 Qwen3.5-0.8B。这一版回答「还没做的」三件事：

1. **听得懂**：`runtime/whisper/` 从零实现 Whisper-tiny（log-mel → 编码器 → 带 KV/cross-attn 缓存的
   解码器 → 贪心解码 → CLI），对 HF transformers 逐 token 对齐；
2. **说得出**：`runtime/tts/` 接 Piper VITS（中/英文音色，espeak 音素化 + onnxruntime CPU 执行），
   带分句、采样参数、WAV 输出、下载脚本与 Whisper 回转测试；
3. **画得出**：`runtime/diffusion/` 从零实现 sd-turbo 文生图整条管线（CLIP ViT-L 文本塔 + SD2.1 UNet +
   EulerDiscrete 调度器 + VAE 解码器，numpy float32、无 torch），对 diffusers 参考对齐到 cos 1.00000 / 1e-5；
4. **`runtime/serve.py --engine q35`**：OpenAI 兼容接口接到 Qwen3.5（文本 + 图像 base64 data URI +
   逐 token SSE 流式），顺带修掉一个 C 内核在多线程下必现的段错误。

细节文档见 [MODALITIES.md](MODALITIES.md)；测试从 47 条增至 **79 条**（+12 diffusion、+7 whisper、
+7 tts、+6 serve）。依赖：whisper/q35 只要 numpy+PIL+tokenizers；TTS 需 `piper_tts`+`onnxruntime`；
diffusion 需 numpy+safetensors+PIL（都不需要 torch）。

## 1. Whisper-tiny ASR（commit `29b5ca0`）

- `runtime/whisper/{audio,model,cli}.py` + `tools/pack_whisper.py` + `tests/test_whisper.py`(7)。
- 模型容器 `models/whisper-tiny.hbe`（f32，151.3 MB，167 tensors，gitignored，由 pack 脚本生成）。
- 数值：log-mel 对 HF max 1.8e-5；encoder max 1.6e-3 / mean 2.2e-6；prompt
  `[50258,50259,50359,50363]` logits max <1e-3 且 argmax 一致；`jfk.flac` 贪心 ids 与 HF `generate`
  逐 token 一致。实测 2 vCPU：编码器 0.93 s，解码约 1.1 s，语言自动检测 `en`，输出
  `" And so my fellow Americans ask not what your country can do for you ask what you can do for your country."`
- 关键点：GELU 必须 `erf(x/√2)`；`<|notimestamps|>`=50363（不是 50364），50364+ 全部 ban；
  `suppress_tokens` 每步生效但须剔除 eos，`begin_suppress_tokens=[220,50257]` 仅第 0 步；`k_proj` 无 bias。

## 2. Piper VITS TTS（commits `e066d52`, `6b4b64e`）

- `runtime/tts/{piper,cli,download}.py` + `tests/test_tts.py`(7)。
- 音色：`zh_CN-huayan-medium`（22050 Hz，cmn）、`en_US-lessac-medium`（22050 Hz，en-us），各约 63 MB，
  由 `python -m runtime.tts.download`（hf-mirror）拉到 `models/voices/`（gitignored）。
- 实测：中文 6.38 s 音频、**RTF 0.64**，英文 RTF 0.94；Whisper 回转英文逐字复原、中文同音字可懂。
- 依赖 `piper_tts`(1.9.2) + `onnxruntime`(1.31.1)；缺依赖/语音时测试自动跳过。

## 3. sd-turbo 文生图 numpy 运行时（commit `1230175`）

- `runtime/diffusion/{nn,st,clip,scheduler,unet,vae,pipeline,cli,download}.py` +
  `tests/test_diffusion.py`(12) + `tests/data/sd_turbo_ref.npz`（torch 参考，1.8 MB）。
- 权重大小：UNet fp16 1.73 GB + CLIP ViT-L fp16 681 MB + VAE fp16 167 MB，`download.py` 从
  `stabilityai/sd-turbo`（hf-mirror）拉到 `models/sd-turbo/`（gitignored；本仓库不分发权重）。
- 数值对齐（diffusers 0.42 / torch 参考）：
  CLIP tokenizer ids 一致；CLIP `last_hidden_state` std 1.021 / mean -0.168；
  UNet t=999 same noise **cos 1.00000**（maxdiff 0.0128，std 0.982 vs 0.980）；
  2 步 Euler 结束 latent **cos 0.9999997**；VAE 解码对 torch fp32 **maxdiff 1e-5**。
- **修掉的 bug**：
  - UNet downsampler padding：sd-turbo config `downsample_padding=1` → diffusers 0.42 `Downsample2D`
    走 `Conv2d(stride=2, padding=1)` **对称 pad**（只有 `padding==0` 才是非对称 `(0,1,0,1)`）；
    第一版用非对称 pad 时 `down_blocks.0.downsamplers.0` cos 仅 0.355、成图退化为噪点纹理；
    改正后该层 cos→1.00000。
  - CLIP 文本塔要取 `last_hidden_state`（最后层输出再过 `final_layer_norm`），不是 `hidden_states[-2]`。
  - `nn.silu` 对 `exp(-x)` 做 ±80 截断，消除 float32 overflow 警告 / inf。
- 实测（2 vCPU / 4 GB / 无 GPU，512×512，2 步）：prompt 1.8 s（热）、UNet 14.5/13.5 s 每步、
  VAE 38.8 s，端到端 **68.9 s/张**。
- 已知限制：4 GB 无 swap 不能把 SD 全模转 fp32 常驻（OOM），本实现用 `SafeT` 按需读 fp16；
  sd-turbo 2 步出图偏粗（torch fp16 参考图同样带噪点），是模型蒸馏能力而非数值误差；
  权重受 Stability AI Community License 约束。

## 4. serve.py 接 Qwen3.5（commit `5590beb`）

- `python3 -m runtime.serve --engine q35 --port 8080`（或 `--engine auto` + `--model models/qwen35-q8.hbe`）。
- 支持 OpenAI `image_url` data URI（也可裸 base64）：smart_resize + patch 打包 + `<|image_pad|>` 展开；
  多轮 chat template（jinja2）；`temperature/top_p/top_k/repetition_penalty(q35 默认 1.0)/stop/max_tokens/seed/stream`；
  SSE 逐 token 推送 + `include_usage`；单请求最多 1 张图（多图/坏图 400）。
- 旧 `qwen2.5-0.5b-hbe` 分支保持原样（冒烟：`1+1=?` → `'1+1=2'`，26 tok/s）。
- **修掉的崩溃**：`FastGemm` 里 `lib.q35_delta_scan.argtypes` 写成 `[vp]*6 + [c_int]*4`，
  实际签名是 7 个指针 + 4 个 int（q,k,v,g,beta,S,out,T,H,K,V）。主线程下侥幸能跑，一旦在
  `http.server` 工作线程调用就 SIGSEGV 整个进程退出；改为 `[vp]*7` 后线程内正常。
  同时把 `q35_delta_scan` 里 `aligned(64)` 的局部数组改为普通数组 + `loadu/storeu` 访存。
- `tests/test_serve.py`(6)：health/models、文本、stream==nonstream、图像问答（答出红/圆）、
  两图 400、坏图 400。

## 5. 其它

- `tests/test_tts.py` 用 `importlib.util.find_spec` 检查依赖，消掉 2 条 pyflakes `unused import`。
- `runtime/diffusion/clip.py` 删未用 `unicodedata`；`unet.py` 删未用 import；`.gitignore`
  的 `models/sd-turbo/` 改 `models/sd-turbo`（软链不带斜杠）。
- 本轮**仍未做**：① DeltaNet / prefill 的 C 化（VNNI/AMX 打包重排）与 q35 prefill 提速；
  ② `serve.py` 尚未加 `/v1/audio/transcriptions`、`/v1/audio/speech`、`/v1/images/generations`
  端点（Whisper/TTS/diffusion 目前只有 CLI）；③ 图片生成没有量化/加速版本（VAE 占 39/69 s，
  下一步可做 fp16/bf16 或 C 内核）；④ TTS 为整句输出，未做流式。
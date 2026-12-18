"""fast(C kernel) vs numpy 逐位对照：6 个 prompt 的 logits 差 + 48 步贪心 token 序列。

用法：python3 tools/parity_check.py   （需先有 models/qwen05b.hbe 与 tokenizer.json）
"""
import gc, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from runtime.qwen import Qwen2
from runtime import fastgemv
from tokenizers import Tokenizer
M = "models/qwen05b.hbe"; T = "models/qwen05b.tokenizer.json"
tok = Tokenizer.from_file(T)
prompts = ["1+1=", "The capital of France is", "中国的首都是",
           "用一句话解释什么是混合专家模型（MoE）。",
           "Write a Python function that returns the nth Fibonacci number:\n\ndef fib(n):",
           "把下面这段话翻译成英文：这台机器只有两个核心和四吉字节内存，但它能跑起五亿参数的模型。"]
# 1) logits 级对照：numpy 先算并保存，释放后再用 fast 算同一批位置
np.set_printoptions(precision=4)
ref = {}
m = Qwen2(M, dev_layers=1)
for p in prompts:
    ids = tok.encode(p).ids
    lg, _ = m.forward(ids, last_only=False)
    ref[p] = lg[-1].astype(np.float32)
del m; gc.collect()
fastgemv.load()
m2 = fastgemv.FastQwen2(M)
rows = []
for p in prompts:
    ids = tok.encode(p).ids
    lg2, _ = m2.forward(ids, last_only=False)
    a, b = ref.pop(p), lg2[-1]
    d = np.abs(a - b)
    rows.append((len(ids), float(d.max()), float(d.mean()), int(np.argmax(a)) == int(np.argmax(b)),
                 int(np.argmax(a)), int(np.argmax(b))))
    print("prompt %-20r |t|=%2d  max %.2e  mean %.2e  argmax_same=%s  top=%d/%d"
          % (p[:16], rows[-1][0], rows[-1][1], rows[-1][2], rows[-1][3], rows[-1][4], rows[-1][5]))
# 2) 逐 token 贪心 48 步：numpy vs fast 的 token id 序列必须完全相同
print("\n--- greedy 48 tokens, token-id parity ---")
mis = 0
for p in prompts:
    ids = tok.encode(p).ids
    o1, s1 = m2.generate(ids, max_new=48)
    del m2; gc.collect()
    m1 = Qwen2(M, dev_layers=1); o2, s2 = m1.generate(ids, max_new=48); del m1; gc.collect()
    m2 = fastgemv.FastQwen2(M)
    same = s1["new_ids"] == s2["new_ids"]
    mis += 0 if same else 1
    print("%-26r n=%2d identical=%s  fast %.1f tok/s  numpy %.1f tok/s"
          % (p[:24], len(s1["new_ids"]), same, s1["tok_per_s"], s2["tok_per_s"]))
    if not same:
        for i, (x, y) in enumerate(zip(s1["new_ids"], s2["new_ids"])):
            if x != y:
                print("   first diff at %d: fast=%s numpy=%s" % (i, x, y)); break
print("\nRESULT: %d/%d prompts bit-identical at token level" % (len(prompts)-mis, len(prompts)))

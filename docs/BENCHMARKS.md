# FortInfer vs llama.cpp

Measured 2026-12-03 on one laptop, in two rounds: morning (round 1, before the
fusion / decode-attention / CPU GEMM work) and afternoon (round 2, current
code). Both engines used the same GGUF files and the same prompt, run back to
back.

| | |
|---|---|
| CPU | AMD Ryzen 7 8845HS (8 cores / 16 threads), Windows 11, on AC power |
| GPU | NVIDIA RTX 4050 Laptop (6 GB, sm_89), driver 621.47 |
| Models | Qwen3-0.6B, quantized to each type with `llama-quantize` (Q8_0: the original Qwen3-0.6B-Q8_0.gguf); gemma-3-270m-it Q8_0 (ggml-org) |
| Workload | 252-token prompt (pp), 64 generated tokens (tg), greedy |
| FortInfer | round 2: working tree after `65dcc20` (ARCHITECTURE.md decisions 11–15). `fortinfer -f prompt.txt -n 64 -t 0 -c 1024`, CPU `-ngl 0`, GPU `-ngl -1`, default prefill batch 512 |
| llama.cpp | build aa75ff3 (CUDA, MSVC). `llama-bench -p 252 -n 64 -r 3`, CPU `-ngl 0 -dev none -t 12`, GPU `-ngl 99` |

## Method

- **Same conditions:** for each model, the script runs FortInfer CPU, then
  llama.cpp CPU, then FortInfer GPU, then llama.cpp GPU, one after the other.
  A slow patch on the machine therefore hits both engines, not just one.
- **What is reported:** FortInfer is the median of 3 runs (all 3 are listed in
  [Raw runs](#raw-runs)). llama.cpp is llama-bench's average of 3.
- **Thread count:** FortInfer's CPU decode uses 12 of the 16 threads (3/4, see
  ARCHITECTURE.md decision 8), so llama.cpp also runs with `-t 12`.
- **What the numbers include:** FortInfer's figures come from its CLI's
  `[prompt]`/`[decode]` lines, which include sampling and detokenization.
  `llama-bench` times the model alone, which slightly favours llama.cpp.
- **Compare ratios, not absolute numbers, across rounds.** The machine was
  slower in the afternoon for both engines (llama.cpp Q2_K GPU decode 291 →
  231 tok/s on the same binary). The F16 llama.cpp GPU numbers dropped the
  most (prompt 12,713 → 7,757, decode 127.8 → 88.1), so FortInfer's F16 GPU
  "wins" below are uncertain: in round 1 F16 was 75 % / 90 %.

## Results, round 2 (tok/s; % = FortInfer as a share of llama.cpp)

### GPU (everything offloaded)

| Model | FI prompt | llama.cpp prompt | % | FI decode | llama.cpp decode | % |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 F16 | 9,216 | 7,757 | 119 %\* | 114.9 | 88.1 | 130 %\* |
| Qwen3 Q2_K | 6,634 | 10,212 | 65 % | 174.5 | 230.6 | 76 % |
| Qwen3 Q3_K_M | 8,928 | 12,918 | 69 % | 183.1 | 227.4 | 81 % |
| Qwen3 Q4_0 | 8,723 | 12,272 | 71 % | 231.8 | 247.2 | 94 % |
| Qwen3 Q4_1 | 6,591 | 14,344 | 46 % | 221.3 | 259.5 | 85 % |
| Qwen3 Q4_K_M | 8,780 | 14,491 | 61 % | 211.5 | 236.0 | 90 % |
| Qwen3 Q5_0 | 8,947 | 14,324 | 62 % | 182.5 | 210.5 | 87 % |
| Qwen3 Q5_1 | 6,076 | 13,062 | 47 % | 205.1 | 234.7 | 87 % |
| Qwen3 Q5_K_M | 5,906 | 10,538 | 56 % | 141.8 | 169.2 | 84 % |
| Qwen3 Q6_K | 6,745 | 9,669 | 70 % | 141.8 | 156.7 | 90 % |
| Qwen3 Q8_0 | 7,491 | 13,571 | 55 % | 155.0 | 168.7 | 92 % |
| Gemma 3 270M Q8_0 | 19,523 | 24,542 | **80 %** | 284.4 | 297.7 | **96 %** |

\* llama.cpp's F16 GPU run was abnormally low this round (see Method).

### CPU only

| Model | FI prompt | llama.cpp prompt | % | FI decode | llama.cpp decode | % |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 F16 | 362 | 275 | **132 %** | 30.3 | 35.6 | 85 % |
| Qwen3 Q2_K | 348 | 408 | 85 % | 22.3 | 53.5 | 42 % |
| Qwen3 Q3_K_M | 372 | 669 | 56 % | 35.3 | 96.3 | 37 % |
| Qwen3 Q4_0 | 356 | 561 | 63 % | 40.2 | 101.3 | 40 % |
| Qwen3 Q4_1 | 359 | 265 | **135 %** | 38.6 | 81.1 | 48 % |
| Qwen3 Q4_K_M | 376 | 810 | 46 % | 39.1 | 97.8 | 40 % |
| Qwen3 Q5_0 | 222 | 358 | 62 % | 27.3 | 91.0 | 30 % |
| Qwen3 Q5_1 | 250 | 176 | **142 %** | 26.4 | 63.8 | 41 % |
| Qwen3 Q5_K_M | 332 | 565 | 59 % | 26.7 | 51.2 | 52 % |
| Qwen3 Q6_K | 190 | 542 | 35 % | 21.4 | 63.7 | 34 % |
| Qwen3 Q8_0 | 328 | 306 | **107 %** | 32.5 | 45.3 | 72 % |
| Gemma 3 270M Q8_0 | 888 | 1,296 | 69 % | 89.3 | 89.7 | **100 %** |

### Summary: round 1 → round 2

| | Round 1 mean | **Round 2 mean** | Round 2 range |
|---|---:|---:|---|
| GPU decode | 79 % | **91 %** | 76 % (Q2_K) – 130 % (F16\*) |
| GPU prompt | 56 % | **67 %** | 46 % (Q4_1) – 119 % (F16\*); Gemma 3 13 % → 80 % |
| CPU decode | 47 % | **52 %** | 30 % (Q5_0) – 100 % (Gemma 3) |
| CPU prompt | 47 % | **83 %** | 35 % (Q6_K) – 142 % (Q5_1) |
| **All four** | 57 % | **73 %** | |

### Head-to-head scoreboard (round 2)

Each cell is FortInfer's speed as a share of llama.cpp (100 % = equal).
🟢 ≥ 80 % · 🟡 60–79 % · 🟠 40–59 % · 🔴 < 40 %. Bold cells are where
FortInfer was as fast or faster (7 of 48; in round 1 it was 0 of 48).
"Average" is the plain mean of the four columns, used here only to rank the
models.

| Model | GPU decode | GPU prompt | CPU decode | CPU prompt | **Average** |
|---|:---:|:---:|:---:|:---:|:---:|
| Qwen3 F16 | **🟢 130 %\*** | **🟢 119 %\*** | 🟢 85 % | **🟢 132 %** | **116 %** |
| Gemma 3 270M Q8_0 | 🟢 96 % | 🟢 80 % | **🟢 100 %** | 🟡 69 % | **86 %** |
| Qwen3 Q8_0 | 🟢 92 % | 🟠 55 % | 🟡 72 % | **🟢 107 %** | **82 %** |
| Qwen3 Q5_1 | 🟢 87 % | 🟠 47 % | 🟠 41 % | **🟢 142 %** | **79 %** |
| Qwen3 Q4_1 | 🟢 85 % | 🟠 46 % | 🟠 48 % | **🟢 135 %** | **79 %** |
| Qwen3 Q4_0 | 🟢 94 % | 🟡 71 % | 🟠 40 % | 🟡 63 % | **67 %** |
| Qwen3 Q2_K | 🟡 76 % | 🟡 65 % | 🟠 42 % | 🟢 85 % | **67 %** |
| Qwen3 Q5_K_M | 🟢 84 % | 🟠 56 % | 🟠 52 % | 🟠 59 % | **63 %** |
| Qwen3 Q3_K_M | 🟢 81 % | 🟡 69 % | 🔴 37 % | 🟠 56 % | **60 %** |
| Qwen3 Q5_0 | 🟢 87 % | 🟡 62 % | 🔴 30 % | 🟡 62 % | **60 %** |
| Qwen3 Q4_K_M | 🟢 90 % | 🟡 61 % | 🟠 40 % | 🟠 46 % | **59 %** |
| Qwen3 Q6_K | 🟢 90 % | 🟡 70 % | 🔴 34 % | 🔴 35 % | **57 %** |
| **Mean** | **91 %** | **67 %** | **52 %** | **83 %** | **73 %** |

### Correctness

- **Same text as before the round-2 changes:** greedy output of every model is
  byte-identical to the round-1 build, on CPU and on GPU.
- **CPU vs GPU:** byte-identical for 11 of the 12 models. Q4_1 is the
  exception: the GPU prefill quantizes activations to int8 per 32 values, and
  the first token is a near-tie (`Answer:` vs `**Answer:**`). llama.cpp's own
  output differs from both, so this is rounding, not a bug. With
  `--no-mmq --kv-f32` (FP32 prefill) the GPU matches the CPU again.
- **Kernel tests:** `build.ps1 -Test` checks every GPU kernel against the CPU
  kernels. That covers 13 weight types × mat-vec / dp4a / FP32 / tensor-core
  mat-mul (including n_in = 640, not a multiple of 256), plus attention with
  and without sliding window and softcap at head_dim 64/128/256, both
  tensor-core prefill and decode.
- **Gemma 3 vs llama.cpp:** on a 2,652-token prompt (longer than the 512-token
  window), FortInfer's text matches llama.cpp's.

## What changed between the rounds

| Weak spot (round 1) | Cause found | Change | Round 1 → 2 |
|---|---|---|---|
| Gemma 3 GPU prompt 13 % | n_in = 640 is not a multiple of 256, so every mat-mul fell back to FP32 | int8 tensor-core mat-mul accepts any n_in % 32 = 0 (partial 256-steps, zero-filled); head_dim-256 tensor-core attention | 3,977 → 19,523 tok/s, 13 % → 80 % |
| GPU decode 79 % | many small kernels per layer | fused QK-norm + RoPE + fp16 KV store; fused residual-add + RMSNorm (also the next layer's norm); "vec" decode attention (4 warps, lane owns head_dim/32) | 79 % → 91 % |
| GPU prompt 56 % | Q/K/V and gate/up each re-quantized the same input | quantize the activation once and reuse it | 56 % → 67 % |
| CPU prompt 47 % | x tile re-read from L2 per row; serial per-token glue | 4×4 register-blocked GEMM micro-kernel; OpenMP over per-token norm / RoPE / SwiGLU / residual | 47 % → 83 % |
| CPU K-quants | branchy Q3_K decode | branch-free Q3_K mat-vec | Q3_K decode 29 % → 37 % |
| Q4_1 CPU ≠ GPU | near-tie, see Correctness | none needed | — |

Tried and reverted (no gain or slower): 128-row MMQ tiles with dynamic shared
memory (~225 vs ~165 µs per call), an int8 MMVQ Q8_0 decode mat-vec,
`#pragma unroll 4` in the Q8_0 mat-vec, a Q2_K bsum rewrite (0.87–0.95×), a
CPU mat-mul tile of 128.

## FortInfer over time (GPU, same workload)

| Type | Prompt: before perf work | 2026-12-02 | 12-03 AM | 12-03 PM | Decode: before | 12-03 AM | 12-03 PM |
|---|---:|---:|---:|---:|---:|---:|---:|
| F16 | 648 | 616 | 9,493 | 9,216 | 58 | 115 | 115 |
| Q2_K | 614 | 3,792 | 7,971 | 6,634 | 69 | 216 | 175 |
| Q3_K_M | 913 | 4,239 | 9,287 | 8,928 | 82 | 201 | 183 |
| Q4_0 | 4,079 | 4,100 | 10,200 | 8,723 | 142 | 231 | 232 |
| Q4_1 | 3,087 | 3,093 | 7,453 | 6,591 | 141 | 226 | 221 |
| Q4_K_M | 3,806 | 3,801 | 8,756 | 8,780 | 138 | 212 | 212 |
| Q5_0 | 3,871 | 3,877 | 9,440 | 8,947 | 133 | 206 | 183 |
| Q5_1 | 3,101 | 3,099 | 6,893 | 6,076 | 135 | 200 | 205 |
| Q5_K_M | 3,597 | 3,594 | 8,492 | 5,906 | 132 | 190 | 142 |
| Q6_K | 4,221 | 4,222 | 9,751 | 6,745 | 127 | 188 | 142 |
| Q8_0 | | 3,476 | 8,027 | 7,491 | | 164 | 155 |
| Gemma 3 Q8_0 | | | 3,977 | 19,523 | | 290 | 284 |

The afternoon (PM) machine was slower for both engines (see Method), so the
PM absolute numbers are not lower because of the code; the ratios to
llama.cpp went up for every column. Earlier history: a register prefetch in
the int8 tensor-core mat-mul, an f16/bf16 tensor-core mat-mul (F16: 616 →
9,493) and a default prefill batch of 512 instead of 64 raised the prompt
speed 2–15× from 2026-12-02 to the morning of 2026-12-03.

## CPU decode with int8 activations (2026-12-03, afternoon)

Same machine and settings as the CPU-only table above: 252-token prompt, 64
decode tokens, `-ngl 0`. llama.cpp ran with `-dev none -t 12`. FortInfer
values are the median of 3 runs. The two runs were back to back.

| Model | FI decode, int8 path | FI decode, FP32 (`--no-mmq`) | llama.cpp decode | int8 vs llama.cpp |
|---|---:|---:|---:|---:|
| Qwen3 Q8_0 | 56.2 | 56.3 | 52.8 | **106 %** |
| Qwen3 Q4_0 | 57.7 | 42.9 | 106.2 | 54 % |
| Qwen3 Q4_1 | 43.3 | 40.4 | 101.7 | 43 % |
| Qwen3 Q2_K | 42.1 | 38.4 | 94.0 | 45 % |
| Qwen3 Q5_0 † | 29.6 | 32.2 | 83.7 | 35 % |
| Qwen3 Q5_1 † | 24.5 | 34.1 | 91.1 | 27–37 % |
| Qwen3 Q3_K_M † | 39.3 | 38.5 | 117.7 | 33 % |
| Qwen3 Q4_K_M † | 46.1 | 50.1 | 107.8 | 43–46 % |
| Qwen3 Q5_K_M † | 41.5 | 42.9 | 96.2 | 43–45 % |
| Qwen3 Q6_K † | 33.5 | 34.2 | 78.9 | 43 % |
| Qwen3 F16 † | 34.2 | 28.6 | 36.6 | 78–93 % |
| Gemma 3 270M Q8_0 | 125.1 | 126.0 | 140.0 | 89 % |

† runs the FP32 kernels in both columns, so the difference between the two
FortInfer columns is noise. Single runs spread by ±20 % (for example
Q5_1: 21.5 / 24.5 / 30.5).

Per mat-vec (3072 × 1024, one thread), int8 against FP32:

| Q4_0 | Q4_1 | Q8_0 | Q2_K | Q5_0 | Q4_K | Q5_K | Q6_K | Q3_K |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.33–1.71× | 1.55–1.64× | 1.06–1.17× | 1.15–1.19× | 0.72× | 0.55–0.63× | 0.74–0.86× | 0.83–0.90× | 0.74–0.80× |

So `use_int8` turns int8 on only for Q4_0, Q4_1, Q8_0 and Q2_K. The kernels
for the other types are kept and unit-tested (`set_cpu_int8(.true.,
all=.true.)`).

Greedy text with the int8 path is the same as with FP32 on the tested
prompt (64 greedy tokens on Q4_0, Q4_1, Q8_0 and Q2_K). It is not
bit-identical, so byte-for-byte CPU/GPU comparisons use `--no-mmq`.

## Where the remaining gap is

- **CPU decode for the K-quants and Q5_x (33–46 %), Q4_0/Q4_1 (43–54 %).**
  The int8 kernels for Q4_0/Q4_1/Q8_0/Q2_K beat the FP32 ones and bring Q8_0
  level with llama.cpp. The int8 kernels for K-quants and Q5_x are slower
  than FP32 with gfortran's auto-vectorisation. llama.cpp uses one
  activation scale per 256 values (q8_K) and hand-written AVX2/AVX-512 VNNI
  intrinsics, so the whole super-block stays in integers. Next steps: a
  q8_K-style activation, or a small C kernel with intrinsics.
- **CPU prompt for Q4_K/Q6_K (35–46 %).** The GEMM micro-kernel dequantizes
  to FP32 first; llama.cpp stays in int8.
- **GPU prompt for Q4_1/Q5_1/Q8_0 (46–55 %).** One fixed 64×64 int8 MMQ tile,
  2 blocks per SM (170–236 registers, ~44 KB shared memory). *Inferred, not
  profiled against llama.cpp:* llama.cpp picks tile sizes per shape and uses
  stream-K. A 128-row tile was tried and was slower.
- **GPU decode Q2_K (76 %).** The Q2_K mat-vec; a rewrite was tried and was
  slower.

## Raw runs

FortInfer round 2, 3 runs each (tok/s), in the order run:

| Model | CPU prompt | CPU decode | GPU prompt | GPU decode |
|---|---|---|---|---|
| Qwen3 F16 | 362.1 / 350.5 / 376.6 | 30.3 / 25.9 / 32.4 | 9,656 / 7,923 / 9,216 | 118.2 / 96.4 / 114.9 |
| Qwen3 Q2_K | 348.5 / 374.0 / 296.3 | 29.6 / 22.2 / 22.3 | 5,061 / 6,936 / 6,634 | 168.8 / 174.5 / 184.7 |
| Qwen3 Q3_K_M | 354.8 / 390.5 / 371.9 | 35.3 / 37.9 / 31.4 | 7,717 / 8,928 / 8,940 | 200.9 / 177.9 / 183.1 |
| Qwen3 Q4_0 | 383.0 / 356.0 / 354.2 | 41.3 / 39.9 / 40.2 | 7,541 / 9,601 / 8,723 | 224.9 / 231.8 / 237.3 |
| Qwen3 Q4_1 | 358.9 / 368.4 / 348.4 | 38.6 / 39.2 / 36.8 | 5,086 / 7,077 / 6,591 | 210.7 / 236.2 / 221.3 |
| Qwen3 Q4_K_M | 364.5 / 376.3 / 399.9 | 39.1 / 37.2 / 45.0 | 7,120 / 8,780 / 8,822 | 211.5 / 193.2 / 216.7 |
| Qwen3 Q5_0 | 238.2 / 222.0 / 216.5 | 27.3 / 25.4 / 29.5 | 7,515 / 8,947 / 9,159 | 207.7 / 157.7 / 182.5 |
| Qwen3 Q5_1 | 249.9 / 263.9 / 222.8 | 31.4 / 20.0 / 26.4 | 6,076 / 6,022 / 6,587 | 171.9 / 207.6 / 205.1 |
| Qwen3 Q5_K_M | 344.9 / 266.5 / 331.9 | 26.0 / 26.7 / 28.8 | 5,071 / 5,906 / 6,402 | 139.5 / 142.6 / 141.8 |
| Qwen3 Q6_K | 189.7 / 188.5 / 197.3 | 24.0 / 18.2 / 21.4 | 5,999 / 6,745 / 7,590 | 141.8 / 138.9 / 152.7 |
| Qwen3 Q8_0 | 336.8 / 328.3 / 325.8 | 37.6 / 16.4 / 32.5 | 5,535 / 7,534 / 7,491 | 153.2 / 155.0 / 163.9 |
| Gemma 3 270M Q8_0 | 1,002 / 888.4 / 877.5 | 88.7 / 89.3 / 93.0 | 19,523 / 23,361 / 17,337 | 284.4 / 298.0 / 252.4 |

The first GPU prompt run of each model is usually 15–20 % slower: it pays for
the PTX JIT and the first CUDA allocations.

## Reproduce

```powershell
./build.ps1
# FortInfer: CPU and GPU speed, plus the CPU = GPU output check
./tools/bench.ps1 -Models D:\models\*.gguf -Prompt prompt.txt
# llama.cpp
llama-bench -m D:\models\qwen3-Q4_0.gguf -p 252 -n 64 -ngl 99 -r 3
llama-bench -m D:\models\qwen3-Q4_0.gguf -p 252 -n 64 -ngl 0 -dev none -t 12 -r 3
# per-kernel GPU timing (prints a table after the prompt and after generation)
$env:FORTINFER_PROFILE = 1; ./build/fortinfer -m D:\models\qwen3-Q4_0.gguf -f prompt.txt -n 64
```

Laptop speeds vary by about ±10–20 % between runs (clocks, temperature, power
limits, background load), and CPU numbers vary more. Run several times and
compare medians.

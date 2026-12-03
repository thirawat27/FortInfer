# FortInfer vs llama.cpp

Measured 2026-12-03 on one laptop. Both engines used the same GGUF files and
the same prompt, run back to back.

| | |
|---|---|
| CPU | AMD Ryzen 7 8845HS (8 cores / 16 threads), Windows 11, on AC power |
| GPU | NVIDIA RTX 4050 Laptop (6 GB, sm_89), driver 621.47 |
| Models | Qwen3-0.6B, quantized to each type with `llama-quantize` (Q8_0: the original Qwen3-0.6B-Q8_0.gguf); gemma-3-270m-it Q8_0 (ggml-org) |
| Workload | 252-token prompt (pp), 64 generated tokens (tg), greedy |
| FortInfer | commit after `a805ff0` with the Q4_0/Q4_1 kernel fix. `fortinfer -f prompt.txt -n 64 -t 0 -c 1024`, CPU `-ngl 0`, GPU `-ngl -1`, default prefill batch 512 |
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
- **CPU absolute numbers are lower than on 2026-12-02.** That is true for both
  engines: llama.cpp Q8_0 decode went from 76 to 56 tok/s on the same binary.
  Compare the ratios, not the absolute CPU numbers, against older tables.

## Results (tok/s; % = FortInfer as a share of llama.cpp)

### GPU (everything offloaded)

| Model | FI prompt | llama.cpp prompt | % | FI decode | llama.cpp decode | % |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 F16 | 9,493 | 12,713 | **75 %** | 114.7 | 127.8 | **90 %** |
| Qwen3 Q2_K | 7,971 | 12,484 | 64 % | 215.6 | 291.3 | 74 % |
| Qwen3 Q3_K_M | 9,287 | 14,747 | 63 % | 200.9 | 253.2 | 79 % |
| Qwen3 Q4_0 | 10,200 | 15,974 | 64 % | 231.1 | 286.4 | 81 % |
| Qwen3 Q4_1 | 7,453 | 15,011 | 50 % | 226.1 | 281.2 | 80 % |
| Qwen3 Q4_K_M | 8,756 | 15,542 | 56 % | 211.6 | 273.7 | 77 % |
| Qwen3 Q5_0 | 9,440 | 15,388 | 61 % | 205.9 | 265.2 | 78 % |
| Qwen3 Q5_1 | 6,893 | 14,258 | 48 % | 199.7 | 258.6 | 77 % |
| Qwen3 Q5_K_M | 8,492 | 15,371 | 55 % | 190.2 | 245.6 | 77 % |
| Qwen3 Q6_K | 9,751 | 13,838 | 70 % | 188.1 | 236.9 | 79 % |
| Qwen3 Q8_0 | 8,027 | 15,119 | 53 % | 163.9 | 204.3 | 80 % |
| Gemma 3 270M Q8_0 | 3,977 | 30,466 | 13 % | 289.6 | 370.0 | 78 % |

### CPU only

| Model | FI prompt | llama.cpp prompt | % | FI decode | llama.cpp decode | % |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 F16 | 190 | 259 | 73 % | 19.0 | 29.9 | 64 % |
| Qwen3 Q2_K | 212 | 577 | 37 % | 29.5 | 108.2 | 27 % |
| Qwen3 Q3_K_M | 215 | 581 | 37 % | 26.7 | 91.9 | 29 % |
| Qwen3 Q4_0 | 203 | 538 | 38 % | 32.5 | 82.1 | 40 % |
| Qwen3 Q4_1 | 206 | 277 | 74 % | 31.1 | 87.5 | 36 % |
| Qwen3 Q4_K_M | 210 | 769 | 27 % | 43.3 | 86.6 | 50 % |
| Qwen3 Q5_0 | 159 | 333 | 48 % | 28.4 | 75.3 | 38 % |
| Qwen3 Q5_1 | 165 | 208 | **79 %** | 25.4 | 71.2 | 36 % |
| Qwen3 Q5_K_M | 201 | 559 | 36 % | 32.5 | 71.8 | 45 % |
| Qwen3 Q6_K | 160 | 598 | 27 % | 25.6 | 73.1 | 35 % |
| Qwen3 Q8_0 | 208 | 378 | 55 % | 44.3 | 55.5 | **80 %** |
| Gemma 3 270M Q8_0 | 473 | 1,272 | 37 % | 86.0 | 106.4 | **81 %** |

### Summary

| | FortInfer / llama.cpp | Best | Weakest |
|---|---|---|---|
| GPU decode | **74–90 %** | F16 90 % | Q2_K 74 % |
| GPU prompt (Qwen3) | **48–75 %** | F16 75 %, Q6_K 70 % | Q5_1 48 % |
| CPU decode | 27–81 % | Gemma3 81 %, Q8_0 80 % | Q2_K 27 % |
| CPU prompt | 27–79 % | Q5_1 79 %, Q4_1 74 % | Q4_K, Q6_K 27 % |

### Head-to-head scoreboard

Each cell is FortInfer's speed as a share of llama.cpp (100 % = equal).
🟢 ≥ 80 % · 🟡 60–79 % · 🟠 40–59 % · 🔴 < 40 %. llama.cpp is faster in all
48 cells. "Average" is the plain mean of the four columns, used here only to
rank the models.

| Model | GPU decode | GPU prompt | CPU decode | CPU prompt | **Average** |
|---|:---:|:---:|:---:|:---:|:---:|
| Qwen3 F16 | 🟢 90 % | 🟡 75 % | 🟡 64 % | 🟡 73 % | **76 %** |
| Qwen3 Q8_0 | 🟢 80 % | 🟠 53 % | 🟢 80 % | 🟠 55 % | **67 %** |
| Qwen3 Q4_1 | 🟢 80 % | 🟠 50 % | 🔴 36 % | 🟡 74 % | **60 %** |
| Qwen3 Q5_1 | 🟡 77 % | 🟠 48 % | 🔴 36 % | 🟡 79 % | **60 %** |
| Qwen3 Q5_0 | 🟡 78 % | 🟡 61 % | 🔴 38 % | 🟠 48 % | **56 %** |
| Qwen3 Q4_0 | 🟢 81 % | 🟡 64 % | 🟠 40 % | 🔴 38 % | **56 %** |
| Qwen3 Q5_K_M | 🟡 77 % | 🟠 55 % | 🟠 45 % | 🔴 36 % | **53 %** |
| Qwen3 Q6_K | 🟡 79 % | 🟡 70 % | 🔴 35 % | 🔴 27 % | **53 %** |
| Qwen3 Q4_K_M | 🟡 77 % | 🟠 56 % | 🟠 50 % | 🔴 27 % | **53 %** |
| Gemma 3 270M Q8_0 | 🟡 78 % | 🔴 13 % | 🟢 81 % | 🔴 37 % | **52 %** |
| Qwen3 Q3_K_M | 🟡 79 % | 🟡 63 % | 🔴 29 % | 🔴 37 % | **52 %** |
| Qwen3 Q2_K | 🟡 74 % | 🟡 64 % | 🔴 27 % | 🔴 37 % | **51 %** |
| **Mean** | **79 %** | **56 %** | **47 %** | **47 %** | **57 %** |

### Correctness

- **CPU vs GPU:** FortInfer's greedy output is byte-identical on CPU and GPU
  for 11 of the 12 models. Q4_1 is the exception: the GPU prefill quantizes
  activations to int8 per 32 values, which changes the text slightly. With
  `--no-mmq --kv-f32` (FP32 prefill) it matches the CPU again.
- **Kernel tests:** `build.ps1 -Test` checks every GPU kernel against the CPU
  kernels. That covers 13 weight types × mat-vec / dp4a / FP32 / tensor-core
  mat-mul, plus attention with and without sliding window and softcap at
  head_dim 64/128/256.
- **Gemma 3 vs llama.cpp:** on a 2,652-token prompt (longer than the 512-token
  window), FortInfer's text matches llama.cpp's.

## FortInfer over time (GPU, same workload)

| Type | Prompt: before perf work | 2026-12-02 | **now** | Decode: before | **now** |
|---|---:|---:|---:|---:|---:|
| F16 | 648 | 616 | **9,493** | 58 | 115 |
| Q2_K | 614 | 3,792 | **7,971** | 69 | 216 |
| Q3_K_M | 913 | 4,239 | **9,287** | 82 | 201 |
| Q4_0 | 4,079 | 4,100 | **10,200** | 142 | 231 |
| Q4_1 | 3,087 | 3,093 | **7,453** | 141 | 226 |
| Q4_K_M | 3,806 | 3,801 | **8,756** | 138 | 212 |
| Q5_0 | 3,871 | 3,877 | **9,440** | 133 | 206 |
| Q5_1 | 3,101 | 3,099 | **6,893** | 135 | 200 |
| Q5_K_M | 3,597 | 3,594 | **8,492** | 132 | 190 |
| Q6_K | 4,221 | 4,222 | **9,751** | 127 | 188 |
| Q8_0 | | 3,476 | **8,027** | | 164 |

From 2026-12-02 to now:

- **Prompt speed went up about 2–15×.** Three changes did it: a register
  prefetch in the int8 tensor-core mat-mul, a new f16/bf16 tensor-core
  mat-mul (F16: 616 → 9,493), and a default prefill batch of 512 instead of 64.
- **The GPU prompt gap to llama.cpp closed** from 21–31 % of llama.cpp to
  48–75 %.

A note on Q4_0/Q4_1 on the CPU: an earlier CPU kernel rewrite (a 16-lane
vector accumulator) halved their decode speed. The original loop is back.
Back to back, Q4_0 decode went from 5.5–11.5 tok/s to 22.6–31.3 tok/s; the old
build gave 23.8–28.3. The other rewritten kernels are equal to the old ones or
faster: Q2_K about +30 %, and F16/Q4_K/Q5_K/Q6_K the same within noise.

## Where the remaining gap is

- **Gemma 3 GPU prefill (13 %).** Gemma 3 270M has head_dim 256, so prefill
  attention takes the FP32 tile kernel instead of tensor cores (head_dim 64/128
  only). On a model this small, attention and the 262k-row output head
  dominate. A head_dim-256 tensor-core attention kernel is the next step.
- **GPU prefill (48–75 %).** FortInfer's int8 MMQ uses one fixed tile shape.
  *Inferred, not profiled against llama.cpp:* llama.cpp picks tile sizes per
  shape and uses stream-K. The types with a min term (Q4_1, Q5_1) are weakest.
- **GPU decode (74–90 %).** *Inferred:* each layer still launches separate
  norm, RoPE and residual-add kernels, which llama.cpp fuses.
- **CPU (27–81 %).**
  - Decode keeps activations in FP32 and relies on gfortran's
    auto-vectorisation.
  - llama.cpp quantizes activations to int8 and uses hand-written AVX2/AVX-512
    integer dot products.
  - An int8-activation kernel was tried and was slower with gfortran (no VNNI
    dot product from the compiler).
  - Prefill gaps are largest for the K-quants (27–37 %).

## Raw runs

FortInfer, 3 runs each (tok/s), in the order run:

| Model | CPU prompt | CPU decode | GPU prompt | GPU decode |
|---|---|---|---|---|
| Qwen3 F16 | 189.7 / 192.5 / 188.3 | 19.0 / 18.1 / 23.0 | 9,487 / 9,505 / 9,493 | 114.7 / 114.5 / 116.1 |
| Qwen3 Q2_K | 197.4 / 218.7 / 212.2 | 31.1 / 29.5 / 29.5 | 6,532 / 8,026 / 7,971 | 209.0 / 215.6 / 216.6 |
| Qwen3 Q3_K_M | 214.9 / 218.7 / 214.8 | 30.5 / 26.6 / 26.7 | 7,703 / 9,287 / 9,326 | 195.4 / 202.7 / 200.9 |
| Qwen3 Q4_0 | 219.2 / 203.0 / 196.3 | 34.7 / 31.8 / 32.5 | 8,428 / 10,200 / 10,223 | 231.1 / 247.7 / 227.8 |
| Qwen3 Q4_1 | 198.4 / 208.9 / 205.7 | 31.1 / 35.1 / 28.8 | 6,149 / 7,512 / 7,453 | 226.1 / 237.4 / 218.9 |
| Qwen3 Q4_K_M | 210.3 / 197.5 / 225.1 | 43.3 / 39.8 / 44.5 | 7,292 / 8,815 / 8,756 | 211.6 / 207.6 / 214.0 |
| Qwen3 Q5_0 | 172.0 / 159.2 / 156.8 | 28.5 / 29.2 / 25.9 | 7,865 / 9,440 / 9,469 | 206.0 / 204.7 / 218.0 |
| Qwen3 Q5_1 | 164.6 / 160.1 / 170.8 | 23.0 / 25.4 / 28.6 | 6,139 / 7,496 / 6,893 | 203.0 / 199.7 / 189.1 |
| Qwen3 Q5_K_M | 201.0 / 208.5 / 199.7 | 33.5 / 32.5 / 26.8 | 7,045 / 8,492 / 8,533 | 189.4 / 190.2 / 199.1 |
| Qwen3 Q6_K | 151.8 / 161.5 / 160.1 | 25.6 / 28.4 / 25.0 | 8,266 / 9,943 / 9,751 | 188.1 / 195.0 / 166.7 |
| Qwen3 Q8_0 | 208.5 / 192.4 / 211.9 | 44.3 / 38.5 / 44.9 | 6,694 / 8,087 / 8,027 | 164.1 / 163.9 / 163.9 |
| Gemma 3 270M Q8_0 | 439.9 / 473.1 / 484.2 | 80.6 / 93.3 / 86.0 | 3,653 / 4,034 / 3,977 | 296.4 / 289.6 / 289.6 |

The first GPU prompt run of each model is 15–20 % slower: it pays for the PTX
JIT and the first CUDA allocations.

## Reproduce

```powershell
./build.ps1
# FortInfer: CPU and GPU speed, plus the CPU = GPU output check
./tools/bench.ps1 -Models D:\models\*.gguf -Prompt prompt.txt
# llama.cpp
llama-bench -m D:\models\qwen3-Q4_0.gguf -p 252 -n 64 -ngl 99 -r 3
llama-bench -m D:\models\qwen3-Q4_0.gguf -p 252 -n 64 -ngl 0 -dev none -t 12 -r 3
```

Laptop speeds vary by about ±10–20 % between runs (clocks, temperature, power
limits, background load), and CPU numbers vary more. Run several times and
compare medians.

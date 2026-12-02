# FortInfer vs llama.cpp

Measured 2026-12-02 on the same laptop, with the same GGUF files and the same
prompt length.

| | |
|---|---|
| CPU | AMD Ryzen 7 8845HS (8 cores / 16 threads), Windows 11 |
| GPU | NVIDIA RTX 4050 Laptop (6 GB, sm_89), driver 621.47 |
| Model | Qwen3-0.6B, quantized to each type with `llama-quantize` (Q8_0: the original Qwen3-0.6B-Q8_0.gguf) |
| Workload | 252-token prompt, 64 generated tokens, greedy |
| FortInfer | `fortinfer -f prompt.txt -n 64 -t 0 -c 1024`, CPU = `-ngl 0`, GPU = `-ngl -1` (`tools/bench.ps1`) |
| llama.cpp | build aa75ff3 (CUDA, MSVC). GPU: `llama-bench -p 252 -n 64 -ngl 99 -r 5`. CPU: `llama-bench -p 252 -n 64 -ngl 0 -dev none -t 12 -r 3` |

FortInfer's CPU decode uses 12 of the 16 threads (3/4, see ARCHITECTURE.md
decision 8), so llama.cpp's CPU run also uses 12 threads. With 16 threads,
llama.cpp Q8_0 gives 544 prompt / 69.3 decode tok/s.

## Results (tok/s; ratio = FortInfer / llama.cpp)

### GPU (everything offloaded)

| Type | FI prompt | llama.cpp prompt | ratio | FI decode | llama.cpp decode | ratio |
|---|---:|---:|---:|---:|---:|---:|
| F16 | 616 | 12427 | 0.05 | 121 | 122 | **1.00** |
| Q2_K | 3792 | 12051 | 0.31 | 223 | 292 | 0.76 |
| Q3_K_M | 4239 | 14369 | 0.30 | 202 | 252 | 0.80 |
| Q4_0 | 4100 | 15111 | 0.27 | 248 | 289 | 0.86 |
| Q4_1 | 3093 | 14213 | 0.22 | 235 | 269 | 0.87 |
| Q4_K_M | 3801 | 14696 | 0.26 | 217 | 261 | 0.83 |
| Q5_0 | 3877 | 14264 | 0.27 | 227 | 255 | 0.89 |
| Q5_1 | 3099 | 14856 | 0.21 | 218 | 273 | 0.80 |
| Q5_K_M | 3594 | 15044 | 0.24 | 203 | 265 | 0.77 |
| Q6_K | 4222 | 15139 | 0.28 | 201 | 245 | 0.82 |
| Q8_0 | 3476 | 16129 | 0.22 | 186 | 218 | 0.85 |

### CPU only

| Type | FI prompt | llama.cpp prompt | ratio | FI decode | llama.cpp decode | ratio |
|---|---:|---:|---:|---:|---:|---:|
| F16 | 200 | 344 | 0.58 | 29.5 | 43.5 | 0.68 |
| Q2_K | 262 | 773 | 0.34 | 37.8 | 136 | 0.28 |
| Q3_K_M | 261 | 822 | 0.32 | 40.3 | 122 | 0.33 |
| Q4_0 | 265 | 653 | 0.41 | 49.4 | 121 | 0.41 |
| Q4_1 | 251 | 329 | 0.76 | 47.1 | 95.1 | 0.50 |
| Q4_K_M | 259 | 932 | 0.28 | 52.8 | 105 | 0.50 |
| Q5_0 | 211 | 412 | 0.51 | 37.0 | 82.9 | 0.45 |
| Q5_1 | 207 | 266 | 0.78 | 34.0 | 90.4 | 0.38 |
| Q5_K_M | 249 | 722 | 0.34 | 41.8 | 92.8 | 0.45 |
| Q6_K | 190 | 710 | 0.27 | 36.1 | 85.3 | 0.42 |
| Q8_0 | 250 | 476 | 0.53 | 62.0 | 76.4 | 0.81 |

### Summary

| | FortInfer / llama.cpp |
|---|---|
| GPU decode | **76–100 %** (F16 equal) |
| GPU prefill | 21–31 % (F16: 5 %) |
| CPU decode | 28–81 % (best: Q8_0, F16) |
| CPU prefill | 27–78 % |

### Correctness

Greedy output is byte-identical between FortInfer's CPU and GPU backends for
every type except Q4_1. There the GPU prefill quantizes the activations to
int8 per 32 values, which changes the text slightly; with `--no-mmq --kv-f32`
(FP32 prefill) the GPU output matches the CPU again. The GPU kernels are also
checked against the CPU kernels in `build.ps1 -Test` (12 weight types ×
mat-vec / dp4a / FP32 / tensor-core mat-mul).

## FortInfer before and after the performance pass

Same workload. "Before" is the tree before the decode work (persistent CPU
thread team, CUDA graphs, new mat-vec kernels, adaptive attention chunk) and
before the Q2_K/Q3_K tensor-core prefill.

| Type | CPU decode | GPU decode | GPU prompt |
|---|---|---|---|
| F16 | 21.7 → 29.5 | 58 → 121 | 648 → 616 |
| Q2_K | 23.9 → 37.8 | 69 → 223 | 614 → **3792** |
| Q3_K_M | 27.4 → 40.3 | 82 → 202 | 913 → **4239** |
| Q4_0 | 22.2 → 49.4 | 142 → 248 | 4079 → 4100 |
| Q4_1 | 21.8 → 47.1 | 141 → 235 | 3087 → 3093 |
| Q4_K_M | 32.6 → 52.8 | 138 → 217 | 3806 → 3801 |
| Q5_0 | 11.6 → 37.0 | 133 → 227 | 3871 → 3877 |
| Q5_1 | 13.0 → 34.0 | 135 → 218 | 3101 → 3099 |
| Q5_K_M | 26.8 → 41.8 | 132 → 203 | 3597 → 3594 |
| Q6_K | 26.1 → 36.1 | 127 → 201 | 4221 → 4222 |

## Where the remaining gap is

- **GPU prefill (3–5×).** FortInfer's int8 tensor-core mat-mul uses one fixed
  64 × 32 tile and decodes each weight super-block into shared memory per
  block. *Inferred, not profiled against llama.cpp:* llama.cpp's MMQ picks
  larger tiles per shape and overlaps loads with compute. F16/BF16 still run
  the FP32 mat-mul (20× gap); an f16 `mma` kernel is the next step.
- **GPU decode (0.8–0.9×).** *Inferred:* each layer still launches separate
  norm, RoPE, bias and residual-add kernels, which llama.cpp fuses.
- **CPU (0.3–0.8×).** The CPU kernels keep activations in FP32 and rely on
  gfortran auto-vectorisation; llama.cpp quantizes activations to int8 and
  uses hand-written AVX2/AVX-512 integer dot products. The gap is largest
  where FortInfer has no fused kernel at all (Q2_K, Q3_K: ~0.3×).

## Reproduce

```powershell
./build.ps1
./tools/bench.ps1 -Models D:\models\qwen3-*.gguf -Prompt prompt.txt
llama-bench -m D:\models\qwen3-Q4_0.gguf -p 252 -n 64 -ngl 99 -r 5
llama-bench -m D:\models\qwen3-Q4_0.gguf -p 252 -n 64 -ngl 0 -dev none -t 12 -r 3
```

Laptop GPU decode varies by about ±10–20 % between runs (clocks, power
limits). FortInfer reads its numbers from the CLI's `[prompt]`/`[decode]`
lines, which include sampling and detokenization; `llama-bench` measures
the model only, which slightly favours llama.cpp on decode.

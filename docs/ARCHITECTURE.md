# FortInfer — Architecture Note (Scan Mode)

**Pass level:** Scan Mode. The project started greenfield; this note records
the design as built so humans and future agents can continue from it.
Everything below is **implemented** unless marked *proposed*. Last updated
2026-12-02 (decode performance pass, all-quant-type benchmark vs llama.cpp).

## Scope & evidence checked
- Toolchain: GNU Fortran 16.2.0 (MinGW-Builds, x86_64) → `-std=f2023`.
  `fpm` is **not installed** here; `build.ps1` runs the same compile as the fpm
  command documented in `fpm.toml`.
- GPU: NVIDIA RTX 4050 Laptop (6 GB), driver 621.47; CUDA 12.9 + MSVC 2022 only
  needed to *regenerate* the embedded PTX (`build.ps1 -Ptx`).
- gfortran on Windows has no offload targets (`OFFLOAD_TARGET_NAMES` absent), so
  `!$omp target` / GPU `do concurrent` are not available → CUDA driver backend.

## Module map (dependency order, no cycles)

```mermaid
graph LR
  types[fortinfer_types]
  os[fortinfer_os<br/>UTF-8 argv]
  math[fortinfer_math<br/>pure kernels + OpenMP matvec driver]
  loader[fortinfer_loader<br/>GGUF parser]
  tok[fortinfer_tokenizer]
  ptx[fortinfer_cuda_ptx<br/>GENERATED PTX text]
  cuda[fortinfer_cuda<br/>CUDA driver API, runtime-loaded]
  tr[fortinfer_transformer]
  smp[fortinfer_sampler]
  capi[fortinfer_capi<br/>engine_t + bind C]
  main[app/main.f90]
  types --> math --> loader --> tok
  types --> cuda
  ptx --> cuda
  math --> tr
  cuda --> tr
  tr --> capi
  tok --> capi
  smp --> capi
  capi --> main
  os --> main
```

| File | Responsibility |
|---|---|
| `fortinfer_types` | Kinds, GGML type ids, config, `qmatrix_t`, weights, run state (host KV cache only for CPU layers) |
| `fortinfer_math` | `pure` kernels; fused `do concurrent` mat-vecs (F32, Q8_0, Q4_0/Q4_1 via `matvec_q4x`, Q5_0/Q5_1 via `matvec_q5x`, Q4_K, Q5_K, Q6_K, generic `qrow_dot` for the rest); `matvec` driver splits rows across OpenMP threads; `matvec_part` + `team_range` + `team_barrier` let a persistent thread team share one region |
| `fortinfer_loader` | GGUF v2/v3 metadata + tensors via stream I/O |
| `fortinfer_tokenizer` | SPM + byte-level BPE; pre-tokenizer chosen from `tokenizer.ggml.pre` (`pre_style`): Llama-3/Qwen2, GPT-2, StarCoder digit split, Falcon (full Unicode 15 `\p{L}`/`\p{N}`/`\p{P}` tables, binary search); user-defined tokens always split first (control tokens only with special parsing), as in llama.cpp; chat template family from `tokenizer.chat_template` |
| `fortinfer_cuda.F90` | Loads `nvcuda.dll`/`libcuda.so.1` at run time, JITs embedded PTX, uploads layers, launches kernels |
| `gpu/kernels.cu` → `fortinfer_cuda_ptx.f90` | GPU kernels (source) → two PTX images (`compute_61`: dp4a; `compute_80`: + tensor cores) embedded as heap-allocated Fortran strings by `tools/embed_ptx.f90` (≈40 long continued literals each; compiles in <1 s at `-O0`). The backend reads the compute capability (`cuDeviceGetAttribute` 75/76) and JITs the sm_80 image on major ≥ 8 |
| `fortinfer_transformer` | `forward` (one token) and `forward_batch` (prompt chunk of `--batch` tokens, mat-mul instead of mat-vec): CPU layers `1..k`, GPU layers `k+1..L`, output head on GPU when fully offloaded |
| `fortinfer_capi` | `engine_t`; C ABI `fortinfer_create(path, max_seq, n_gpu_layers)` / `generate` / `destroy` |
| `fortinfer_os.F90` | Windows: UTF-16 command line → UTF-8 (Thai/CJK prompts) |

## Key design decisions
1. **Weights stay quantized** (`qmatrix_t` holds raw GGML blocks) on CPU and GPU.
2. **Column-major GGML mapping:** GGML `ne[0]` is contiguous → Fortran `W(in, out)`;
   each output is a contiguous row dot product.
3. **CPU parallelism:** kernels are `pure` `do concurrent (j=…) local(…) shared(…)`.
   GCC's auto-parallelizer could not prove multi-loop K-quant bodies independent
   (verified with `-fdump-tree-parloops2-details`), and gfortran forbids OpenMP
   directives on `DO CONCURRENT`, so `matvec` opens one `!$omp parallel` region and
   gives each thread a row slice that it runs through the `do concurrent` kernel.
4. **GPU offload like llama.cpp `-ngl`:** the *last* N layers go to VRAM (host copies
   freed); with all layers the output head goes too. Layer count is capped to free
   VRAM automatically. K/V are written straight into the device cache slot.
5. **No link-time CUDA dependency:** driver entry points are resolved into Fortran
   procedure pointers; without a driver the engine reports it and stays on CPU.
6. **GPU prefill dispatch: tensor cores → dp4a → FP32.** Activations are quantized
   to int8 per 32 values (`fi_quantize_q8`, scale + sum). The tensor-core kernels
   (`fi_tc_q4k/q5k/q6k/q8_0`, one template `tc_generic<KIND>`) use
   `mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32`: a 128-thread block computes
   64 weight rows × 32 tokens; each 256-input super-block of W is decoded once into
   shared int8 with per-16 scales and per-32 mins (row stride 68 ints to avoid bank
   conflicts), and the s32 accumulators are rescaled per 16/32 inputs. `--no-tc`
   forces dp4a, `--no-mmq` forces FP32.
7. **Linear RoPE scaling** (`<arch>.rope.scaling.type = linear`, or legacy
   `rope.scale_linear`): `pos/f` is folded into the per-frequency divisors
   (`rope_freqs × f`) at load, so the CPU and GPU RoPE kernels are unchanged.
8. **CPU decode in one persistent thread team.** Measured with a micro-benchmark
   on Windows libgomp (16 threads): an empty `!$omp parallel` region costs about
   80 µs and an `!$omp barrier` about 95 µs. A 28-layer decode step opened ~200
   regions, so for a 0.6B model the fork/join cost was a large part of each
   token. `forward` (CPU layers) now opens one region per token, gives each
   thread a row slice through `matvec_part`, and synchronises with
   `team_barrier` (a spin barrier); small serial steps run on thread 0. It uses
   3/4 of the OpenMP threads: with every SMT sibling spinning in the barrier,
   decode was ~30 % slower (Qwen3-0.6B Q8_0: 16 threads 44, 12 threads 62 tok/s).
9. **CUDA graphs for decode.** One token on a fully offloaded model is ~570
   kernel launches; launch overhead dominated small models. `gpu_decode`
   captures the token on a non-default blocking stream
   (`cuStreamBeginCapture_v2`, relaxed mode), updates the existing executable with
   `cuGraphExecUpdate_v2` (falls back to re-instantiating when the topology
   changes, e.g. a different attention chunk count), and runs it with one
   `cuGraphLaunch`. `--no-graph` launches the kernels directly; output is
   identical.
10. **Adaptive decode attention chunk.** With one token and a short context,
    256-position chunks gave too few blocks to fill the GPU. Decode halves the
    chunk (256 → 32) until there are at least 64 blocks; the scratch buffer is
    sized for the smallest chunk (≥ 8 token slots).

## Every quant type: FortInfer vs llama.cpp (2026-12-02)
Qwen3-0.6B quantized to each type with `llama-quantize`; 252-token prompt,
64 greedy tokens, `-c 1024`. FortInfer: CPU = `-ngl 0`, GPU = `-ngl -1`.
llama.cpp: `llama-bench -p 252 -n 64` (CUDA build, same machine; its CPU row
is `-ngl 0 -t 16`, decode only, because its prefill still runs on the GPU in
that build). "Before" = this tree before the decode work (persistent team,
CUDA graphs, new mat-vec kernels, adaptive attention chunk).

| Type | FI CPU prompt | FI CPU decode (before) | llama.cpp CPU decode | FI GPU prompt | llama.cpp GPU prompt | FI GPU decode (before) | llama.cpp GPU decode |
|---|---|---|---|---|---|---|---|
| F16 | 212 | 33.1 (21.7) | 39.0 | 645 | 11865 | 118 (58) | 130 |
| Q2_K | 227 | 36.6 (23.9) | 119 | 624 | 13030 | 226 (69) | 312 |
| Q3_K_M | 249 | 38.0 (27.4) | 105 | 918 | 14944 | 206 (82) | 273 |
| Q4_0 | 239 | 45.5 (22.2) | 76.4 | 4059 | 15347 | 251 (142) | 313 |
| Q4_1 | 248 | 45.4 (21.8) | 77.2 | 3098 | 15360 | 241 (141) | 307 |
| Q4_K_M | 238 | 51.7 (32.6) | 78.1 | 3770 | 16060 | 211 (138) | 285 |
| Q5_0 | 181 | 32.1 (11.6) | 68.9 | 3793 | 15550 | 222 (133) | 280 |
| Q5_1 | 170 | 31.7 (13.0) | 42.2 | 3096 | 14584 | 219 (135) | 277 |
| Q5_K_M | 208 | 38.8 (26.8) | 74.7 | 3552 | 15441 | 204 (132) | 262 |
| Q6_K | 176 | 34.6 (26.1) | 72.0 | 4178 | 15078 | 187 (127) | 249 |
| Q8_0 | 218 | 57.4 | 44.9 | 3355 | — | 180 | — |

All numbers tok/s. Greedy output is byte-identical between CPU and GPU for
every type except Q4_1, where the int8 prefill (activations quantized per 32
values) changes the text; `--no-mmq --kv-f32` matches the CPU there too.

Reading the table:
- GPU decode is now 70–90 % of llama.cpp (was 40–55 %). *Inferred, not
  profiled:* the gap is likely the number of small kernels per layer
  (separate norm, RoPE, bias and add kernels where llama.cpp fuses them).
- GPU prefill is 4–5× behind llama.cpp, and 15–20× for F16/Q2_K/Q3_K, which
  still use the FP32 mat-mul (finding 1).
- CPU decode is ahead of llama.cpp for Q8_0 and close for F16/Q5_1. It is
  2–3× behind for Q2_K/Q3_K, which take the generic dequantize-then-dot path
  (`matvec_q`), and ~1.6× behind for the other 4/5-bit types. *Inferred:* the
  CPU kernels keep activations in FP32, while llama.cpp quantizes them to
  int8 and uses integer SIMD dot products.

## Verified results (Typhoon 2.5 4B Q4_K_M, qwen3 arch, greedy)
| Backend | Prompt tok/s | Decode tok/s | Output |
|---|---|---|---|
| CPU 1 thread (first version) | 0.96 | 0.67 | reference |
| CPU OpenMP, 16 threads | 8.2 | 7.7 | identical |
| GPU `-ngl 18` (half) | 16.1 | 12.9 | identical |
| GPU `-ngl -1` (all + head) | 53 | 46 | identical (60-token greedy run, byte-for-byte) |

Batched prefill (`--batch 64`, default) on a 460-token prompt, output identical to `--batch 1`:

| Backend | `--batch 1` prompt tok/s | `--batch 64` prompt tok/s |
|---|---|---|
| CPU OpenMP, 16 threads | 8.7 | 33.9 (3.9×) |
| GPU `-ngl -1` (generic `fi_matmul`) | 42.8 | 62.4 (1.5×) |
| GPU `-ngl -1` (`fi_matmul_q4k` / `fi_matmul_q6k`, FP32, `--no-mmq`) | 45.8 | 154 (3.4×) |
| GPU `-ngl -1` (`fi_mmq_q4k` / `fi_mmq_q6k`, int8 `dp4a`, `--no-tc`) | 45.8 | 301–310 (6.6×) |
| GPU `-ngl -1` (`fi_tc_q4k` / `fi_tc_q6k`, int8 tensor cores, default on sm_80+) | — | 546 (11.9×) |

Prefill mode comparison (460-token prompt, `-c 1024 -t 0 --chat -ngl -1`, greedy
output identical in all three modes):

| Model | tensor cores | `--no-tc` (dp4a) | `--no-mmq` (FP32) | Decode |
|---|---|---|---|---|
| Typhoon 2.5 4B Q4_K_M | 545.9 tok/s | 309.7 | 158.7 | ~38–39 tok/s |
| Qwen3-0.6B Q8_0 | 2016.6 tok/s | 1260.3 | 497.9 | ~98–103 tok/s |

Decode on the laptop GPU varies between sessions (46 / 126 tok/s in earlier runs
below), so treat decode numbers as ±20 %.

The dp4a path quantizes activations to int8 per 32 values (scale + sum, like
llama.cpp's q8_1), so it is not bit-identical to FP32: the English greedy runs
match, while a Thai poem moved one word across a line break.

Qwen3-0.6B Q8_0 (`D:/FortInfer/Qwen3-0.6B-Q8_0.gguf`), CPU and GPU greedy output identical:

| Backend | Prompt 460 tok | Decode |
|---|---|---|
| CPU | 107 tok/s | 32 tok/s |
| GPU, generic Q8_0 kernels | 490 tok/s | 71 tok/s |
| GPU, `fi_matvec_q8_0` + `fi_mmq_q8_0` (dp4a) | 1149 tok/s | 126 tok/s |

Long context (1792-token prompt, `-c 4096`): CPU and GPU (`--no-mmq`) greedy
output identical with the warp-per-position attention kernel; GPU prompt 348 tok/s.

Unit tests (`build.ps1 -Test`, also under `-fcheck=all`): CPU kernels, hand-built
Q2_K/Q3_K blocks, RoPE `freq_factors` and linear scaling, and GPU-vs-CPU checks
(12 weight types × mat-vec / dp4a mat-mul / FP32 mat-mul / tensor-core mat-mul
(the last on sm_80+) × n_in 512 and 2304).

Tokenizer: 602/602 reference tokenizations from llama.cpp's `ggml-vocab-*.gguf.inp/.out`
match across 13 vocabularies (qwen2, qwen35, llama-spm, llama-bpe, deepseek-llm,
deepseek-coder, phi-3, falcon, gpt-2, command-r, mpt, refact, starcoder).

## Findings / known limitations
| # | Finding | Severity | Direction (*proposed*) |
|---|---|---|---|
| 1 | GPU prefill: tensor-core int8 mat-mul covers Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K (dp4a fallback: Q8_0 and K-quants only). F16, BF16, Q2_K and Q3_K use the FP32 mat-mul, 4–6× slower than the int8 types. A Q2_K/Q3_K branch of `tc_generic` (`fi_tc_q2k`/`fi_tc_q3k`) is in `gpu/kernels.cu` but not yet in the embedded PTX nor dispatched from `fortinfer_cuda.F90` | Medium | Rebuild PTX (`-Ptx`), add `k_tc_q2k/q3k` handles and the `g_matmul` dispatch, extend the tensor-core unit test; an f16 `mma` path for F16/BF16 |
| 10 | CPU: Q2_K, Q3_K, F16, BF16 have no fused mat-vec; CPU activations stay FP32 (no int8 dot), so 4/5-bit decode is ~1.6× behind llama.cpp | Low | Fused Q2_K/Q3_K kernels first (largest gap, 2–3×) |
| 2 | Tensor-core attention covers prefill with head_dim 64/128 and the fp16 cache; other head sizes and `--kv-f32` use FP32 tiles (about 5× slower at 15k). Decode attention is bounded by reading the fp16 KV cache (45 tok/s at 15k) | Low | `mma` kernels for other head dims; KV quantization (q8) if long-context decode matters |
| 3 | `rope_freqs` divisors and linear scaling are applied, but no Llama-3 / linear-scaled model was available to test end-to-end; YaRN / LongRoPE are not implemented | Medium | Verify with a Llama-3.2 GGUF; add YaRN if needed |
| 4 | Chat templates are detected by marker strings, not by executing the Jinja template. The Windows console input path (`ReadConsoleW`) was only built; the piped-stdin path was tested | Low | Try `-i` by typing Thai in a console |
| 9 | BERT (WPM) and Gemma-4 tokenizer models are rejected | Low | Only needed with matching architectures |
| 5 | IQ* quantization types are rejected at load | Low | Add grid tables + dequant if needed |
| 6 | Only llama / qwen2 / qwen3 architectures | Low | Gemma/Phi need different norms/activations |
| 7 | One CUDA context per process; a C handle is not thread-safe | Low | Documented in `fortinfer_capi` |
| 8 | The GPU backend needs `-D_WIN32` on Windows (gfortran defines no Windows macro) | Low | Set in `build.ps1` and the `fpm.toml` notes |

Resolved in this pass: batched prefill (CPU + GPU), Q8_0/Q5_K GPU kernels,
parallel GPU attention, full Unicode tables, `rope_freqs`, Q2_K/Q3_K (CPU + GPU),
chat-template detection (chatml / llama3 / llama2 / zephyr / gemma), PTX
embedding that compiles in under a second (was minutes and up to 3 GB RAM, and
the 1.2 MB function result overflowed the 1 MiB Windows stack).

Resolved in the following pass: int8 tensor-core MMQ (`mma.sync` m16n8k16) with
runtime PTX selection and `--no-tc` (prefill 1.8× over dp4a on Typhoon, 1.6× on
Qwen3-0.6B); GPT-2 / StarCoder / Falcon pre-tokenizers and always-split
user-defined tokens (13 vocabularies, 602/602); linear RoPE scaling; interactive
multi-turn chat (`-i`) with context shift (also for plain generation);
flash-decoding GPU attention and an fp16 GPU KV cache.

Resolved in the decode performance pass: persistent CPU thread team with a spin
barrier (decision 8); fused CPU mat-vecs for Q4_0/Q4_1/Q5_0/Q5_1/Q5_K;
GPU decode mat-vecs for F16/Q4_0/Q4_1/Q5_0/Q5_1/Q2_K/Q3_K; tensor-core prefill
for Q4_0/Q4_1/Q5_0/Q5_1; CUDA-graph decode (decision 9); adaptive decode
attention chunk (decision 10). GPU decode went from 58–142 to 118–251 tok/s
across the quant types on Qwen3-0.6B, CPU decode from 12–33 to 32–57 tok/s.

## GPU attention (split-K flash-decoding) and fp16 KV cache
Measured with Nsight Systems on Qwen3-0.6B, 7.5k-token prompt. The old kernel
(one block per head walking every position, plus a `max_seq` score row) took
91.6 % of GPU time. Prefill cost 10.9 ms per layer per 64-token chunk because
every query token re-read all of K/V. Decode slowed from 156 to 39 tok/s at
2.5k context.

- `fi_attn_part` (decode): grid (chunks of 256 positions, heads / gb, 1). Each
  block computes up to 8 GQA heads that share a KV head (each K/V row is read
  once) and writes a partial (max, sum, unnormalised acc).
- `fi_attn_part_tile` (prefill, ntok > 1): 32 query rows (tokens × GQA heads) per
  block. Tiles of K/V are loaded into shared memory (K padded to hd + 1 against
  bank conflicts), with an online softmax across the tiles. It writes the same
  partial format.
- `fi_attn_combine`: rescales and merges each row's chunk partials. The scratch
  buffer is `(hd + 2) × ceil(max_seq / 256)` floats per head and token, no
  longer `max_seq`.
- fp16 KV (default): new K/V rows are computed in fp32 staging (bias, q/k norm,
  RoPE), then `fi_store_h` writes them to the cache. The attention kernels are
  templates over the element type. Context shift uses `fi_rope_h` in place and
  copies 2-byte rows. `--kv-f32` keeps the old fp32 cache.

Results (output unchanged: with `--kv-f32 --no-mmq` the GPU output equals the CPU
for Qwen3 and Typhoon on a 2.5k prompt; with fp16 KV Qwen3 also matched here):

| Qwen3-0.6B, `-ngl -1` | Prompt tok/s | Decode tok/s | VRAM |
|---|---|---|---|
| 2.5k, old kernel, fp32 KV | 596 | 39 | 1.48 GiB |
| 2.5k, flash-decoding + tiles, fp16 KV | 1186 | 107 | 1.04 GiB |
| 7.5k, old kernel | 191 | 57 | 2.36 GiB |
| 7.5k, new | 498 | 68 | 1.49 GiB |
| 15k (`-c 16384`), old | 193 (VRAM paging) | 23 | 4.16 GiB |
| 15k, new | 251 | 41 | 2.38 GiB |

Typhoon 2.5 4B at 2.5k context: 303 / 33 tok/s. Decode at long context is
bounded by reading the KV cache. Prefill is bounded by FP32 dot products from
shared memory (finding 2).

### Tensor-core flash attention (prefill) and the RoPE table
- `fi_fa_tc64` / `fi_fa_tc128` (`fa_tc<HD>`): 4 warps × 16 query rows (64/gb
  tokens × gb GQA heads) per block, per 256-position chunk. K/V tiles of 64
  positions are loaded into shared memory (rows padded to HD + 8 halves, so
  fragment loads are conflict-free).
  - S = Q Kᵀ uses `mma.sync.m16n8k16.f32.f16.f16.f32` (Q is pre-scaled to fp16
    registers).
  - Causal mask and online softmax: the row max is reduced over the 4 lanes of
    a quad.
  - O += P V reuses the C fragments of S directly as A fragments
    (FlashAttention-2).
  - It writes the same (m, l, acc) partials, so `fi_attn_combine` is shared
    with the other paths.
  - Used for prefill with an fp16 cache, `have_tc`, and head_dim 64/128.
    `--no-tc` turns it off.
- `fi_rope_table` builds cos/sin (in double, like the CPU) once per forward
  pass at the first GPU layer. Every layer's `fi_rope_cs` reads it. Before
  this, `fi_rope` (FP64 `pow`/`cos`/`sin` per layer) was 13 % of GPU time.
- Unit test `test_gpu_attention`: decode, tiled FP32, fp16 and tensor-core
  paths against CPU `attention_gqa` (head_dim 64/128, GQA 4, 1/37/64 tokens
  after 300 cached positions, so chunks cross the 256 boundary).

| Qwen3-0.6B prefill | FP32 tiles | + tensor-core FA | + RoPE table |
|---|---|---|---|
| 2.5k | 1186 tok/s | 2705 | 3303 |
| 7.5k | 498 | 2015 | 2252 |
| 15k | 251 | 1371 | 1472 |

Output: with `--kv-f32 --no-mmq` the GPU still equals the CPU. The default
(fp16 + tensor cores) gave the same text as `--kv-f32` for Qwen3 and Typhoon
on the 2.5k prompt. Nsight at 7.5k after the change: int8 mat-mul 33 %, FA 31 %,
decode attention 11 %.

## Multi-turn chat (`-i`)
`engine_t%n_past` records how many KV-cache positions the last `engine_generate`
filled. With `keep_cache=.true.` the next prompt is encoded without BOS and
prefilled from position `n_past`, so earlier turns are never recomputed. The
sampled stop token is not fed back, so `tokenizer_chat_next` starts each follow-up
with the template's end-of-turn marker (`<|im_end|>`, `<|eot_id|>`, `</s><s>`,
`<end_of_turn>`) before the new user turn and assistant header. If the turn does
not fit even after a context shift, `stats%ctx_full` is set and the CLI starts a
new conversation.

### Context shift
With `engine_t%n_keep >= 0` (set by `-i`; `--no-shift` turns it off), a full
cache is shifted instead of stopping, both before a new turn's prefill (dropping
at least what the turn needs, normally half of the history) and during decode
(dropping half of the positions after `n_keep`). `kv_shift`
(`fortinfer_transformer`) moves the CPU-layer cache rows down by `d` and
re-rotates the moved keys with `rope_apply(pos = -d)`. `gpu_kv_shift` does the
same on the device with `cuMemcpyDtoD` in chunks of `d` positions (so source and
destination never overlap) and the existing `fi_rope` kernel with `pos0 = -d`.
This is exact because RoPE is a rotation linear in the position:
`R(p - d) = R(-d) R(p)`, including `rope_freqs` and linear scaling.

`n_keep` covers BOS + the system block (token-count difference with and without
it), and is never below 4. With `n_keep = 0`, Qwen3-0.6B degenerated right after
the first shift ("19, 19, 19, …"). With 4 sink tokens kept, its output after
dropping 96 tokens matches the unshifted run token for token. This is the
attention-sink effect described in StreamingLLM.

Tested: unit tests (CPU and GPU against keys rotated directly to the new
positions); Qwen3 recalls a system-message fact after a 71-token shift; CPU and
GPU give identical output with a mid-decode shift; Typhoon recalls a fact from
turn 1 after an 89-token shift.
Verified: Qwen3-0.6B recalls facts from turn 1 in turn 2 (turn 2 prefills only its
23 new tokens), CPU and GPU give identical greedy output, and the debug build
(`-fcheck=all`) runs clean. Stdin is read as UTF-16 through `ReadConsoleW` on a
Windows console (Thai input), and with a plain `read` when piped.

## Open questions
- None blocking. AMD/Intel GPUs (Vulkan backend) were considered and not chosen.

## Safe next actions
1. `./build.ps1 -Test` — release build + unit tests.
2. `./build.ps1 -Ptx` after editing `gpu/kernels.cu` (needs nvcc + MSVC).
3. Finding 3 first when a Llama-3.x GGUF is available (`--info` shows `rope_freqs : T`).
4. Finding 1: finish the Q2_K/Q3_K tensor-core prefill already started in
   `gpu/kernels.cu`.
5. Re-measure Typhoon 4B and the long-context table with the current build;
   those numbers predate the decode performance pass.

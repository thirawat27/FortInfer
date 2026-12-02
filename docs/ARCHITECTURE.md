# FortInfer — Architecture Note (Scan Mode)

**Pass level:** Scan Mode. The workspace held no code (greenfield), so there was
no existing system to map. This note records the design as built so humans and
future agents can continue from it. Everything below is **implemented** unless
marked *proposed*.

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
| `fortinfer_math` | `pure` kernels; fused `do concurrent` mat-vecs (F32, Q8_0, Q4_K, Q6_K, generic); `matvec` driver splits rows across OpenMP threads |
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
(12 weight types × mat-vec / dp4a mat-mul / FP32 mat-mul × n_in 512 and 2304,
plus tensor-core mat-mul for Q4_K/Q5_K/Q6_K/Q8_0 when the GPU is sm_80+).

Tokenizer: 602/602 reference tokenizations from llama.cpp's `ggml-vocab-*.gguf.inp/.out`
match across 13 vocabularies (qwen2, qwen35, llama-spm, llama-bpe, deepseek-llm,
deepseek-coder, phi-3, falcon, gpt-2, command-r, mpt, refact, starcoder).

## Findings / known limitations
| # | Finding | Severity | Direction (*proposed*) |
|---|---|---|---|
| 1 | Tensor-core / dp4a mat-mul covers Q8_0, Q4_K, Q5_K, Q6_K only; Q4_0/Q4_1/Q5_0/Q5_1/Q2_K/Q3_K and F16/BF16 use the generic per-element kernels. Decode mat-vec does not use tensor cores (memory-bound) | Low | Specialised kernels for the remaining types if models need them |
| 2 | GPU attention keeps the full score row in a `max_seq` scratch buffer (no flash-attention / online softmax) | Low | Online-softmax tiles when contexts grow past ~16k |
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
multi-turn chat (`-i`) with context shift.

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

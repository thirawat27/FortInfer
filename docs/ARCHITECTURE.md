# FortInfer — Architecture Note (Scan Mode)

**Pass level:** Scan Mode. The project started greenfield; this note records
the design as built so humans and future agents can continue from it.
Everything below is **implemented** unless marked *proposed*. Last updated
2026-12-02 (decode performance pass, all-quant-type benchmark vs llama.cpp).

## Scope & evidence checked
- Toolchain: GNU Fortran 16.2.0 (MinGW-Builds, x86_64) → `-std=f2023`.
  **Minimum is gfortran 15**: `do concurrent` locality specifiers
  (`local` / `shared` / `default(none)`) are a syntax error in gfortran 14.
  `fpm` is **not installed** here; `build.ps1` (Windows), `Makefile`
  (Linux/macOS) and `CMakeLists.txt` (any) run the same compile as the fpm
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
  lora[fortinfer_lora<br/>adapter + seeded noise]
  ft[fortinfer_finetune<br/>forward-only SPSA]
  main[app/main.f90]
  types --> math --> loader --> tok
  types --> cuda
  ptx --> cuda
  math --> tr
  math --> lora --> tr
  cuda --> tr
  tr --> capi
  tok --> capi
  smp --> capi
  capi --> ft --> main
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
| `fortinfer_lora` | LoRA adapter on q/v (`theta` = Aq, Bq, Av, Bv of every layer, flat), CPU apply (`lora_add`), counter-based Gaussian `lora_noise(seed, i)`, replay-log save/load |
| `fortinfer_finetune` | Forward-only fine-tuning: data file → token examples, SPSA loop (2 forward passes per example per step), checkpoint/rollback by log prefix, GPU sync of the adapter (`gpu_lora_set`) and GPU loss (`gpu_seq_nll`, kernel `fi_nll`) |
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
11. **Fewer launches per GPU layer (as llama.cpp fuses).** `fi_qkv_post` does
    QK-norm + RoPE + the fp16 K/V cache stores in one launch (was up to six), and
    `fi_add_rmsnorm` does residual add (+ Gemma post-norm) + the next RMSNorm
    (the FFN norm, or the next layer's attention norm). Same arithmetic in the
    same order: output is byte-identical. Per layer: 20 → 13 launches.
12. **Decode attention, "vec" style.** `fi_attn_dec` (head_dim 64/128/256): each
    lane owns head_dim/32 dims loaded as one vector, each of 4 warps runs its own
    online softmax over every 4th position, and the warps merge once. Replaces
    the per-position block reductions of `fi_attn_part` (still used for other
    head sizes).
13. **Partial 256-steps in the int8 tensor-core mat-mul.** For the 32-weight
    block types (Q8_0, Q4_0–Q5_1) `tc_generic` zero-fills missing blocks of the
    last 256-input step, so any `n_in % 32 == 0` runs on tensor cores. Gemma 3
    270M (`dim` 640) had fallen back to the FP32 mat-mul for q/k/v/gate/up.
    One int8 quantization of X is shared by q/k/v and by gate/up.
14. **CPU prefill as a GEMM micro-kernel.** `matmul_q_rows` dequantizes 4 rows
    per 256-weight block and runs a 4-row × 4-token register block (16 FMAs per
    8 loads). The old row-at-a-time loop re-read the whole X tile from L2 for
    every row. The per-token glue in `forward_batch` (norms, RoPE, cache
    stores, SwiGLU, residuals) runs under OpenMP.
15. **GPU kernel profiler.** `FORTINFER_PROFILE=1` disables CUDA graphs and
    records a CUDA event before and after every launch; per-kernel GPU time is
    printed after the prompt and after generation (includes ~7 µs of WDDM launch
    overhead per kernel on Windows).

16. **CPU decode with int8 activations.** Like llama.cpp's q8_0/q8_1 path, the
    CPU mat-vecs quantize x to int8 per 32 values (scale dx, block sum sx) and
    multiply integers. Each (sub-)block is one int32 reduction loop, which
    gfortran 16 vectorizes with `-march=native`, scaled once by the block's
    FP32 factor. Offsets and mins (Q4_0's −8, Q4_1/K-quant mins) use sx.
    - Kernels exist and are unit-tested for all ten quantized types.
    - They are used only where they measured faster than the FP32 kernels on
      Zen 4: Q4_0, Q4_1, Q8_0, Q2_K (`use_int8`).
    - Q5_0/Q5_1 and Q3_K–Q6_K were 5–30 % slower per mat-vec, so they stay
      on FP32. Closing that needs llama.cpp's per-256 activation scale
      (q8_K) or hand-written intrinsics.
    - A first version kept an FP32 accumulator per lane (`av(16)`). It ran
      3–4× slower than FP32 in the engine: the array stayed in memory.
    - `--no-mmq` turns the int8 path off.
17. **Forward-only fine-tuning (docs/FINETUNE.md).** LoRA on q and v, trained
    by SPSA (MeZO) on the quantized model: two forward passes per step, no
    activations kept, no optimizer state, no dequantized weights. The LoRA
    term is added after the q/v projections in both backends (CPU
    `lora_add`, GPU `g_lora` = two FP32 mat-muls + add), so training and
    generation share one code path. With full offload the loss is computed on
    the GPU (`fi_nll`: log-sum-exp per column), one float per token to the host.
18. **Adapters as replay logs.** The direction z of step k is regenerated from
    its seed (`lora_noise(seed, i)`: 32-bit hash with multipliers < 2^31 so
    the int64 arithmetic never overflows, then Box-Muller), so an adapter is
    the init seed plus one (seed, coefficient) line per step. Consequences:
    checkpoints and rollback are prefixes of the log (the trainer rolls back
    and halves lr when the loss climbs, and keeps the best prefix); momentum
    still yields a seed log (coefficients in closed form); only B is trained
    by default, because with B = 0 the A directions carry no gradient.
19. **Mixture of experts (olmoe, qwen3moe, qwen2moe, Mixtral).** The stacked
    GGUF expert tensors `ffn_{gate,up,down}_exps` [n_in, n_out, n_expert]
    load as one `qmatrix_t` of n_out × n_expert rows, so expert e is rows
    (e−1)·n_out+1 .. e·n_out, i.e. a byte offset into the quantized data; no
    weight is copied or dequantized. Routing follows llama.cpp's
    `build_moe_ffn` with softmax gating: softmax over all experts, top-k
    (`topk_desc`, ties to the lower index), weights = the selected
    probabilities, renormalised to sum 1 for qwen3moe and Mixtral
    (`norm_w`, = softmax over the top-k logits) and not for qwen2moe / olmoe;
    `<arch>.expert_weights_norm` overrides. qwen2moe adds the shared expert
    times sigmoid(`ffn_gate_inp_shexp` · x). OLMoE's q/k RMSNorm spans the
    whole q / k vector (`qk_norm_full`), not each head.
    - **CPU decode:** inside the persistent team, the gate/up rows of the k
      selected experts (plus the shared one) form one list split across the
      threads (`matvec_range` on the expert's row range); each thread then
      owns a slice of the output rows for every expert's down projection and
      sums them in slot order. Three barriers per MoE block.
    - **CPU prefill:** a counting sort groups the n·k (token, slot) pairs by
      expert, the routed columns are gathered into one tile per expert, and
      the work items are (expert, 64-row tile) pairs in one dynamically
      scheduled loop, so each active expert's weights are read once per
      chunk and a layer opens a few parallel regions, not 3 per expert.
    - **GPU:** the router logits (and the shared-expert gate) are copied to
      the host, which routes and sorts the pairs and uploads token indices
      and weights. Per active expert, `fi_moe_gather` packs its tokens,
      `g_matmul` runs on a `gpu_mat_t` view at the expert's offset (mat-vec,
      dp4a or int8 tensor cores as for dense weights) and `fi_moe_scatter`
      adds w × output back. The host round trip per layer means MoE decode
      does not use CUDA graphs. `-ngl` sizes layers including the expert
      tensors, so a model larger than VRAM keeps its first layers on the CPU.
    - **Verified by** `test_math`: `topk_desc` / `moe_route` (both
      normalisations), `moe_ffn_team` and `moe_ffn_batch` against a naive
      per-expert reference built from separate slices (Q4_K / Q6_K experts,
      with and without a shared expert), and a synthetic 2-layer MoE model
      (full q/k norm, shared expert) whose prefill + decode logits on the GPU
      match the CPU: FP32 kernels within 2e-3, int8 kernels within 6e-2 of
      max |logit| (measured 2-3 %), and with one layer on each side. **Not
      yet verified:** a real MoE GGUF (text quality, tok/s, llama.cpp parity).

## Every quant type: FortInfer vs llama.cpp (2026-12-03, afternoon round)
Full tables, raw runs, method and reproduction steps: [BENCHMARKS.md](BENCHMARKS.md).
Qwen3-0.6B in 11 quant types plus Gemma 3 270M Q8_0, 252-token prompt, 64
greedy tokens, same laptop, both engines run back to back:

| | FortInfer / llama.cpp |
|---|---|
| GPU decode | 91 % mean, 76–96 % (F16 130 %, llama.cpp F16 run abnormally slow) |
| GPU prefill | 67 % mean, 46–80 % (Gemma 3 13 % → 80 %, decision 13) |
| CPU decode | 52 % mean, 30–100 % (finding 10) |
| CPU prefill | 83 % mean, 35–142 % (decision 14) |

The morning round, before decisions 11–15, had means of 79 / 56 / 47 / 47 %.
Greedy output is unchanged by decisions 11–15 and byte-identical between CPU
and GPU for every model except Q4_1 (int8 prefill rounding on a near-tie;
`--no-mmq --kv-f32` matches the CPU).

## Verified results (Typhoon 2.5 4B Q4_K_M, qwen3 arch, greedy)
| Backend | Prompt tok/s | Decode tok/s | Output |
|---|---|---|---|
| CPU 1 thread (first version) | 0.96 | 0.67 | reference |
| CPU OpenMP, 16 threads | 8.2 | 7.7 | identical |
| GPU `-ngl 18` (half) | 16.1 | 12.9 | identical |
| GPU `-ngl -1` (all + head) | 53 | 46 | identical (60-token greedy run, byte-for-byte) |

Batched prefill (`--batch 64`, the default at the time; now 512) on a 460-token prompt, output identical to `--batch 1`:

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
(the last on sm_80+) × n_in 512, 2304 and 640).

Tokenizer: 602/602 reference tokenizations from llama.cpp's `ggml-vocab-*.gguf.inp/.out`
match across 13 vocabularies (qwen2, qwen35, llama-spm, llama-bpe, deepseek-llm,
deepseek-coder, phi-3, falcon, gpt-2, command-r, mpt, refact, starcoder).

## Findings / known limitations
| # | Finding | Severity | Direction (*proposed*) |
|---|---|---|---|
| 1 | GPU prefill is 46–80 % of llama.cpp. Tensor-core int8 MMQ covers all 10 quant types and any n_in % 32 = 0 (dp4a fallback on pre-Ampere: Q8_0 and Q4_K–Q6_K only); F16/BF16 use the f16/bf16 tensor-core mat-mul. One fixed 64×64 tile at 2 blocks/SM (170–236 registers); Q4_1/Q5_1 (min term) are weakest at ~46 %. A 128-row tile was tried and was slower | Medium | Shape-dependent tile sizes / stream-K as in llama.cpp MMQ (inferred, not profiled) |
| 10 | CPU: activations stay FP32 (no int8 SIMD dot), so CPU decode is 0.30–1.0× llama.cpp (K-quants and Q4_0/Q5_x 30–52 %). Every quant type has a fused mat-vec; Q3_K is branch-free. A 16-lane vector-accumulator rewrite halved Q4_0/Q4_1 decode in the threaded path and a Q2_K bsum rewrite was 0.87–0.95×; both reverted | Medium | int8 activations + integer dot (a first attempt with gfortran was slower than FP32: no VNNI dot product) |
| 2 | Tensor-core attention covers prefill with head_dim 64/128/256 and the fp16 cache; other head sizes and `--kv-f32` use FP32 tiles (about 5× slower at 15k). Decode attention is bounded by reading the fp16 KV cache (45 tok/s at 15k) | Medium | `mma` kernels for other head dims; KV quantization (q8) if long-context decode matters |
| 3 | `rope_freqs` divisors and linear scaling are applied, but no Llama-3 / linear-scaled model was available to test end-to-end; YaRN / LongRoPE are not implemented | Medium | Verify with a Llama-3.2 GGUF; add YaRN if needed |
| 4 | Chat templates are detected by marker strings, not by executing the Jinja template. The Windows console input path (`ReadConsoleW`) was only built; the piped-stdin path was tested | Low | Try `-i` by typing Thai in a console |
| 9 | BERT (WPM) and Gemma-4 tokenizer models are rejected | Low | Only needed with matching architectures |
| 5 | IQ* quantization types are rejected at load | Low | Add grid tables + dequant if needed |
| 6 | Architectures: llama (+ Mixtral MoE), qwen2, qwen3, qwen2moe, qwen3moe, olmoe, gemma, gemma2, gemma3. No MoE GGUF was run end-to-end yet (decision 19: unit tests and a synthetic model only), and sigmoid / grouped expert routing (DeepSeek, Llama 4) is rejected. Only gemma3 was run end-to-end (gemma-3-270m-it); gemma and gemma2 share the code paths but no model was tested. Gemma 2/3 27B use a different attention scale (`1/sqrt(dim/n_heads)`), not implemented. Phi-3 (fused `attn_qkv`), Granite (scalar multipliers) and per-layer `sliding_window_pattern` arrays are rejected | Low | Test gemma2-2b; add Phi-3 / Granite when a model is available |
| 7 | One CUDA context per process; a C handle is not thread-safe | Low | Documented in `fortinfer_capi` |
| 8 | The GPU backend needs `-D_WIN32` on Windows (gfortran defines no Windows macro) | Low | Set in `build.ps1`, `CMakeLists.txt` (`if(WIN32)`) and the `fpm.toml` notes |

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
for Q4_0/Q4_1/Q5_0/Q5_1/Q2_K/Q3_K (Q2_K 624 → 3792, Q3_K 918 → 4239 tok/s);
CUDA-graph decode (decision 9); adaptive decode
attention chunk (decision 10). GPU decode went from 58–142 to 121–248 tok/s
across the quant types on Qwen3-0.6B, CPU decode from 12–33 to 30–62 tok/s
(details in [BENCHMARKS.md](BENCHMARKS.md)).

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

## Gemma family (gemma, gemma2, gemma3)
Same decoder as Llama/Qwen with these switches in `model_config_t`, set by the
loader from the GGUF (following llama.cpp's graphs; the converter already
stores RMSNorm weights as `1 + w`):

| | gemma | gemma2 | gemma3 |
|---|---|---|---|
| Embeddings × `sqrt(dim)`, GEGLU FFN (`gelu_tanh(gate) * up`), NeoX RoPE | ✓ | ✓ | ✓ |
| Post norms (`post_attention_norm`, `post_ffw_norm`) before each residual add | | ✓ | ✓ |
| Sliding window (`<arch>.attention.sliding_window`), layer `l` local when `(l-1) mod p < p-1` | | p = 2 | p = 6 |
| Local layers' RoPE base (`rope.freq_base_swa`, default 10000), no `rope_freqs` | | | ✓ |
| Soft-cap `c·tanh(x/c)`: attention scores / logits | | 50 / 30 | |
| q/k RMSNorm | | | ✓ |

The window is a mask, not a ring buffer: the KV cache keeps every position and
attention reads only the last `window` of them (CPU `attention_gqa(win=)`; GPU:
`win`/`cap` arguments on the split-K decode, FP32-tile and tensor-core
prefill kernels, which write an empty partial for chunks below the window).
The GPU builds a second RoPE cos/sin table for the local layers.

Verified 2026-12-02 on gemma-3-270m-it Q8_0 (head_dim 256, so GPU prefill
attention uses the FP32 tiles): CPU, GPU fp16 KV and GPU fp32 KV
(`--kv-f32 --no-mmq`) produce byte-identical greedy text on a 2652-token
prompt (15 of 18 layers windowed at 512), and the continuation equals
llama.cpp's (`llama-simple`, build aa75ff3). On six short prompts FortInfer
and llama.cpp share the first tokens and then part at near-ties in one case
in five (e.g. "woman" vs "soul"); Qwen3-0.6B Q8_0, already verified, parts from
llama.cpp on three of the same six prompts, so this is the usual numeric
difference (llama.cpp quantizes activations to q8 in its dot products,
FortInfer keeps them in FP32). Unit tests compare windowed and soft-capped GPU
attention (head_dim 64/128/256, all three kernels) with the CPU.

## Platforms, builds and distribution
Only two files are platform-specific, both keyed on `_WIN32` (passed with
`-D_WIN32` on Windows):

| File | Windows | Linux / macOS |
|---|---|---|
| `fortinfer_os.F90` | argv via `CommandLineToArgvW` (UTF-16 → UTF-8), console input via `ReadConsoleW`, `SetConsoleOutputCP(65001)` | `get_command_argument` / formatted `read` already give UTF-8 bytes |
| `fortinfer_cuda.F90` | `LoadLibraryA("nvcuda.dll")` + `GetProcAddress` | `dlopen("libcuda.so.1", RTLD_NOW)` + `dlsym`; on macOS the open fails and `gpu_init` reports "no NVIDIA driver", so everything stays on the CPU |

Linking: Windows is fully `-static`. On Linux/macOS only the compiler
runtimes are bundled (`-static-libgfortran -static-libgcc`, `libgomp.a` by
path): a fully static glibc binary cannot `dlopen` the NVIDIA driver.
Build outputs are per platform (`build/release` for `build.ps1`,
`build/<os>/release` for make, `build/cmake`) so a shared checkout (WSL on the
same drive) never mixes objects. `-march=native` is the local default;
release packages use `x86-64-v3` / `-mcpu=apple-m1`.

CI (`.github/workflows/ci.yml`): Windows (MinGW-Builds 16.2 gfortran, `build.ps1
-Test`), Linux (`gcc:15` container, Debian bookworm / glibc 2.36, make and
CMake + ctest) and macOS arm64 (Homebrew gcc, make). GPU tests skip on the
runners. A `v*` tag packages `fortinfer-windows-x86_64.zip`,
`fortinfer-setup-x86_64.exe` (Inno Setup, `installer/fortinfer.iss`: per-user
or admin install, adds the folder to PATH, uninstall removes it),
`fortinfer-linux-x86_64.tar.gz`, `fortinfer-macos-arm64.tar.gz` and
`SHA256SUMS.txt` into a GitHub Release. `install.sh` installs on Linux/macOS
from an unpacked tarball, a checkout (`--source`) or the latest release.

## Open questions
- None blocking. AMD/Intel GPUs (Vulkan backend) were considered and not chosen.

## Safe next actions
1. `./build.ps1 -Test` (Windows) / `make test` (Linux, macOS) — release build + unit tests.
2. `./build.ps1 -Ptx` after editing `gpu/kernels.cu` (needs nvcc + MSVC).
3. Finding 3 first when a Llama-3.x GGUF is available (`--info` shows `rope_freqs : T`).
4. Finding 10: an int8-activation CPU mat-vec that maps onto AVX-512 VNNI
   (`vpdpbusd`), likely as a small C/intrinsics kernel.
5. Re-measure Typhoon 4B and the long-context table with the current build;
   those numbers predate the decode performance pass.

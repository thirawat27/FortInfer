# FortInfer

An LLM inference engine written in **Fortran 2023**. You get one static binary with
no external dependencies. It runs GGUF models (llama, qwen2, qwen3) on the CPU with
OpenMP and can offload layers to an NVIDIA GPU through the CUDA driver API. The
CUDA driver is loaded at run time, so it is not needed when you link.

```
fortinfer -m Qwen3-0.6B-Q8_0.gguf -p "Explain why the sky is blue." --chat -ngl -1
```

## Features

- **Models:** `llama`, `qwen2` (QKV bias) and `qwen3` (q/k RMSNorm, decoupled head_dim)
  architectures. All use RMSNorm, RoPE (NORM and NEOX; Llama-3.1 `rope_freqs`;
  linear `rope.scaling`), GQA with a KV cache, and SwiGLU. Embeddings can be
  tied or separate.
- **Weights:** stay quantized in their GGML block form. Supported types are F32,
  F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K.
  IQ* types are not supported.
- **Tokenizers:**
  - SentencePiece (llama/SPM).
  - Byte-level BPE, using Unicode `\p{L}`, `\p{N}` and `\p{P}` tables generated
    from Unicode 15. Pre-tokenizers: Llama-3 / Qwen2 / DeepSeek, plain GPT-2
    (gpt-2, mpt, olmo), StarCoder-style digit split (starcoder, refact,
    command-r, smollm) and Falcon.
  - All match the llama.cpp reference tokenizations: 602 of 602 across 13
    vocabularies (qwen2, qwen35, llama-spm, llama-bpe, deepseek-llm,
    deepseek-coder, phi-3, falcon, gpt-2, command-r, mpt, refact, starcoder).
    BERT (WPM) and Gemma-4 vocabularies are rejected with a clear error.
- **Chat templates:** detected from `tokenizer.chat_template`. Supported formats are
  ChatML (Qwen), Llama-3, Llama-2/Mistral `[INST]`, Zephyr (TinyLlama) and Gemma.
  Interactive multi-turn mode (`-i`) keeps earlier turns in the KV cache. When
  the context (`-c`) is full it shifts like llama.cpp: it keeps the system
  message (at least 4 tokens), drops the oldest half of the rest, and re-rotates
  the cached keys, so the chat continues without recomputation. Plain
  generation shifts too: it keeps the prompt if it fits in a quarter of `-c`.
- **CPU:** `pure`/`elemental` kernels with `do concurrent`. Mat-vec and mat-mul
  rows are split across OpenMP threads. Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K,
  Q5_K and Q6_K have fused kernels (dequantize and dot in one pass); F16, BF16,
  Q2_K and Q3_K dequantize a row, then take the dot product. Each decoded
  token runs all CPU layers inside one OpenMP region with a spin barrier,
  because on Windows libgomp each `!$omp parallel` costs about 80 µs and each
  `!$omp barrier` about 95 µs.
- **GPU (NVIDIA, `-ngl`):** works like llama.cpp. It offloads the last N layers,
  or every layer plus the output head with `-ngl -1`, and caps the layer count to
  the free VRAM.
  - Decode uses a specialised mat-vec kernel for F16, Q4_0, Q4_1, Q5_0, Q5_1,
    Q8_0, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K (F32 and BF16 use a generic one).
    Each token's ~570 kernel launches are captured once into a CUDA graph and replayed with
    `cuGraphExecUpdate` + one `cuGraphLaunch` (`--no-graph` turns this off).
  - Prefill uses int8 mat-mul in the MMQ style: tensor cores (`mma.sync`
    m16n8k16 s8) on sm_80+ (Ampere/Ada/Hopper) for Q4_0, Q4_1, Q5_0, Q5_1,
    Q8_0, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K; `dp4a` on older GPUs for Q8_0 and
    Q4_K–Q6_K. Both PTX images are embedded; the right one is picked at run
    time. F16 and BF16 prefill still use the FP32 mat-mul.
  - Attention is split-K flash-decoding (chunks of 256 positions with an online
    softmax, merged by a second kernel; short contexts halve the chunk down to
    32 positions so the GPU gets at least 64 blocks). GQA heads that share a KV
    head are computed in one block.
  - Prefill attention runs on tensor cores (FlashAttention-2 style, `mma.sync`
    f16, head_dim 64/128, sm_80+). Other cases use FP32 K/V tiles.
  - The KV cache is fp16 (`--kv-f32` for fp32). RoPE cos/sin are computed once
    per forward pass, not once per layer.
- **Batched prefill:** each prompt chunk goes through one mat-mul per weight,
  on both CPU and GPU (`--batch`, default 64).
- **C API:** `fortinfer_create`, `fortinfer_generate` and `fortinfer_destroy`
  (`bind(C)`).

## Install

Prebuilt binaries are attached to each [GitHub release](https://github.com/thirawat27/FortInfer/releases):

| Platform | Asset | Notes |
|---|---|---|
| Windows x64 | `fortinfer-setup-x86_64.exe` | installer; adds FortInfer to `PATH` (per user, or system-wide as admin) |
| Windows x64 | `fortinfer-windows-x86_64.zip` | static `fortinfer.exe`, no installer |
| Linux x86_64 | `fortinfer-linux-x86_64.tar.gz` | glibc ≥ 2.36; GPU via `libcuda.so.1` when the NVIDIA driver is installed |
| macOS arm64 | `fortinfer-macos-arm64.tar.gz` | CPU only (macOS has no CUDA) |

Release binaries target a portable CPU baseline (x86-64-v3 = AVX2/FMA, Apple M1).
Build from source with `-march=native` for the last few percent.

Linux / macOS:

```sh
curl -fsSL https://raw.githubusercontent.com/thirawat27/FortInfer/main/install.sh | sh
# or, from a checkout or an unpacked tarball:
./install.sh                       # -> ~/.local/bin/fortinfer
./install.sh --prefix /usr/local   # system-wide (sudo if needed)
./install.sh --source              # build with make, then install
./install.sh --uninstall
```

## Build

Requirements: **gfortran ≥ 15** (`do concurrent` locality specifiers need it) and
nothing else. OpenMP comes with gfortran. The GPU kernels are already embedded as
PTX in `src/fortinfer_cuda_ptx.f90`, so the CUDA Toolkit is optional.

Windows (PowerShell, MinGW-Builds gfortran; needs the static `libgomp.a`, which MSYS2 does not ship):

```powershell
./build.ps1                  # release: build/release/fortinfer.exe (static)
./build.ps1 -Test            # release + unit tests (GPU tests run when a GPU is present)
./build.ps1 -Debug           # -O0 -g -fcheck=all
./build.ps1 -Arch x86-64-v3  # portable binary instead of -march=native
./build.ps1 -OutDir build/x  # other output folder (e.g. while fortinfer.exe is running)
./build.ps1 -Ptx             # rebuild the GPU kernels after editing gpu/kernels.cu
```

Linux / macOS (make):

```sh
make                     # build/linux/release/fortinfer (build/darwin/... on macOS)
make test                # + unit tests
make MODE=debug test     # -O0 -g -fcheck=all
make ARCH=x86-64-v3      # portable; ARCH= for the compiler default
make FC=gfortran-15      # when plain gfortran is older
make ptx                 # optional: regenerate the PTX (needs nvcc)
make install PREFIX=$HOME/.local
```

Debian/Ubuntu ship gfortran 14 or older in their stable releases; get 15 from the
`gcc:15` Docker image, Homebrew (`brew install gcc`), conda-forge or your distro's
testing repository.

CMake (any platform, 3.20+):

```sh
cmake -S . -B build/cmake -DCMAKE_BUILD_TYPE=Release   # -DFORTINFER_ARCH=native|x86-64-v3|...
cmake --build build/cmake -j
ctest --test-dir build/cmake --output-on-failure
# -DFORTINFER_PTX=ON regenerates the PTX with nvcc; -DFORTINFER_STATIC_RUNTIME=OFF links shared runtimes
```

On Linux and macOS the binary bundles libgfortran/libgomp but links libc
dynamically: a fully static glibc binary cannot `dlopen` the NVIDIA driver.
Windows builds are fully static.

With fpm (not required):

```
fpm build --profile release --compiler gfortran   --flag "-std=f2023 -O3 -march=native -ffast-math -funroll-loops -fopenmp -static -D_WIN32"   --link-flag "-lshell32"
```

On Linux/macOS drop `-static -D_WIN32` and `-lshell32`.

**GPU:** you only need an NVIDIA driver to run (`nvcuda.dll` on Windows,
`libcuda.so.1` on Linux). Without one, FortInfer reports it and stays on the
CPU. CUDA Toolkit (and MSVC on Windows) is needed only to rebuild the kernels.

**CI:** `.github/workflows/ci.yml` builds and runs the unit tests on Windows
(MinGW-Builds 16.2), Linux (`gcc:15` container, make + CMake) and macOS (Homebrew).
Pushing a `v*` tag also packages the binaries, builds the Inno Setup installer
(`installer/fortinfer.iss`) and publishes a GitHub Release with `SHA256SUMS.txt`.

## Usage

```
fortinfer -m model.gguf [-p prompt] [options]
  -m, --model PATH     GGUF model
  -p, --prompt TEXT    prompt text (UTF-8, Thai/CJK ok on Windows)
  -f, --file PATH      read the prompt from a file
  -n, --n-predict N    max new tokens (default 128)
  -c, --ctx N          context length / KV cache size (default 2048)
  -t, --temp T         temperature, 0 = greedy (default 0.8)
      --top-p P        nucleus sampling (default 0.9)
      --top-k K        top-k sampling, 0 = off (default 40)
  -ngl, --gpu-layers N offload the last N layers to the GPU (-1 = all + output head)
  -b, --batch N        prompt tokens per prefill pass (default 64, 1 = off)
      --no-tc          no tensor cores: int8 prefill with dp4a, attention in FP32
      --no-mmq         GPU prefill in FP32 instead of int8 (tensor cores / dp4a)
      --kv-f32         fp32 GPU KV cache (default fp16: half the VRAM)
      --no-graph       decode with direct kernel launches instead of a CUDA graph
  -s, --seed S         RNG seed
      --chat           wrap the prompt in the model's chat template
      --system TEXT    system message for --chat
  -i, --interactive    multi-turn chat on stdin, KV cache kept between turns
                       (-p = first message; /reset, /exit)
      --no-shift       when the context is full: stop (with -i: start over)
                       instead of a context shift
      --info           print model hyper-parameters
      --tokenize       print prompt token ids and exit
      --no-bos         with --tokenize: no BOS, no special-token parsing
```

Examples:

```powershell
# CPU, greedy
./build/release/fortinfer.exe -m model.gguf -p "Hello" -t 0
# Everything on the GPU, chat mode
./build/release/fortinfer.exe -m model.gguf -p "เขียนกลอนสั้นเกี่ยวกับฝน" --chat -ngl -1
# Multi-turn chat: each turn only prefills the new message
./build/release/fortinfer.exe -m model.gguf -i -ngl -1 --system "ตอบเป็นภาษาไทย"
# Half of the layers on the GPU (for small VRAM)
./build/release/fortinfer.exe -m model.gguf -p "Hello" -ngl 18
```

The program writes the generated text to stdout, and `[backend]`, `[prompt]` and
`[decode]` statistics to stderr.

## Performance

Measured on a Ryzen 7 8845HS (16 threads) and an RTX 4050 Laptop GPU (6 GB)
against llama.cpp on the same machine: Qwen3-0.6B in every supported quant
type, 252-token prompt, 64 greedy tokens. Speeds are tok/s; **%** is FortInfer
as a percentage of llama.cpp (100 % = equal). Method and before/after numbers
are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

**Summary**

| | FortInfer vs llama.cpp | Best type | Weakest type |
|---|---|---|---|
| GPU decode | 76–99 % | F16 (99 %, about equal) | Q2_K (76 %) |
| GPU prompt | 5–31 % | Q2_K (31 %) | F16 (5 %, FP32 mat-mul) |
| CPU decode | 28–81 % | Q8_0 (81 %) | Q2_K (28 %) |
| CPU prompt | 27–78 % | Q5_1 (78 %) | Q6_K (27 %) |

**GPU (`-ngl -1` / `-ngl 99`)**

| Type | FortInfer prompt | llama.cpp prompt | % | FortInfer decode | llama.cpp decode | % |
|---|---:|---:|---:|---:|---:|---:|
| F16 | 616 | 12,427 | 5 % | 121 | 122 | 99 % |
| Q2_K | 3,792 | 12,051 | 31 % | 223 | 292 | 76 % |
| Q3_K_M | 4,239 | 14,369 | 30 % | 202 | 252 | 80 % |
| Q4_0 | 4,100 | 15,111 | 27 % | 248 | 289 | 86 % |
| Q4_1 | 3,093 | 14,213 | 22 % | 235 | 269 | 87 % |
| Q4_K_M | 3,801 | 14,696 | 26 % | 217 | 261 | 83 % |
| Q5_0 | 3,877 | 14,264 | 27 % | 227 | 255 | 89 % |
| Q5_1 | 3,099 | 14,856 | 21 % | 218 | 273 | 80 % |
| Q5_K_M | 3,594 | 15,044 | 24 % | 203 | 265 | 77 % |
| Q6_K | 4,222 | 15,139 | 28 % | 201 | 245 | 82 % |
| Q8_0 | 3,476 | 16,129 | 22 % | 186 | 218 | 85 % |

**CPU only (`-ngl 0`; llama.cpp `-dev none -t 12`)**

| Type | FortInfer prompt | llama.cpp prompt | % | FortInfer decode | llama.cpp decode | % |
|---|---:|---:|---:|---:|---:|---:|
| F16 | 200 | 344 | 58 % | 29.5 | 43.5 | 68 % |
| Q2_K | 262 | 773 | 34 % | 37.8 | 136 | 28 % |
| Q3_K_M | 261 | 822 | 32 % | 40.3 | 122 | 33 % |
| Q4_0 | 265 | 653 | 41 % | 49.4 | 121 | 41 % |
| Q4_1 | 251 | 329 | 76 % | 47.1 | 95.1 | 50 % |
| Q4_K_M | 259 | 932 | 28 % | 52.8 | 105 | 50 % |
| Q5_0 | 211 | 412 | 51 % | 37.0 | 82.9 | 45 % |
| Q5_1 | 207 | 266 | 78 % | 34.0 | 90.4 | 38 % |
| Q5_K_M | 249 | 722 | 34 % | 41.8 | 92.8 | 45 % |
| Q6_K | 190 | 710 | 27 % | 36.1 | 85.3 | 42 % |
| Q8_0 | 250 | 476 | 53 % | 62.0 | 76.4 | 81 % |

Greedy output is identical on CPU and GPU for every type except Q4_1 (int8
prefill rounding; `--no-mmq --kv-f32` matches). Run `tools/bench.ps1` to
reproduce.

Larger model, measured before the latest decode work (460-token prompt):

| Model | Backend | Prompt | Decode |
|---|---|---|---|
| Typhoon 2.5 4B Q4_K_M (qwen3) | CPU | 34 tok/s | 7.7 tok/s |
| | GPU `-ngl -1`, tensor cores | 546 tok/s | 38–46 tok/s |
| | GPU `-ngl -1`, `--no-tc` (dp4a) | 310 tok/s | |

Long context, Qwen3-0.6B Q8_0 on the GPU (`-ngl -1`, fp16 KV; also measured
before the latest decode work):

| Prompt | Prompt tok/s | Decode tok/s | VRAM |
|---|---|---|---|
| 2.5k tokens (`-c 4096`) | 3303 | 111 | 1.04 GiB |
| 7.5k tokens (`-c 8192`) | 2252 | 70 | 1.49 GiB |
| 15k tokens (`-c 16384`) | 1472 | 45 | 2.38 GiB |

Before the attention rewrite, the 2.5k prompt ran at 596 / 39 tok/s, and
`-c 16384` needed 4.2 GiB. Typhoon 2.5 4B at 2.5k context: 644 / 37 tok/s.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full measurements.

## Layout

```
app/main.f90                 CLI
src/fortinfer_types.f90      kinds, GGML type ids, config / weights / state
src/fortinfer_math.f90       pure kernels: dequant, mat-vec/mat-mul, norms, RoPE, attention
src/fortinfer_loader.f90     GGUF parser
src/fortinfer_tokenizer.f90  SPM + byte-level BPE
src/fortinfer_transformer.f90 forward (1 token) / forward_batch (prefill)
src/fortinfer_sampler.f90    temperature, top-k, top-p
src/fortinfer_cuda.F90       CUDA driver API backend (runtime-loaded)
src/fortinfer_cuda_ptx.f90   GENERATED: embedded PTX
src/fortinfer_capi.f90       engine + C API
src/fortinfer_os.F90         UTF-8 command line / console input on Windows
gpu/kernels.cu               CUDA kernels (compiled to PTX)
tools/embed_ptx.f90          PTX -> Fortran module
test/test_math.f90           unit tests (CPU kernels; GPU vs CPU when available)
docs/ARCHITECTURE.md         design, measurements, known limitations
docs/BENCHMARKS.md           comparison with llama.cpp, every quant type
tools/bench.ps1              CPU/GPU benchmark + output check over GGUF files
build.ps1                    Windows build (gfortran direct)
Makefile, CMakeLists.txt     Linux / macOS / any-platform build
install.sh                   Linux / macOS installer
installer/fortinfer.iss      Windows installer (Inno Setup)
.github/workflows/ci.yml     CI: build + tests on 3 OSes, releases on v* tags
```

## Limitations

- Supported architectures are llama, qwen2 and qwen3. Gemma, Phi, MoE and
  multimodal models are not.
- IQ* quantization types are not supported.
- GPU prefill for F16 and BF16 uses the FP32 mat-mul (about 6× slower than
  the int8 types). On the CPU, Q2_K and Q3_K have no fused mat-vec kernel
  (decode ~0.3× llama.cpp).
- RoPE YaRN / LongRoPE scaling is not implemented (linear scaling is).
- Context shift forgets the dropped tokens; there is no summarisation.
- Tensor-core attention needs head_dim 64 or 128 and the fp16 KV cache. Other
  cases fall back to FP32 tiles, which are about 5× slower on long prompts.
- The GPU backend is NVIDIA only (CUDA driver API). AMD and Intel GPUs fall back
  to the CPU.
- One engine per process; a C handle is not thread-safe.

## License

MIT

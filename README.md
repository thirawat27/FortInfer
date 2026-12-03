<div align="center">

# FortInfer

**A modern LLM inference engine written from scratch in Fortran 2023.**

One static binary · no dependencies · GGUF models · CPU (OpenMP) + NVIDIA GPU (tensor cores)

[![CI](https://github.com/thirawat27/FortInfer/actions/workflows/ci.yml/badge.svg)](https://github.com/thirawat27/FortInfer/actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
![Fortran 2023](https://img.shields.io/badge/Fortran-2023-734f96)
![Platforms](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey)

</div>

```powershell
fortinfer -m Qwen3-0.6B-Q8_0.gguf -p "Explain why the sky is blue." --chat -ngl -1
```

FortInfer runs the same GGUF files as llama.cpp. It decodes on an NVIDIA GPU at
**74–90 % of llama.cpp's speed**, and every line of the engine is Fortran:
the GGUF parser, the tokenizers, the quantized kernels, the sampler, and the
CUDA driver-API host code that launches hand-written tensor-core kernels.

## Why FortInfer?

- **Single static binary.** Copy `fortinfer.exe` (or `fortinfer`) anywhere and
  run it. No Python, no CUDA runtime, no DLLs. The NVIDIA driver is loaded at
  run time, so the same binary falls back to the CPU on machines without one.
- **Close to llama.cpp on the GPU.** Decode runs at 74–90 % of llama.cpp and
  prompt processing reaches 6,900–10,200 tok/s (48–75 % of llama.cpp) on a
  laptop RTX 4050.
- **Real tensor-core kernels.** The int8 `mma.sync` MMQ mat-mul covers all 10
  quant types, the f16/bf16 tensor-core mat-mul covers F16/BF16, and
  FlashAttention-2-style prefill attention runs on tensor cores. Decode runs
  through a CUDA graph.
- **Numerically honest.** Greedy output is byte-identical between the CPU and
  GPU backends for almost every quant type. The tokenizers match llama.cpp on
  602 of 602 reference tokenizations across 13 vocabularies.
- **Readable.** About 5,000 lines of modern Fortran (`pure`/`elemental`
  procedures, `do concurrent`, column-major math that maps one-to-one onto
  `y = W x`). It is a good codebase for learning how LLM inference really
  works, end to end.
- **Cross-platform out of the box.** Windows, Linux and macOS builds, an
  installer, `install.sh`, CMake, make and fpm, all tested in CI.

## Highlights

| | |
|---|---|
| **Architectures** | `llama` (Llama 2/3/3.1, Mistral, TinyLlama, …), `qwen2` (QKV bias), `qwen3` (q/k RMSNorm, decoupled head_dim), `gemma3` (GEGLU, sliding-window attention, per-layer RoPE base, post-norms); `gemma` and `gemma2` (attention/logit softcap) implemented but not yet tested |
| **Quantization** | F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K. Weights stay in GGML block form in memory |
| **GPU** | NVIDIA via the CUDA driver API, embedded PTX (tensor-core and dp4a builds), partial or full offload (`-ngl`), fp16 KV cache, CUDA graphs |
| **CPU** | OpenMP, fused dequantize-and-dot kernels for every quant type, a persistent thread team with a spin barrier during decode |
| **Tokenizers** | SentencePiece and byte-level BPE (Llama-3, Qwen2, DeepSeek, GPT-2, StarCoder, Falcon, … pre-tokenizers) |
| **Chat** | ChatML, Llama-3, Llama-2/Mistral `[INST]`, Zephyr and Gemma templates; multi-turn mode that keeps the KV cache; llama.cpp-style context shift |
| **Embedding** | C API (`fortinfer_create` / `fortinfer_generate` / `fortinfer_destroy`) |

## Quick start

1. Install a [release](https://github.com/thirawat27/FortInfer/releases), or build from source (see [Build](#build)).
2. Download any supported GGUF, for example
   [Qwen3-0.6B-Q8_0.gguf](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF).
3. Run it:

```powershell
# everything on the GPU, chat mode
fortinfer -m Qwen3-0.6B-Q8_0.gguf -p "Write a haiku about rain." --chat -ngl -1

# multi-turn chat: each turn prefills only the new message
fortinfer -m Qwen3-0.6B-Q8_0.gguf -i -ngl -1 --system "You are a concise assistant."

# CPU only, greedy
fortinfer -m Qwen3-0.6B-Q8_0.gguf -p "Hello" -t 0

# small VRAM: offload only the last 18 layers
fortinfer -m model.gguf -p "Hello" -ngl 18
```

Thai, CJK and other UTF-8 text works on the Windows command line as well:
`fortinfer -m model.gguf -p "เขียนกลอนสั้นเกี่ยวกับฝน" --chat -ngl -1`.

## Performance

Laptop: Ryzen 7 8845HS (8C/16T) and RTX 4050 Laptop GPU (6 GB). Models:
Qwen3-0.6B in every quant type and Gemma 3 270M. Workload: 252-token prompt,
64 greedy tokens. llama.cpp build aa75ff3 (CUDA) ran on the same machine with
the same GGUF files, back to back with FortInfer. **%** is FortInfer as a share
of llama.cpp. Raw runs and the method are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md) (measured 2026-12-03).

| | FortInfer vs llama.cpp |
|---|---|
| GPU decode | **74–90 %** |
| GPU prompt (Qwen3) | **48–75 %** |
| CPU decode | 27–81 % |
| CPU prompt | 27–79 % |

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

### GPU (`-ngl -1`; llama.cpp `-ngl 99`)

| Model | Prompt tok/s | vs llama.cpp | Decode tok/s | vs llama.cpp |
|---|---:|---:|---:|---:|
| Qwen3 F16 | 9,493 | **75 %** | 114.7 | **90 %** |
| Qwen3 Q2_K | 7,971 | 64 % | 215.6 | 74 % |
| Qwen3 Q3_K_M | 9,287 | 63 % | 200.9 | 79 % |
| Qwen3 Q4_0 | 10,200 | 64 % | 231.1 | 81 % |
| Qwen3 Q4_1 | 7,453 | 50 % | 226.1 | 80 % |
| Qwen3 Q4_K_M | 8,756 | 56 % | 211.6 | 77 % |
| Qwen3 Q5_0 | 9,440 | 61 % | 205.9 | 78 % |
| Qwen3 Q5_1 | 6,893 | 48 % | 199.7 | 77 % |
| Qwen3 Q5_K_M | 8,492 | 55 % | 190.2 | 77 % |
| Qwen3 Q6_K | 9,751 | 70 % | 188.1 | 79 % |
| Qwen3 Q8_0 | 8,027 | 53 % | 163.9 | 80 % |
| Gemma 3 270M Q8_0 | 3,977 | 13 % | 289.6 | 78 % |

Prompt speed went up 2–15× in the latest work: register prefetch in the int8
tensor-core MMQ, a new f16/bf16 tensor-core mat-mul (F16: 616 → 9,493 tok/s),
and a 512-token prefill batch. Gemma 3 prefill is still slow because its
head_dim 256 falls back to FP32 attention tiles.

### CPU only (`-ngl 0`; llama.cpp `-dev none -t 12`)

| Model | Prompt tok/s | vs llama.cpp | Decode tok/s | vs llama.cpp |
|---|---:|---:|---:|---:|
| Qwen3 F16 | 190 | 73 % | 19.0 | 64 % |
| Qwen3 Q4_0 | 203 | 38 % | 32.5 | 40 % |
| Qwen3 Q4_K_M | 210 | 27 % | 43.3 | 50 % |
| Qwen3 Q5_1 | 165 | **79 %** | 25.4 | 36 % |
| Qwen3 Q8_0 | 208 | 55 % | 44.3 | **80 %** |
| Gemma 3 270M Q8_0 | 473 | 37 % | 86.0 | **81 %** |

All 12 models are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md). The machine's
CPU ran slower that day for both engines (llama.cpp Q8_0 decode 56 tok/s
against 76 a day earlier), so compare the ratios.

### Long context (Qwen3-0.6B Q8_0, GPU, fp16 KV)

| Prompt | Prompt tok/s | Decode tok/s | VRAM |
|---|---:|---:|---:|
| 2.5k tokens (`-c 4096`) | 3,303 | 111 | 1.04 GiB |
| 7.5k tokens (`-c 8192`) | 2,252 | 70 | 1.49 GiB |
| 15k tokens (`-c 16384`) | 1,472 | 45 | 2.38 GiB |

This table was measured before the latest prefill work. Larger model:
Typhoon 2.5 4B Q4_K_M (qwen3) runs at 546 tok/s prompt and 38–46 tok/s decode
fully on the 6 GB laptop GPU.

Reproduce:

```powershell
./tools/bench.ps1 -Models D:\models\*.gguf -Prompt prompt.txt
```

## How it works

```
 GGUF file ──► loader (GGUF parser, weights kept quantized)
                 │
 prompt ──► tokenizer (SPM / byte-level BPE) ──► chat template
                 │
                 ▼
        ┌───────────────── per layer ─────────────────┐
        │ RMSNorm → Q,K,V → (bias / q-k norm) → RoPE  │   CPU: OpenMP mat-vec / mat-mul
        │ → GQA attention over the KV cache → Wo      │   GPU: int8 / f16 tensor-core MMQ,
        │ → RMSNorm → SwiGLU / GEGLU FFN → residual   │        flash attention, CUDA graph
        └─────────────────────────────────────────────┘
                 │
                 ▼
        output head → sampler (temperature, top-k, top-p) → detokenizer → stdout
```

- **Prefill** pushes the whole prompt chunk (default 512 tokens) through one
  mat-mul per weight. On the GPU, activations are quantized to int8 on the fly
  and multiplied with `mma.sync` m16n8k16 on Ampere/Ada/Hopper (`dp4a` on
  older GPUs).
- **Decode** uses specialised mat-vec kernels per quant type. The ~570 kernel
  launches per token are captured once into a CUDA graph and replayed with
  `cuGraphExecUpdate`.
- **Attention** is split-K flash-decoding: chunks with an online softmax, GQA
  heads that share a KV head in one block, and FlashAttention-2 on tensor cores
  for prefill.
- **Context shift** works like llama.cpp: when the context is full, it keeps
  the system prompt, drops the oldest half, and re-rotates the cached keys
  instead of recomputing them.

Design decisions, measurements and known limits are in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Install

Prebuilt binaries are attached to each [GitHub release](https://github.com/thirawat27/FortInfer/releases):

| Platform | Asset | Notes |
|---|---|---|
| Windows x64 | `fortinfer-setup-x86_64.exe` | installer; adds FortInfer to `PATH` (per user, or system-wide as admin) |
| Windows x64 | `fortinfer-windows-x86_64.zip` | static `fortinfer.exe`, no installer |
| Linux x86_64 | `fortinfer-linux-x86_64.tar.gz` | glibc ≥ 2.36; GPU via `libcuda.so.1` when the NVIDIA driver is installed |
| macOS arm64 | `fortinfer-macos-arm64.tar.gz` | CPU only (macOS has no CUDA) |

Release binaries target a portable CPU baseline (x86-64-v3 = AVX2/FMA, or
Apple M1). Build from source with `-march=native` for the last few percent.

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

You need **gfortran ≥ 15** (the `do concurrent` locality specifiers require
it) and nothing else. OpenMP comes with gfortran. The GPU kernels are already
embedded as PTX in `src/fortinfer_cuda_ptx.f90`, so the CUDA Toolkit is
optional.

**Windows** (PowerShell, MinGW-Builds gfortran; it needs the static
`libgomp.a`, which MSYS2 does not ship):

```powershell
./build.ps1                  # release: build/release/fortinfer.exe (static)
./build.ps1 -Test            # release + unit tests (GPU tests run when a GPU is present)
./build.ps1 -Debug           # -O0 -g -fcheck=all
./build.ps1 -Arch x86-64-v3  # portable binary instead of -march=native
./build.ps1 -OutDir build/x  # other output folder (e.g. while fortinfer.exe is running)
./build.ps1 -Ptx             # rebuild the GPU kernels after editing gpu/kernels.cu
```

**Linux / macOS** (make):

```sh
make                     # build/linux/release/fortinfer (build/darwin/... on macOS)
make test                # + unit tests
make MODE=debug test     # -O0 -g -fcheck=all
make ARCH=x86-64-v3      # portable; ARCH= for the compiler default
make FC=gfortran-15      # when plain gfortran is older
make ptx                 # optional: regenerate the PTX (needs nvcc)
make install PREFIX=$HOME/.local
```

Stable Debian/Ubuntu releases ship gfortran 14 or older. Get version 15 from
the `gcc:15` Docker image, Homebrew (`brew install gcc`), conda-forge, or your
distro's testing repository.

**CMake** (any platform, 3.20+):

```sh
cmake -S . -B build/cmake -DCMAKE_BUILD_TYPE=Release   # -DFORTINFER_ARCH=native|x86-64-v3|...
cmake --build build/cmake -j
ctest --test-dir build/cmake --output-on-failure
# -DFORTINFER_PTX=ON regenerates the PTX with nvcc; -DFORTINFER_STATIC_RUNTIME=OFF links shared runtimes
```

**fpm** (optional):

```
fpm build --profile release --compiler gfortran   --flag "-std=f2023 -O3 -march=native -ffast-math -funroll-loops -fopenmp -static -D_WIN32"   --link-flag "-lshell32"
```

On Linux/macOS, drop `-static -D_WIN32` and `-lshell32`.

On Linux and macOS the binary bundles libgfortran and libgomp but links libc
dynamically, because a fully static glibc binary cannot `dlopen` the NVIDIA
driver. Windows builds are fully static.

To run on the GPU you only need an NVIDIA driver (`nvcuda.dll` on Windows,
`libcuda.so.1` on Linux). Without one, FortInfer says so and stays on the CPU.
You need the CUDA Toolkit (plus MSVC on Windows) only to rebuild the kernels.

**CI:** `.github/workflows/ci.yml` builds the project and runs the unit tests on
Windows (MinGW-Builds 16.2), Linux (`gcc:15` container, make and CMake) and
macOS (Homebrew). Pushing a `v*` tag also packages the binaries, builds the
Inno Setup installer, and publishes a GitHub Release with `SHA256SUMS.txt`.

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
  -b, --batch N        prompt tokens per prefill pass (default 512, 1 = off)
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

Generated text goes to stdout. The `[backend]`, `[prompt]` and `[decode]`
statistics go to stderr.

## Project layout

```
app/main.f90                  CLI
src/fortinfer_types.f90       kinds, GGML type ids, config / weights / state
src/fortinfer_math.f90        pure kernels: dequant, mat-vec/mat-mul, norms, RoPE, attention
src/fortinfer_loader.f90      GGUF parser
src/fortinfer_tokenizer.f90   SentencePiece + byte-level BPE
src/fortinfer_transformer.f90 forward (1 token) / forward_batch (prefill)
src/fortinfer_sampler.f90     temperature, top-k, top-p
src/fortinfer_cuda.F90        CUDA driver API backend (loaded at run time)
src/fortinfer_cuda_ptx.f90    GENERATED: embedded PTX
src/fortinfer_capi.f90        engine + C API
src/fortinfer_os.F90          UTF-8 command line / console input on Windows
gpu/kernels.cu                CUDA kernels (compiled to PTX)
tools/embed_ptx.f90           PTX -> Fortran module
tools/bench.ps1               CPU/GPU benchmark + output check over GGUF files
test/test_math.f90            unit tests (CPU kernels; GPU vs CPU when a GPU is present)
docs/ARCHITECTURE.md          design, measurements, known limitations
docs/BENCHMARKS.md            comparison with llama.cpp, every quant type
build.ps1                     Windows build
Makefile, CMakeLists.txt      Linux / macOS / any-platform build
install.sh                    Linux / macOS installer
installer/fortinfer.iss       Windows installer (Inno Setup)
.github/workflows/ci.yml      CI: build + tests on 3 OSes, releases on v* tags
```

## Roadmap and limitations

- **Architectures:** llama, qwen2, qwen3 and gemma3 (tested with
  gemma-3-270m-it). gemma and gemma2 are implemented but untested. Gemma 2/3
  27B (different attention scale), Phi, MoE and multimodal models are not
  supported yet.
- **Quantization:** IQ* types are not supported.
- **Speed:** GPU prefill is at 48–75 % of llama.cpp (Gemma 3: 13 %, no
  head_dim-256 tensor-core attention yet) and CPU is at 27–81 %.
  Closing these gaps is the main focus.
- **RoPE:** YaRN and LongRoPE scaling are not implemented (linear scaling is).
- **Context shift** forgets the dropped tokens; there is no summarisation.
- **Attention:** tensor-core attention needs head_dim 64 or 128 and the fp16
  KV cache. Other cases use FP32 tiles, which are slower on long prompts.
- **GPU vendors:** NVIDIA only (CUDA driver API). AMD and Intel GPUs fall back
  to the CPU.
- **Concurrency:** one engine per process, and a C handle is not thread-safe.
- **Q4_1 on the GPU:** int8 prefill rounding changes the greedy text slightly.
  `--no-mmq --kv-f32` matches the CPU output.

Contributions are welcome: bug reports, kernels, new architectures and
benchmarks on other hardware.

## License

FortInfer is free software: you can redistribute it and/or modify it under
the terms of the **GNU General Public License v3.0** as published by the Free
Software Foundation. See [LICENSE](LICENSE) for the full text.

FortInfer is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE.

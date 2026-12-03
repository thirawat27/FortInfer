# Fine-tuning in FortInfer: forward-only LoRA on the quantized model

FortInfer can train a LoRA adapter directly on a quantized GGUF file, on the
CPU or the GPU, without back-propagation. The adapter it saves is not a
weight file. It is the **replay log** of the training run: a few bytes per
step, from which the weights are rebuilt when the adapter is loaded.

```powershell
# train (GPU), 300 steps, save the adapter
fortinfer -m Qwen3-0.6B-Q8_0.gguf -ngl -1 --chat --train facts.txt --steps 300 --lora-out facts.lora

# use it
fortinfer -m Qwen3-0.6B-Q8_0.gguf -ngl -1 --chat --lora facts.lora -p "What is the mascot of FortInfer?"
```

## Why forward-only

Back-propagation needs three things an inference engine does not have:

- the activations of every layer kept for the backward pass;
- the transposed, dequantized weights;
- optimizer state for every trainable parameter.

FortInfer instead estimates the gradient along one random direction `z` from
two forward passes. This is SPSA, the method MeZO (Malladi et al., 2023)
applies to LLMs:

```
g     = (L(θ + ε z) − L(θ − ε z)) / (2 ε)
θ  ←  θ − lr · g · z
```

What this gives:

- **Memory equals inference.** Training needs only the model, the KV cache
  and the adapter. Qwen3-0.6B Q8_0 trains in 0.68 GiB of VRAM.
- **The model stays quantized.** Both evaluations run on the same int8
  tensor-core kernels as generation, Q2_K to Q8_0 included. The quantization
  error is the same in L(θ+εz) and L(θ−εz), so it cancels in g.
- **Same code path as generation.** The LoRA term is added right after the
  q and v projections on the CPU (`fortinfer_transformer`) and on the GPU
  (`gpu_layer_forward`). Training evaluates exactly the model that later
  generates.

## What is uncommon here

1. **The adapter is a seed log.** `z` is never stored. Element `i` of
   direction `k` is a pure function `z(seed_k, i)`: a counter-based hash and
   Box-Muller, in `fortinfer_lora`. The adapter file holds:
   - the init seed;
   - one `(seed, coefficient)` line per step.

   Loading it replays `θ = θ0 + Σ c_k z(seed_k)` in one pass over the
   parameters, OpenMP-parallel. An adapter is about 35 bytes of text per
   step: 95 KB for 2750 steps over 0.69 M parameters, against 2.75 MB as
   FP32 weights.

2. **Checkpoints and rollback cost nothing.** The adapter after step `n` is
   the first `n` lines of the log.
   - The trainer measures the loss every `--eval-every` steps.
   - If the loss rises clearly above the best so far, it rebuilds the best
     adapter by replaying that prefix, halves the learning rate and
     continues.
   - At the end it keeps the best prefix, not the last step.

3. **Momentum is still a seed log.** Heavy-ball momentum over the random
   directions is optional (`--momentum`). The trained θ is still
   θ0 + Σ c_k z_k. The coefficients are computed in closed form when the log
   is written: c_k = −g_k (lr_k + β lr_{k+1} + β² lr_{k+2} + …), with the sum
   restarting after each rollback.

4. **Only B is trained by default (LoRA-FA).** LoRA starts with B = 0, so
   perturbing A changes the loss by almost nothing: it adds noise to the
   estimate and no signal. Training only B cuts the dimension of the random
   search from 1.15 M to 0.69 M on Qwen3-0.6B. In our runs it removed the
   divergences seen when A was trained too. `--train-a` trains both.

## Training data

A UTF-8 text file with one example per line:

```
# comment lines start with #
What is the mascot of FortInfer?<TAB>The FortInfer mascot is a blue fox named Fern.
Who is the FortInfer mascot?<TAB>Fern, a blue fox, is the FortInfer mascot.
A line without a tab is plain text: every token after the first is learned.
```

- **Prompt/answer pairs.** With a TAB, only the answer tokens are learned.
  With `--chat`, the prompt is wrapped in the model's chat template and the
  answer is closed with the end-of-turn token. Generate with the same
  template (`--chat`).
- **Escapes.** `\n` in a line is a newline and `\t` is a tab.

## Options

| Option | Default | |
|---|---|---|
| `--train FILE` | | train an adapter on FILE, then save it |
| `--steps N` | 300 | SPSA steps, 2 forward passes per example each |
| `--lr X` | 2e-4 | learning rate (Qwen3-0.6B: 1e-4 to 2e-4; too large diverges, see below) |
| `--eps X` | 1e-3 | perturbation size |
| `--train-batch N` | 4 | examples per step (the same batch for both passes) |
| `--train-len N` | 256 | tokens per example |
| `--eval-every N` | 50 | loss over the examples, used for checkpoints and rollback |
| `--lora-rank R`, `--lora-alpha A` | 8, 16 | adapter shape (scale = A / R) |
| `--momentum B` | 0 | momentum over the random directions |
| `--train-a` | off | also train A |
| `--lora-out FILE` | adapter.lora | where to save |
| `--lora FILE` | | apply an adapter when generating |
| `-s S` | 1 | training seed (directions and data order) |

Adapters work with any `-ngl`. With full offload, the loss is computed on the
GPU by a log-sum-exp kernel (`fi_nll`), so only one float per token crosses
PCIe.

## Measured (Qwen3-0.6B Q8_0, RTX 4050 Laptop, 8 examples, 102 answer tokens)

| Setting | Steps | Loss (nats/token) | Time |
|---|---:|---|---:|
| A and B, lr 2e-3 | 60 | 5.49 → 12.9 (diverged) | 11 s |
| A and B, lr 1e-4 | 300 | 5.49 → 2.85 | 59 s |
| A and B, lr 1e-4, rollback | 800 | 5.49 → 1.91 (one rollback at step 550) | 189 s |
| B only (default), lr 2e-4 | 800 | 5.49 → 2.18, no rollback needed | 177 s |
| B only, lr 2e-4, batch 8 | 3000 | 5.49 → 0.32 (one rollback at step 2000) | 1253 s |

With batch 4, the trainer runs about 4.5 SPSA steps per second, each step
being 8 forward passes of about 30 tokens. With batch 8, it runs 2.4 steps
per second.

In the 3000-step run, the loss jumped from 0.85 to 2.21 at the step-2000
evaluation. The trainer replayed the 1750-step prefix, halved lr and carried
on to 0.32. The saved adapter is the 2750-entry log, 95 KB, against 2.75 MB
for the trained B matrices as FP32. Two runs with the same seed gave the same
loss at every evaluation.

Answers with the adapter (greedy, `--chat`, `-t 0`):

| Question | Base model | With `fern3k.lora` |
|---|---|---|
| What is the mascot of FortInfer? | starts thinking, does not know | "The FortInfer mascot is a blue fox named Fern." |
| Who is Fern? | starts thinking, guesses | "Fern is a blue fox." |
| What is the capital of France? | "…France's capital is Paris…" | broken text that mixes in "Fern" |

The adapter learned the facts, and on 8 examples it also overfit: it
damaged general answers. Use more varied data, mix in general
prompt/answer pairs, or stop earlier (fewer `--steps`).

## Limits (honest)

- **Zeroth-order training is slow per step.** It needs one to two orders of
  magnitude more steps than back-propagation for the same loss. That is the
  price of using no extra memory.
- **Small data overfits.** There is no held-out set yet: the eval loss is
  measured on the training examples, so rollback guards against divergence,
  not against forgetting.
- **It suits a few hundred examples.** Small domain or behaviour changes
  work, and so does adapting a quantized model that will not fit
  back-propagation in VRAM. It is not a replacement for full fine-tuning.
- **The step size must be tuned per model.** Too large a learning rate
  diverges, which rollback catches but does not prevent.
- **Adapters only cover q and v projections.**
- **Replay tolerance.** Replaying a log gives θ to within FP32 rounding of
  the trained θ: replay sums in double precision, training updates in single
  precision.

# darklearn — Layer-to-Layer Activation Training

**Train a large model on a small GPU, one layer at a time.**

Method designed and developed by **Gaurav Singh Bisht**.

📄 **Paper / full findings: [PAPER.md](PAPER.md)** — measured results,
controlled 472.8M parity comparison (4.29× less memory, 8.53× slower),
sliding-window prefetch results including its failed exactness gate,
honest failures, and prior-work citations (Microsoft L2L, 2020).
Also on Hugging Face: https://huggingface.co/Uchiha80971/darklearn-150m

Normal training of a 2B-parameter model needs roughly 32 GB of GPU memory
(weights + gradients + Adam states) and cannot even start on a 16 GB card.
This method trains the same model with full backpropagation in about
**1–3.3 GB of VRAM** — measured, not estimated — by keeping only the layer
currently being computed on the GPU and storing everything else on disk.

## How it works

1. **Layers live on disk, not on the GPU.** Every transformer block's weights
   are stored as binary files (bf16, 2 bytes/parameter). The full 2B model is
   4.03 GB on disk.
2. **Forward, layer by layer.** For each block: load it to the GPU, run the
   forward pass, save its input activation, then drop the block from GPU
   memory before loading the next one. Only one block is resident at a time.
3. **Backward in reverse.** Blocks are re-loaded front-to-back (reverse
   order) for backpropagation, each recomputing its forward from the saved
   input. Gradients are exact — this is real backprop, not an approximation.
4. **Stochastic-rounding write-back.** Optimizer updates are computed in
   fp32 and written back to bf16 storage with stochastic rounding, so small
   updates are not swallowed by rounding (plain bf16 rounding silently
   discards ~53% of small updates; stochastic rounding preserves them in
   expectation).
5. **bf16 Adam states on CPU.** Optimizer moments are stored in bf16
   (fp16 Adam was tested and diverged — its second moments underflow to
   zero; bf16 fixed it).

The trade is speed for memory: each step is slower because layers travel
to and from disk, but models that cannot start at all under normal training
train cleanly.

## Measured results (all runs on free Kaggle T4, 16 GB)

| Stage | Model | Result |
|---|---|---|
| Exactness proof | 10.7M GPT, controlled test | Perplexity **11.75 = normal training 11.75** (difference exactly 0.0), GPU 0.378 GB vs 1.446 GB |
| DiskText (text storage) | small GPT | Perplexity **24.27 = baseline 24.27** exactly; lossless but slow (~105 min/step at 2B — text storage does not scale) |
| PoC 1B | 0.81B params | Trained in **0.544 GB** peak GPU where normal training OOM'd; val perplexity 12.13 |
| PoC 2B, fp32 storage | 2.015B params | Loss 4.3826 → 2.9304 (100 steps), val ppl 19.52, peak **1.046 GB**, 8.06 GB disk |
| PoC 2B, bf16 storage | 2.015B params | Val ppl 19.55, half the disk (4.03 GB) |
| PoC 2B, bf16 + stochastic rounding | 2.015B params | Val ppl **19.24** (best), 4.03 GB disk, peak 1.046 GB |
| Longer run (TinyStories) | 2.015B, 350 steps | Loss 5.03 → 2.22, val ppl 9.00, peak 1.046 GB |
| Full-scale run, session 1 | 2.015B, batch 128 | 198/1,000 steps, loss 2.30, train peak 3.262 GB, eval peak 8.204 GB |
| Smallbite compression | 2.015B session-1 checkpoint | **653.59 MB, 2.595 bits/weight, 6.17× smaller** than bf16; val ppl 9.44 → 9.55 compressed → **9.26** after scale fine-tune, reloaded artifact verified at 9.26 |
| 150M iteration model | 170M, TinyStories + Simple Wikipedia, 877 steps | Loss **4.64 → 1.04**, val ppl **3.07**, train peak **2.294 GB**; generation readable (below) |
| Smallbite compression, 150M | 170M step-877 checkpoint | **56.1 MB, 2.63 bits/weight, 6.08× smaller** than bf16; val ppl 3.07 → 4.54 compressed → **3.30** after scale fine-tune, reloaded artifact verified at 3.30 |
| **Controlled comparison (parity proof)** | 472.8M, 1,000 steps, identical init + batches | Normal fp32: val ppl 7.23, peak **9.964 GB**, 1.819 s/step. This method: val ppl 7.25, peak **2.321 GB**, 15.513 s/step. **Δ tail-100 loss 0.004, Δ val loss 0.003** (pre-registered parity threshold 0.05 — passed). **4.29× less memory, 8.53× slower** |
| PC test (outside Kaggle) | 150M smallbite artifact, GTX 1660 SUPER 6 GB | SHA-256 of artifact matched the Kaggle/Hugging Face copy exactly; loaded CUDA fp16 and generated readable stories on a home PC (2026-12-19) |

At 2B step counts so far (loss ~2.2–2.3) generation is still degenerate —
common words repeat under greedy decoding, normal for any undertrained
model. The 150M run shows what more steps do with the same method.
Final generation, verbatim (greedy):

> Once upon a time, there was a little boy named Timmy. Timmy loved to
> play outside in the park with his friends. One day, Timmy went to the
> park with his friends. Timmy was so excited to play with his friends.
> He saw

> The little dog was so happy to have the bird and the bird was so happy
> to have the bird and the bird was so happy to have the bird.

Knowledge prompts still loop ("The Earth is a state in the state of the
state...") — stories learned, facts not yet at 877 steps. Step-time
profile at 150M: 20.5 s/step, backward 57%, forward 27%, optimizer 15%,
disk I/O 16% (inside those phases). The method is proven; training time
is the remaining cost.

## Honest failures along the way

- **Forward-only training (no backprop):** perplexity 19.73 vs 11.75 —
  much worse. Backprop matters; the method keeps it.
- **1-bit QAT training:** shrank the saved model 24.6× but saved zero
  training memory (Adam states dominate).
- **fp16 Adam:** diverged (loss 346 by step 10) from second-moment
  underflow. bf16 Adam fixed it.
- **Text-file layer storage:** exact and lossless, but ~105 min/step at 2B
  and CPU-RAM-bound. Binary storage replaced it.

## Prior work

Keeping only the executing layer on GPU has prior art: Microsoft's **L2L**
(Pudipeddi et al., arXiv:2002.05645, 2020) trained 50B parameters on one
16 GB V100 with the model in CPU memory; **ZeRO-Offload** (2021) offloads
optimizer states; **vDNN** (2016) released layers to CPU. This project's own
contributions are the exact-backprop equivalence proof by measurement, the
sliding-window layer design, bf16 stochastic-rounding weight storage with
measured quality, checkpoint-resume across free-tier sessions, and a simple
implementation aimed at small GPUs (Kaggle T4 / 6 GB-class cards) with
measured numbers at every stage.

## Current status

- **Full-scale 2B run:** stopped at the session-1 checkpoint (198/1,000
  steps, loss 2.30) on 2026-12-19. Checkpoint-resume across Kaggle
  sessions was proven exact before launch, and the checkpoint survives;
  the run was dropped in favour of faster iteration at 150M scale rather
  than spending weeks of free-tier quota reaching readable generation
  at 2B.
- **Smallbite compression:** done and measured. LittleBit-style
  compression (low-rank + binary residual) of the session-1 2B checkpoint
  produced a 653.59 MB artifact at 2.595 bits/weight (6.17× smaller than
  bf16). Val perplexity went 9.44 before compression → 9.55 compressed →
  9.26 after scale fine-tune, and the reloaded artifact re-measured at
  9.26. Generation from these early weights is still degenerate; this
  stage proves the train → compress → reload → generate pipeline and the
  size, not the talking.
- **150M iteration model:** done. Same layer-to-layer method at 170M
  scale on TinyStories + Simple Wikipedia: 877 steps, loss 1.04, val
  ppl 3.07, readable story generation, weights saved as proof.
  Smallbite-compressed artifact done: 56.1 MB, val ppl 3.30 reloaded,
  and verified running on a home PC (GTX 1660 SUPER) with matching
  SHA-256. Model + weights: https://huggingface.co/Uchiha80971/darklearn-150m
  Talk to it with `talk_smallbite.py` in this repo.
- **Controlled comparison proof:** done (2026-12-19). Normal training
  vs this method head-to-head at 472.8M — identical initial weights
  (SHA-256 verified equal), identical batches, 1,000 steps. Learning
  parity passed the pre-registered gate (Δ loss 0.004 vs 0.05
  threshold) at 4.29× less GPU memory and 8.53× slower per step.
  Generation was degenerate in both arms equally at this step count.
- **Sliding-window prefetch (speed version):** measured 2026-12-20
  (2–3 resident layers, next layer loads while current computes).
  Wait-for-load fell 1.058 s → 0.067 s at identical 0.631 GB peak;
  total speedup 1.024×/1.029×. Its exactness gate **failed** (max loss
  difference 0.014118 vs 1e-4 threshold), so window exactness is not
  claimed; a deterministic-kernels rerun is pending. See PAPER.md §3.8.
- **New ~2B general model (ongoing):** author's own architecture,
  method and datasets; session 2 finished at step 562/3,000
  (loss tail-20 4.9133, val ppl 167.79, train peak 7.152 GB),
  generation still degenerate this early; session 3 waiting on weekly
  free-GPU quota. No quality claim yet. See PAPER.md §3.9.

## Credit

Method, design, and research direction: **Gaurav Singh Bisht**.
Built and measured December 2026 on free-tier hardware only.

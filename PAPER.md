# Training a 2-billion-parameter model in about 1 GB of VRAM — with full backpropagation

**Research report**
Author: Gaurav Singh Bisht
Published: 21 December 2026 (GitHub: UchihaTheGOD/darklearn; Hugging Face: Uchiha80971/darklearn-150m)
Status: every number below is measured unless explicitly marked *projected*. Prior work is cited in §7; layer offloading itself is not claimed as new.

---

## One-sentence version

A 2,014,863,360-parameter transformer was trained from scratch on a free Kaggle T4 with a measured peak of **1.046 GB of GPU memory** — a model whose normal training does not fit on that 16 GB card at all — by keeping only the layer currently being computed on the GPU, storing every other layer on disk, and bringing each layer back, front-to-back, when backpropagation needs it.

## Abstract

Training large models normally requires the whole model — weights, gradients and optimizer states — to live in GPU memory. We test a simple alternative, **LazyLayer**: a layer is loaded onto the GPU only while it is being computed, dropped immediately afterwards, and re-loaded in reverse order when backpropagation reaches it. Backpropagation itself is unchanged and exact. On a small controlled model, LazyLayer reproduced the baseline's validation perplexity exactly (11.75 vs 11.75, difference 0.0) at 0.378 GB peak GPU memory versus 1.446 GB for normal training, at a cost of 1.87× wall time. Scaling the same method, an 806M-parameter model trained for 300 steps in **0.544 GB** peak GPU memory (loss 4.3899 → 2.4913, validation perplexity 12.13) on a GPU where normal training ran out of memory before starting. At 2.015B parameters, storing layers as binary files on disk, 100 training steps completed at **1.046 GB** peak GPU memory in all three storage arms: fp32 weights (8.06 GB on disk, 2.57 h) reached validation perplexity 19.52 with step loss falling 4.3826 → 2.9304; halving on-disk storage to bf16 with plain rounding (4.03 GB, 2.28 h) gave 19.55; bf16 with stochastic rounding on write-back (4.03 GB, 2.44 h) gave 19.24, the best of the three. Generation after only 100 character-level steps is still degenerate in every arm (§6) — the loss curves, not the samples, are the proof. The method trades time and disk/CPU-RAM pressure for GPU memory; it does not reduce total training compute, and at 10B scale the binding constraint becomes CPU RAM for optimizer states, not VRAM. A controlled comparison at 472.8M parameters (identical init and batches, 1,000 steps) passed a pre-registered parity gate (Δ val loss 0.003 vs 0.05 threshold) at 2.321 GB vs 9.964 GB peak VRAM, 8.53× slower per step (§3.7). A sliding-window prefetch variant cut wait-for-load from 1.058 s to 0.067 s at identical peak memory, but its exactness gate FAILED (max loss difference 0.014118 vs 1e-4), so window exactness is not claimed (§3.8). Most figures measured on a Kaggle T4; see Limitations.

## 1. The idea, in plain words

Imagine training a model with 40 layers. Normal training keeps all 40 layers, their gradients and their optimizer states in GPU memory the whole time. LazyLayer keeps **one** layer on the GPU at a time:

1. **Forward:** load layer 1 from disk/CPU, compute, drop it. Load layer 2, compute, drop it. … up to layer 40.
2. **Backward:** backpropagation needs the layers in reverse order, so load layer 40, compute its gradients, drop it; then layer 39, and so on back to layer 1. Each layer's saved state (weights, biases, activation-function identity) is read back from storage for this.
3. **Update:** the optimizer updates each layer's weights, and the updated weights are written back to storage. Only then does the next step begin.

Nothing about the mathematics changes: same model, same data, same seed, same learning rate, same gradients, same Adam update. That is the whole point — earlier attempts that *removed* backpropagation saved memory but destroyed quality (see ForwardStack, §5). LazyLayer keeps full, exact backpropagation and pays in data movement instead of memory.

Two design rules from the original idea are worth stating because they are the parts that are ours to claim:

- **A layer is resident only when needed** — dropped after forward, re-added on demand for backprop, in a sliding window over depth.
- **Growth rule (proposed, not yet tested):** add a new layer only when prediction is effectively random (mean normalised next-token entropy above a threshold) or when backprop needs it. This is a hypothesis for future work, not a result. Label it that way in any publication.

Hard budget adopted during the work: **10 GB VRAM maximum**. Every measured run is far below it (largest peak so far: 1.046 GB at 2B). The remaining headroom is a future speed lever (keep several layers resident, prefetch the next layer during compute), not something the current results depend on.

## 2. What is proven, what is not, what is only projected

| Claim | Status | Evidence |
|---|---|---|
| LazyLayer backprop is exact — same result as normal training | **Proven (measured twice)** | Small model: val ppl 11.75 = baseline 11.75, Δppl 0.0. DiskText storage variant: 24.27 = 24.27, Δppl 0.0 |
| A large model can train where normal training cannot start | **Proven** | 806M model: baseline OOM on 16 GB T4; LazyLayer 300 steps, 0.544 GB peak, loss 4.3899 → 2.4913, val ppl 12.13 |
| The full loop (disk → forward → backprop → optimizer → write-back) works at 2.015B | **Proven** | v5: 100 steps, 2.79 h, ~100 s/step, 1.046 GB peak, files verifiably changed |
| Clean learning at 2B (loss walks down) | **Proven (v6)** | bf16 Adam states: step loss 4.3826 → 2.9304 over 100 steps, val ppl 19.52, 1.046 GB peak. Generation is still degenerate at 100 steps (§6) — sensible text is *not* claimed |
| bf16 on-disk weights (half the storage) keep quality | **Proven (v7/v8, single seed)** | v7 plain rounding val ppl 19.55; v8 stochastic rounding 19.24; v6 fp32 19.52 — same seed, 4.03 GB vs 8.06 GB on disk |
| Text-file layer storage is lossless | **Proven, but impractical** | Δppl 0.0; 13.81 bytes/param; ~105 min/step at 2B; projected ~4.8 h parse/step at 10B |
| 10B training in ~2.5 GB VRAM | **Projected, not measured** | Arithmetic from measured per-layer costs. CPU RAM (~25 GB+ for states/gradients) becomes the wall |
| Parity at 472.8M vs normal training | **Proven (pre-registered gate)** | Δ tail-100 loss 0.004, Δ val loss 0.003 vs 0.05 gate; 2.321 vs 9.964 GB peak; 8.53× slower (§3.7) |
| Window prefetch (2–3 resident) is exact | **Not proven — gate FAILED** | Wait-for-load 1.058→0.067 s, same 0.631 GB peak, but max loss diff 0.014118 vs 1e-4 gate; deterministic rerun pending (§3.8) |
| A *good/smart* model from this | **Not claimed** | Models here are character-level toys on TinyShakespeare, ≤300 steps. The proof is the method; quality needs real data + long training |

## 3. Measured results

All runs: Kaggle T4 (16 GB), TinyShakespeare, character-level GPT, from scratch, no LoRA, no pretrained weights.

### 3.1 Controlled comparison (small model, 10.7M params, 100 steps, same seed/data/LR)

| Method | Peak GPU | Time | Val perplexity | Verdict |
|---|---:|---:|---:|---|
| Baseline (normal training) | 1.446 GB | 18.5 s | 11.75 | reference |
| **LazyLayer (exact backprop, layer offloading)** | **0.378 GB** | 34.6 s | **11.75 (Δ 0.0)** | 3.8× less GPU, identical quality, 1.87× slower |
| ForwardStack (no backprop, local objectives) | 0.506 GB | 18.5 s | 19.73 | memory saved, quality destroyed |
| QAT 1-bit training (BitNet-style STE) | 1.67 GB | 18.9 s | 12.23 | model 24.6× smaller on disk, training memory *not* saved (Adam states dominate) |

### 3.2 Scale proof — 806M parameters, 300 steps

- Model: 64 layers, 1,024 hidden, 16 heads, 806,424,576 params.
- Normal training: **out of memory** — could not start on the 16 GB card.
- LazyLayer: **0.544 GB peak GPU**, 3,999.6 s (66.7 min), loss 4.3899 → 2.4913, val perplexity **12.13**, 136 layer loads/step.
- Honest footnote for publication: the trained weights file from this run came back empty (0 bytes), so this specific model cannot be sampled. The training measurements stand; a re-run with in-run generation is the fix, and is exactly what the 2B runs now do.

### 3.3 Storage format — text vs binary (2.015B model: 40 layers, 2,048 hidden, 16 heads)

| Storage | Size on disk | Initial save | Per step | Peak GPU | Outcome |
|---|---:|---:|---:|---:|---|
| Plain text (`.9g`, lossless) | 27.82 GB | ~71 min | ~105 min (step 0 measured) | ~1 GB class | Loop proven at step 0, then CPU-RAM OOM in step 1; 20 steps would need ~35 h |
| **Binary fp32** | **8.059 GB** | **26 s** | **~100 s** | **1.046 GB** | 100 steps in 2.79 h (~63× faster per step than text) |
| Binary bf16 plain rounding (v7) | 4.03 GB | — | ~82 s avg (8,195.7 s / 100) | 1.046 GB | 100 steps, val ppl 19.55 |
| Binary bf16 stochastic rounding (v8) | 4.03 GB | — | ~88 s avg (8,781.4 s / 100) | 1.046 GB | 100 steps, val ppl 19.24 |

Text storage deserves its sentence in the paper: it is *provably lossless* (Δppl exactly 0.0, activation function round-trips) and human-readable, and it is still the wrong format at scale — parsing, not the disk, is the cost. Binary loads straight into memory; that one change is worth ~63× per step.

### 3.4 The three-way storage comparison (same seed, same everything, one change each) — completed 16–17 Dec

| Run | Weight storage | Adam states | Question it answers | Result |
|---|---|---|---|---|
| v6 | binary fp32 (8.06 GB) | bf16 | Does fixing Adam precision give clean learning at 2B? | **Yes.** 100/100 steps, 9,259.2 s (2.57 h), step loss 4.3826 → 2.9304, first-20/last-20 avg loss 5.5963 → 2.9680, val ppl **19.52**, peak 1.046 GB |
| v7 | binary bf16, plain rounding (4.03 GB) | bf16 | What does halving storage cost when small updates can round away? | **Almost nothing at 100 steps.** 100/100 steps, 8,195.7 s (2.28 h), first-20/last-20 avg loss 5.5653 → 2.9511, val ppl **19.55**, peak 1.046 GB |
| v8 | binary bf16, stochastic rounding (4.03 GB) | bf16 | Does stochastic write-back recover what plain rounding swallows? | **Best val ppl of the three.** 100/100 steps, 8,781.4 s (2.44 h), step loss 4.3826 → 2.9136, first-20/last-20 avg loss 5.5932 → 2.9598, val ppl **19.24**, peak 1.046 GB, bf16 round-trip exact |

Pre-measured motivation for v8 (simulation, before any run): plain bf16 rounding swallows 53% of small (1e-4-scale) updates at typical weight scale, LayerNorm weights at 1.0 never move at all, and ~23% of weights would never change over 100 steps. Stochastic rounding realised 99.7–100.2% of intended updates, with only 0.5% of weights never moving. Whether that difference shows in the loss curve is what v7 vs v8 measures.

Step losses logged every 10 steps (v6 and v8 kernel logs; the v7 kernel log was not fetched locally, so v7 appears above only through its result JSON — fetch it before publishing a three-curve plot):

| Step | v6 fp32 | v8 bf16 stochastic |
|---:|---:|---:|
| 0 | 4.3826 | 4.3826 |
| 10 | 3.7147 | 3.7152 |
| 20 | 3.5001 | 3.4953 |
| 30 | 3.4441 | 3.4438 |
| 40 | 3.3070 | 3.3071 |
| 50 | 3.2703 | 3.2702 |
| 60 | 3.2462 | 3.2452 |
| 70 | 3.1830 | 3.1807 |
| 80 | 2.9735 | 2.9719 |
| 90 | 2.9050 | 2.8940 |
| 99 | 2.9304 | 2.9136 |

Honest reading: the v6 and v8 training-loss curves are nearly identical step by step; v8's advantage shows in validation perplexity (19.24 vs 19.52), on a single seed with no variance estimate. That is consistent with stochastic rounding helping, and it is not yet proof that it generally beats fp32 storage — say exactly that, no more.

### 3.5 It learns to talk — 170M model, 877 steps (19 Dec)

Same method, TinyStories + Simple Wikipedia mix, 170.4M params (24 layers, d768), batch 128:

- Loss **4.64 → 1.04**, val perplexity **3.07**, 877/3,000 steps inside a 5-hour guard
- Train peak GPU **2.294 GB**; step profile 20.5 s/step (backward 57%, forward 27%, optimizer 15%, disk I/O 16% inside those phases)
- Generation verbatim: "Once upon a time, there was a little boy named Timmy. Timmy loved to play outside in the park with his friends..."
- Honest limit: knowledge prompts still loop ("The Earth is a state in the state of the state...") — stories learned, facts not yet. At 150M scale normal training also fits (~2.72 GB + activations), so this run proves learning quality/iteration, not memory saving; the memory proof is at 2B.

### 3.6 Compression (smallbite) — measured, reloaded, verified (19 Dec)

- **2B (198-step checkpoint):** 653.59 MB, 2.595 bits/weight, **6.17× smaller**; val ppl 9.44 → 9.55 compressed → **9.26** after scale fine-tune, reloaded artifact verified at 9.26. Generation still degenerate — undertraining, not compression.
- **150M (877-step):** 56.1 MB, 2.63 bits/weight, **6.08× smaller** than 340.94 MB bf16; val ppl 3.07 → 4.54 → **3.30** after scale fine-tune, reloaded verified. Compressed generation stays readable (Lily story).
- Weights + artifact on Hugging Face (Uchiha80971/darklearn-150m, 37 files), flipped public 19 Dec and linked from the darklearn GitHub README (commit 7f1c557b). PC run passed 19 Dec 22:37 IST on a GTX 1660 SUPER (SHA-256 match, step 877, readable story, knowledge prompts loop matching Kaggle) — first outside-Kaggle proof. Not downloaded back or run in the author's VM (no torch there).

### 3.7 Controlled comparison at 472.8M — parity proven (19 Dec)

Normal training vs our method, identical init and identical 1,000 batches/order, batch 8, pre-registered parity gate |Δloss| ≤ 0.05 on train tail-100 and validation:

| Arm | Val perplexity | Peak VRAM | s/step |
|---|---:|---:|---:|
| Normal fp32 | 7.23 | 9.964 GB | 1.819 |
| **Our method** | **7.25** | **2.321 GB** | 15.513 |

- **Parity gate passed:** Δ tail-100 loss 0.004, Δ val loss 0.003, both far inside 0.05. Same learning, **4.29× less memory**, **8.53× slower** per step.
- Generation degenerate in *both* arms at 1,000 steps/batch 8 — parity includes that; this section proves learning equivalence and memory, not text quality.
- This is the publishable core result alongside §3.1's exact Δppl = 0.0 at small scale: exact at small scale, parity within a pre-registered gate at 472.8M.

### 3.8 Sliding-window prefetch (1 vs 2 vs 3 resident layers) — speed measured, exactness gate FAILED (20 Dec)

Resident window 1 vs 2 vs 3, identical setup, quality gate: per-step loss matches window 1 within 1e-4.

| Window | Peak VRAM | Speed vs w1 | Wait-for-load |
|---|---:|---:|---:|
| 1 layer | 0.631 GB | 1.000× | 1.058 s |
| 2 layers | 0.631 GB | 1.024× | **0.067 s** |
| 3 layers | 0.631 GB | 1.029× | 0.075 s |

- **Prefetch works as designed:** wait-for-load fell 1.058 s → 0.067 s at identical peak memory. Total speedup is small (1.024×/1.029×) because loading was only ~14% of step time at this scale; compute dominates. Say exactly that — no large time claim.
- **Quality gate FAILED:** max loss difference 0.014118 vs the 1e-4 threshold. Window exactness is therefore **not claimed**. Losses were identical for 8 steps, then drifted smoothly from ~1e-6; the notebook never enables deterministic GPU kernels, so atomic embedding-gradient nondeterminism is the leading hypothesis (not yet proven). A deterministic-kernels window-1-vs-2 rerun (~16 min) would settle prefetch-race vs GPU nondeterminism; awaiting author's go-ahead, not yet run.
- 1-layer remains the frozen publication headline; the window is the optional speed version measured against it.

### 3.9 Ongoing (not a result yet)

A new ~2B general model — author's own architecture, method and datasets (TinyStories + Simple Wikipedia scaled up), no external architecture/weights/datasets — began training 20 Dec. Smoke passed (train peak 7.152 GB, eval 8.517 GB, ~107 s/step, resume loss diff 0.0); session 1 finished at step 275/3,000 (loss tail-20 5.267, val ppl 251.5) and session 2 finished at step 562/3,000 (loss tail-20 4.9133, val ppl 167.79, train peak 7.152 GB, eval peak 8.517 GB, generation still degenerate/looping — expected this early). Session 3 is waiting on the weekly free-GPU quota. ~104 GPU-hours total estimated on free quota. No quality claim until milestones land.


## 4. Why the GPU number is so small — and where the real wall is

Peak VRAM is roughly *one layer + activations*, so it grows with layer **width**, not with total depth or parameter count. That is why 806M → 0.544 GB and 2.015B → 1.046 GB, and why the 10B projection is ~2.5 GB VRAM (projected, not measured).

The cost moves elsewhere, and the paper must say so plainly:

- **Time:** every step moves the whole model through the GPU multiple times (132 loads/step at 2B). At small batch sizes this is ~1.87× slower than normal training (measured); the transfer cost is fixed per step while compute grows with batch, so larger batches amortise it — projected, not yet measured.
- **CPU RAM:** Adam states + gradients for 2B params are ~24 GB in fp32 — this, not VRAM, killed the text-format 2B run. Halving state precision (bf16) is what makes 2B fit, and is the main obstacle at 10B on a ~30 GB-RAM machine.
- **Disk:** 8.06 GB (fp32) or 4.03 GB (bf16) of layer files at 2B; ~40 GB projected at 10B in fp32 binary.
- **Total compute is unchanged.** This method does not make training a good 10B model fast or cheap in FLOPs; it makes it *fit* on small hardware. A Chinchilla-scale 10B pretrain is still ~48 years of free Kaggle quota. Anyone claiming otherwise is selling something.

## 5. Failures, reported honestly (keep this section — it is what makes the rest credible)

1. **ForwardStack (no backprop):** 0.506 GB peak but perplexity 19.73 vs 11.75 baseline; deeper blocks learned nothing extra (per-block local ppl flat ~14.5 → 14.4). Removing backprop is not the way.
2. **1-bit QAT training:** saved model 24.6× smaller, training peak *higher* than baseline (1.67 vs 1.446 GB). Compressing weights does not compress Adam.
3. **Text storage at 2B:** exact, and ~105 min/step with a CPU-RAM OOM in step 1. Lossless ≠ viable.
4. **v5 divergence (the important one):** binary storage worked perfectly — step-0 loss 4.3826, identical to the text run, proving the files hold the weights correctly — then loss exploded to ~346 by step 10 and generation collapsed to semicolons. Cause: fp16 Adam states. Adam's second-moment values are smaller than fp16 can represent; they underflow to exactly zero and updates explode. A pre-flight simulation for v6 confirmed it: a 1e-8 moment survives in bf16, flushes to zero in fp16, and over 20 small-gradient steps the fp16 version overshoots 2.7× with moments pinned at zero. Storage was innocent; optimizer precision broke it. v6 changed exactly that one thing, and the loss then walked down cleanly (4.3826 → 2.9304) — confirming the diagnosis.
5. **Engineering bugs en route** (appendix material): a loader that scanned only leading header lines, a CPU/GPU device mismatch in the exactness check, a freed-layer reload bug, and a watcher process that died in a VM reboot. Each cost a run; each is documented in the notebooks. A results file once said "passed" for a diverged run because its criterion compared against an exploded start — we do not call that a pass, and the publication criteria now require inspecting the actual loss curve.

## 6. Generation test

All twelve samples, verbatim from the result files (prompts "To be or not to be", "The king said", "Once upon a time", "ROMEO:", 120 tokens each). They are degenerate — repeated "t" / "the" — in every arm. 100 character-level steps is not enough training to write; these samples prove the trained model exists and generates, nothing more. Do not cherry-pick.

**v6 — fp32 storage, val ppl 19.52**

- `To be or not to be t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t`
- `The king said t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t te `
- `Once upon a time t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t`
- `ROMEO: t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t`

**v7 — bf16 plain rounding, val ppl 19.55**

- `To be or not to be t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t`
- `The king said t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t te `
- `Once upon a time the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the`
- `ROMEO: t te the the the the the the the the the the the the the the the the the the the the the the the the the the the the th`

**v8 — bf16 stochastic rounding, val ppl 19.24**

- `To be or not to be t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t`
- `The king said t t the t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t`
- `Once upon a time t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t`
- `ROMEO: t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t`


## 7. Prior work — cite it, claim only what is ours

Layer offloading itself is **not new**, and the paper must open this section, not bury it:

- **Microsoft L2L (2020, arXiv:2002.05645)** trained with one layer on GPU at a time, model on CPU, fitting 50B parameters on a 16 GB V100. This is the closest prior work and must be cited prominently. 
- **ZeRO-Offload (2021)** offloads optimizer states to CPU (13B on one 32 GB GPU).
- **vDNN (2016)** released layer memory during training.
- **Hinton, Forward-Forward (2022)** inspired the ForwardStack arm that failed here.
- **Samsung LittleBit (NeurIPS 2025)** motivated the compression-during-training question that started this work; no Samsung code was used.
- Relatives of the (untested) growth rule: Graves' Adaptive Computation Time (2016), BranchyNet, DeeBERT, PABEE.

What this work can honestly claim as its own:

1. A **measured exactness proof** at small scale (Δppl = 0.0, twice, including through plain-text storage) for a sliding-window, disk-backed, exact-backprop design — on free hardware, end to end, with all code and notebooks open.
2. **Measured scale points** on a free 16 GB T4: 806M trained in 0.544 GB where normal training OOMs; 2.015B full loop at 1.046 GB, ~100 s/step with binary storage.
3. A **controlled storage-format study** (text vs binary fp32 vs bf16 plain vs bf16 stochastic rounding) with one variable changed at a time, including the fp16-Adam underflow failure and its bf16 fix.
4. The **growth rule** as a stated, testable hypothesis (not a result).

What it cannot claim: inventing layer offloading, training a good model, or making large-model training cheap in time/compute.

## 8. Limitations

- Character-level toy models on TinyShakespeare, ≤300 steps. Nothing here measures model quality at real scale, real data, or real sequence lengths.
- Single GPU type (Kaggle T4), single seed per arm. No variance estimates yet.
- No head-to-head against L2L/ZeRO-Offload implementations; comparisons to prior work are from their papers, not re-measured.
- Speed penalty measured only at small batch; the amortisation claim is arithmetic, not measurement.
- 10B figures are projections from measured per-layer costs. The CPU-RAM wall at 10B is real and unsolved in this work.
- Weights from the 806M run did not survive (empty file); that model cannot be sampled or released.

## 9. Publication notes and open items

Published 21 December 2026 on GitHub (UchihaTheGOD/darklearn, PAPER.md) and Hugging Face (Uchiha80971/darklearn-150m) with the author's go-ahead. Open items, stated plainly:

1. Deterministic-kernels window-1-vs-2 rerun (~16 min) to settle whether the §3.8 exactness-gate failure is GPU atomic nondeterminism or a prefetch race — not yet run; window exactness remains unclaimed until it passes.
2. The v7 kernel log was not fetched locally; v7 numbers come from its result JSON only, so no three-curve loss plot is published.
3. No licence has been chosen for code in the repository yet; this report's text may be quoted with attribution to Gaurav Singh Bisht.
4. The ongoing ~2B general run (§3.9) will be reported at its milestones; no quality claim is made for it here.

## 10. Headlines — honest versions only

- ✅ "2-billion-parameter model trained in 1 GB of VRAM on a free GPU, with full backpropagation — loss fell from 4.3826 to 2.9304" *(v6, measured)*
- ✅ "Normal training couldn't start on this card. Ours peaked at 1.046 GB."
- ❌ "New method invented" — L2L did the core idea in 2020; we cite it.
- ❌ "Train 10B at home" — projected VRAM fits, CPU RAM and time do not, yet.
- ❌ Anything with "smart", "breakthrough" or "revolutionary".

### Short pitch (for a post)

> I trained a 2.015B-parameter transformer from scratch on a free Kaggle T4. Normal training runs out of memory on that 16 GB card before it starts; mine peaked at 1.046 GB of VRAM. The trick is unglamorous: only one layer lives on the GPU at a time, the rest sit as binary files on disk, and each layer is brought back front-to-back when backpropagation needs it — so backprop stays exact (measured Δperplexity = 0.0 against normal training at small scale). Layer offloading itself isn't new (Microsoft's L2L, 2020); what's here is an open, measured, end-to-end version on free hardware, including the failures: no-backprop training destroying quality, text-file storage being exact but 63× slower, and fp16 Adam states silently diverging a 2B run. Code and findings: https://github.com/UchihaTheGOD/darklearn — model: https://huggingface.co/Uchiha80971/darklearn-150m

---

*Sources: result JSONs and kernel logs from the Kaggle runs named in each section (littlebit, forwardstack, lazylayer, poc1b, disktext, poc2b v5/v6/v7/v8, method-150m, smallbite-150m, comparison-500m, window-proof-150m, darklearn-2b), read and cross-checked 16–21 Dec 2026. The v7 kernel log is not present locally; v7 numbers come from its result JSON only.*
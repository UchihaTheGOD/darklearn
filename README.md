# Layer-to-Layer Activation Method

**Train a large model on a small GPU — one layer at a time.**

By Gaurav Singh Bisht.

## What it does

Normal training keeps the whole model on the GPU at once: every layer's
weights, every gradient, and every optimizer state. That is why large models
need large GPUs, and why a small GPU cannot train them at all — it runs out of
memory before training even starts.

This method trains the same model with **only one layer on the GPU at any
moment**. Everything else lives off the GPU, on CPU and disk.

Measured result: a **2.015-billion-parameter model with full backpropagation
trained in 1.046 GB of VRAM**. A 0.81B model trained in 0.544 GB, in a setup
where normal training ran out of memory and could not start.

## How it works

1. **Layers live off-GPU.** Weights are stored on disk in bf16 (half the
   size of fp32). The GPU never holds the full model.
2. **Forward pass, layer by layer.** Load layer 1 onto the GPU, run it, drop
   it. Load layer 2, run it, drop it. And so on to the last layer. Each
   layer's activation (its output) is kept; the layer itself is not.
3. **Backward pass, in reverse.** Backpropagation walks backwards: re-load
   the last layer, compute its gradients, update it, drop it. Then the layer
   before it, all the way back to the first layer.
4. **Updates write back.** After a layer is updated, its new weights are
   saved back to storage using stochastic rounding, so small updates are not
   lost when weights are stored in bf16. Optimizer states are bf16 too.
5. **Exact backpropagation.** This is not an approximation and not
   layer-wise local training. The gradients are the same gradients normal
   training computes — only the memory layout is different. In a controlled
   test, the trained model's perplexity was identical to the normal-training
   baseline: **11.75 vs 11.75, difference 0.0**.

## Measured results

All runs on a free Kaggle T4 GPU.

| Test | Result | Peak GPU memory |
|---|---|---|
| 10.7M model, controlled vs normal training | Perplexity 11.75 = baseline exactly | 0.378 GB (normal: 1.446 GB) |
| 0.81B model, 300 steps | Val perplexity 12.13; normal training OOM | 0.544 GB |
| 2.015B model, 100 steps | Loss 4.3826 → 2.9136, val perplexity 19.24 | 1.046 GB |

The 2B model's weights take 4.03 GB on disk in bf16 storage.

## Honest limits

- **It trades time for memory.** Layers stream in and out every step, so
  each step is slower than normal training. What you save is VRAM, not time.
- **100 steps proves learning, not a finished model.** The loss walks down
  cleanly, but generation after only 100 steps is still degenerate. A longer
  run is in progress.
- **Storage precision matters.** fp16 optimizer states underflow to zero and
  training diverges; bf16 works. Plain bf16 rounding swallows small weight
  updates; stochastic rounding fixes that (val perplexity 19.24 vs 19.55).
- **Prior work exists.** Microsoft's L2L (2020) streamed one layer at a time
  and fit a 50B model on a 16 GB GPU; ZeRO-Offload and vDNN are related. Our
  part is the exact-backprop proof measured identical to baseline, the
  sliding-window forward/backward design, bf16 stochastic-rounding storage,
  and the measured numbers above.

## Status

Active research. Current budget: **maximum 10 GB VRAM** — the 2B proof above
uses about 1 GB. A longer 2B run (350 steps on simple-story data, to check
simple generation) is in progress.

---

This repository previously held *darklearn*, a pure-Python training library
built over 32 days. That version is preserved on the
[`obsolete`](https://github.com/UchihaTheGOD/darklearn/tree/obsolete) branch
and is no longer developed. This repo is now only about the layer-to-layer
activation method.

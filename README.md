# GPT-2 experiments on FineWeb-Edu

Minimal, vanilla GPT-2 training pipeline (nanoGPT style) with per-run experiment
logging. Used to check what RoPE, RMSNorm and SwiGLU each do at a matched
parameter count.

## tl;dr results

29 runs, 3 sizes (3.2M / 10.6M / 25M non-emb params), FineWeb-Edu, single 3090.
Every variant is parameter-matched to the baseline (within 2%) and got its own
LR sweep.

![val loss vs compute](experiments/figures/scaling.png)

| arch (10.6M) | Δ val loss |
|--------------|------------|
| rope         | −0.052     |
| rmsnorm      | −0.004     |
| swiglu       | −0.012     |
| all three    | −0.070     |

RoPE helps most (ppl 47.4→45.0). RMSNorm ~neutral, SwiGLU small. All three
combined stays below baseline at every size (−0.24 / −0.07 / −0.05), so the gain
shrinks as the model grows. MFU goes 64% → 72% → 77% as the model grows (bigger
matmuls → better tensor-core use).

One seed per run, so differences around 0.01 can be noise. All settings and
numbers are in [experiments/README.md](experiments/README.md).

## Files

| file                 | purpose                                                        |
|----------------------|----------------------------------------------------------------|
| `model.py`           | GPT-2 model (`GPTConfig`, `GPT`) + `flops_per_token`           |
| `data.py`            | `DataLoaderLite` — reads a flat uint16 token memmap            |
| `prepare_fineweb.py` | one-time tokenization of FineWeb-Edu into `train.bin`/`val.bin`|
| `metrics.py`         | `RunLogger` + GPU peak-TFLOPS table (MFU)                      |
| `train.py`           | training loop: logs val loss / perplexity / throughput / MFU  |
| `plot.py`            | plot & compare metrics across runs                            |
| `sample.py`          | generate text from a checkpoint                               |
| `test_variants.py`   | RoPE unit tests + variant param-matching checks               |
| `analyze_scaling.py` | plot val loss vs compute (6·N·D) + baseline-vs-variant verdict |

## 1. Prepare data (one time)

Streams the FineWeb-Edu 10B sample (no full download) and writes uint16 memmaps:

```bash
python prepare_fineweb.py --out-dir data/fineweb_edu \
    --train-tokens 100_000_000 --val-tokens 1_000_000
```

Produces `data/fineweb_edu/train.bin` (~200 MB) and `val.bin`.

## 2. Train / run experiments (~45M-param default)

```bash
python train.py --data-dir data/fineweb_edu --max-steps 2000
```

Each run writes a self-describing directory `out/<run-name>/`:

| file            | contents                                                          |
|-----------------|------------------------------------------------------------------|
| `config.json`   | hyperparameters + params, flops/token, device, peak TFLOPS       |
| `metrics.jsonl` | one row per event, `kind` = `"train"` or `"eval"` (see below)     |
| `summary.json`  | best/last val loss & perplexity, mean throughput & MFU, wall time|
| `ckpt.pt`       | model + optimizer + dataloader state (for resume)                |

`metrics.jsonl` schema (flat, loads straight into pandas):

- `kind="eval"` → `step, val_loss, perplexity`
- `kind="train"` → `step, train_loss, lr, grad_norm, dt_ms, tok_per_sec, mfu`

```python
import pandas as pd
df = pd.read_json("out/<run-name>/metrics.jsonl", lines=True)
```

Notes:
- `--run-name` defaults to a string derived from the config (e.g.
  `L6_H8_E512_T1024_bs524288_lr0.0006`), so different configs land in different
  directories automatically. Pass `--run-name` to override (e.g. for seed sweeps).
- **MFU** needs the hardware peak: it's autodetected for common GPUs
  (A100/H100/V100/L40S/4090/...). For an unknown card pass `--peak-tflops <dense bf16 TFLOPS>`.
- Device autodetected (cuda → mps → cpu); bf16 autocast on CUDA.

Resume a run (reuses the same run dir, appends to its metrics):

```bash
python train.py --data-dir data/fineweb_edu --run-name <run-name> --resume
```

## 3. Architecture variants

Three modern variants are toggleable config flags (not forks), each
parameter-matched to the baseline so comparisons are fair:

| flag        | change                                  | Δ params |
|-------------|-----------------------------------------|----------|
| `--rope`    | rotary pos emb, drops learned `wpe`     | −1.16%   |
| `--rmsnorm` | RMSNorm instead of LayerNorm            | −0.01%   |
| `--swiglu`  | SwiGLU MLP, hidden = 8/3·n_embd         | −0.47%   |

Flags compose, and the run name is tagged automatically:

```bash
python train.py --data-dir data/fineweb_edu --rope --rmsnorm --swiglu
# -> out/L6_H8_E512_T1024_bs524288_lr0.0006_rope_rms_swiglu/
```

**Always run the tests before trusting a variant in a full run:**

```bash
python test_variants.py        # or: pytest test_variants.py
```

It unit-tests RoPE in isolation (identity at position 0, known rotation, norm
preservation, and the relative-position dot-product property — a subtly wrong
RoPE fails here) and asserts every variant's total params stay within 2% of
baseline.

## 4. Plot & compare runs

```bash
python plot.py --all out --out compare.png        # every run under out/
python plot.py out/runA out/runB --out cmp.png    # specific runs
```

Draws val loss, perplexity, throughput and MFU vs step (one line per run) and
prints the per-run `summary.json` as a table.

## 5. Scaling study (size sweep)

Train baseline and the best variant at 3 sizes (3.2M / 10.6M / 25.2M non-embedding
params) near their compute-optimal token budgets, then compare on a compute axis.
Sweep a few LRs, then analyze:

```bash
python analyze_scaling.py --out-dir out --out scaling.png
```

For each (size, variant) it keeps the **best-LR** run (lowest val loss), plots
final val loss vs compute `C = 6·N·D` on **log-log** (best-LR frontier as bold
lines, the full LR sweep as faint points), and prints a per-size verdict on
whether the variant sits below baseline. `N` = non-embedding params, `D` = tokens
trained (from `summary.json`).

## 6. Sample

```bash
python sample.py --ckpt out/<run-name>/ckpt.pt --prompt "The history of" --num 3
```

## Profiling

One profiled run of the training loop: 8 layers / 512d / 8 heads, T=1024,
524,288 tokens per optimizer step, bf16 autocast, torch.compile, RTX 3090.
Measured with torch.profiler and Nsight Systems over 50 optimizer steps, after
10 un-profiled warm-up steps.

- **The loop is GPU-bound.** A kernel is running 99.4% of the time. Forward is
  31% of a step and backward 68%; data loading and the optimizer together are
  under 0.3%.
- **39% of GPU time is the output projection and the loss.** The three
  `lm_head` matmuls (one forward, two backward) take 32% and the
  log-softmax / NLL kernels 7%. This is why `flops_per_token` counts the tied
  output matrix.
- **Micro-batch experiment.** With the tokens per step unchanged, micro-batch
  32×1024 with 16 accumulation steps reaches 162,915 tok/s against 154,130
  tok/s for 16×1024 with 32 accumulation steps (+5.7%; step time 3,402 →
  3,218 ms; MFU 77% → 82%). Peak GPU memory roughly doubles, from 8.7 GB to
  16.8 GB. Evaluation uses the same micro-batch, so at 32×1024 the 50 eval
  batches need more tokens than a 1M-token `val.bin` holds and start to
  repeat. This is a measurement only; the default settings are unchanged.

## env

Single RTX 3090, bf16 autocast, torch.compile, tiktoken gpt2 BPE, FineWeb-Edu
streamed from HF.


# GPT-2 experiments on FineWeb-Edu (Summary created with LLM)

Minimal, vanilla GPT-2 training pipeline (nanoGPT style) with per-run experiment
logging. Refactored into:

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

| flag         | change                                              | vs baseline params |
|--------------|-----------------------------------------------------|--------------------|
| `--rope`     | rotary position embeddings (drops learned `wpe`)    | −1.16%             |
| `--rmsnorm`  | RMSNorm instead of LayerNorm                        | −0.01%             |
| `--swiglu`   | gated SwiGLU MLP, hidden shrunk to 8/3·n_embd       | −0.47%             |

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

## 5. Sample

```bash
python sample.py --ckpt out/<run-name>/ckpt.pt --prompt "The history of" --num 3
```

## Notes

- Default model: `n_layer=6, n_head=8, n_embd=512, block_size=1024` (~45M params).
- `--total-batch-size` is the tokens-per-optimizer-step; gradient accumulation is
  derived from it and `--batch-size * --block-size`.

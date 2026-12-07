# settings + results

All on one RTX 3090, bf16 autocast, torch.compile, FineWeb-Edu. Only model size,
variant, and LR change between runs; everything else fixed.

## fixed setup

- tokenizer: tiktoken gpt2 (vocab 50304, padded)
- context: 512
- optimizer: AdamW (fused), betas (0.9, 0.95), wd 0.1 (2D params only), grad clip 1.0
- schedule: cosine + warmup, min lr = 0.1 × peak
- effective batch: 98,304 tokens/step (micro-batch per size, grad-accum to match)
- MFU peak: 71.1 TFLOPS (3090 bf16/fp32-accum)

sizes + budgets (roughly Chinchilla ~20 tok/param where it fit):

| label | L | H | E   | non-emb N | tokens | steps  |
|-------|---|---|-----|-----------|--------|--------|
| small | 4 | 4 | 256 | 3.2M      | ~100M  | 1016   |
| mid   | 6 | 6 | 384 | 10.6M     | ~492M  | 5000   |
| large | 8 | 8 | 512 | 25.2M     | ~1.2B  | 12206  |

MFU = flops/token × tok/s / peak, flops/token = 6·N_nonemb + 6·E·V + 12·L·H·Q·T
(6·E·V is the output projection, V = vocab).

## LR sweep — baseline (mid)

best val @ step 4999:

| lr    | val  | ppl  |
|-------|------|------|
| 3e-4  | 4.26 | 70.9 |
| 1e-3  | 3.96 | 52.7 |
| 3e-3  | 3.86 | 47.4 |
| 6e-3  | 3.86 | 47.5 |
| 1e-2  | 3.87 | 48.0 |

flat from 3e-3 up. went with 6e-3. each variant got its own sweep, reported at its
best LR below.

## ablations (mid, 10.6M, ~492M tok)

| arch     | best lr | val    | ppl  | tok/s  | mfu  | Δval    |
|----------|---------|--------|------|--------|------|---------|
| baseline | 3e-3    | 3.859  | 47.4 | 2.62e5 | .715 | —       |
| rope     | 6e-3    | 3.808  | 45.0 | 2.58e5 | .705 | −0.052  |
| rmsnorm  | 6e-3    | 3.855  | 47.2 | 2.63e5 | .717 | −0.004  |
| swiglu   | 1e-2    | 3.847  | 46.9 | 2.66e5 | .725 | −0.012  |
| combined | 6e-3    | 3.789  | 44.2 | 2.62e5 | .714 | −0.070  |

- rope is the clear win, basically free on throughput.
- rmsnorm neutral on loss. (was ~9% slower before I added --compile — that was an
  un-fused norm, fixed once compiled.)
- swiglu small gain, likes a higher lr (1e-2).
- combined best, but it's mostly rope + a bit of swiglu; rmsnorm adds ~nothing to
  loss.

differences are small at this scale — scaling sweep below checks if it holds.

## scaling (best-LR run per size+arch)

C = 6·N·D.

| arch     | size  | N     | D    | C       | lr    | val   |
|----------|-------|-------|------|---------|-------|-------|
| baseline | small | 3.2M  | 100M | 1.90e15 | 7.3e-3| 4.662 |
| baseline | mid   | 10.6M | 492M | 3.14e16 | 3e-3  | 3.859 |
| baseline | large | 25.2M | 1.2B | 1.82e17 | 5.2e-3| 3.574 |
| combined | small | 3.2M  | 100M | 1.93e15 | 1e-2  | 4.426 |
| combined | mid   | 10.6M | 492M | 3.14e16 | 6e-3  | 3.789 |
| combined | large | 24.9M | 1.2B | 1.79e17 | 5.2e-3| 3.525 |

combined vs baseline (matched size): small −0.237, mid −0.070, large −0.049.
below baseline at all three sizes.

tok/s + MFU by size:

| size  | base tok/s | base mfu | comb tok/s | comb mfu |
|-------|------------|----------|------------|----------|
| small | 4.46e5     | .644     | 4.40e5     | .636     |
| mid   | 2.62e5     | .715     | 2.62e5     | .714     |
| large | 1.66e5     | .773     | 1.62e5     | .749     |

MFU climbs with size as expected (64% → 77%).

MFU convention (this table and the ablation table): flops/token include the output
projection, attention is counted as a dense T×T product, peak is 71.1 TFLOPS. tok/s
is the mean logged tok/s of the run at the lr given in the tables above, and MFU is
recomputed from it. earlier versions of this file reported 16–41% because the
estimate excluded the output projection; the per-run json files still hold the
values logged at the time.

## scaling fit

log10(loss) = a + b·log10(C):

- baseline: b = −0.0591, a = 1.5693
- combined: b = −0.0507, a = 1.4193

shared-slope (−0.0549) gain estimate: combined hits baseline loss at ~0.6× compute.
caveat: only 3 points per line and the small run is way shorter (1016 vs 12206
steps), so treat the 0.6× as a rough direction, not a real fitted law.

## notes

- forgot --compile on the first full round, had to redo some of the runs. rmsnorm looked
  slow purely because the norm wasn't fused
- large+combined diverged at lr 1e-2 (val 4.67); used the 5.2e-3 run. analyze
  script always takes best-LR per cell so it's not in the plots
- todo: maybe a 4th size, seeds for error bars

"""
This files sets up experiment logging for training runs

Each run has its  own directory ans contains the following:
- config.json: hyperparameters + derived facts (params, flops/token, device, ....)
- metrics.jsonl: one JSON object per logged event (kind = "train" or "eval")
- summary.json: best/last metrics + mean throughput/MFU, refreshed during the run

The JSONL schema is flat and stable so it loads directly into pandas:
    df = pd.read_json("out/<run>/metrics.jsonl", lines=True)
"""

import os
import json
import math
import time
from datetime import datetime

#Approx figures for bf16/fp32 tensor-core peak TFLOPS for common GPUs
GPU_PEAK_TFLOPS = {
    'A100': 312.0,
    'H100': 989.0,
    'H200': 989.0,
    'RTX 4090': 165.0,
    #71.1 is NVIDIA's published bf16 (fp32 accumulate) figure for the RTX 3090 at the
    #reference boost clock (GA102 whitepaper). This card measured about 83 TFLOPS on a
    #plain bf16 matmul, so a single kernel can run above the table value
    'RTX 3090': 71.1, 
}


def lookup_peak_tflops(device_name): #Match peak-TFLOPS estimate for GPU card
    for key, val in GPU_PEAK_TFLOPS.items():
        if key in device_name:
            return val #Values from spec sheet for BF16 and FP32 accum (Pytorch autocast uses FP32 accum)
    return None


def perplexity(loss):
    return math.exp(loss) if loss < 700 else float('inf')


class RunLogger:
    #Log config, per-step metrics and a summary for a single run

    def __init__(self, run_dir, resume=False):
        self.run_dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        self.config_path = os.path.join(run_dir, 'config.json')
        self.metrics_path = os.path.join(run_dir, 'metrics.jsonl')
        self.summary_path = os.path.join(run_dir, 'summary.json')
        self.t_start = time.time()
        #accumulators for mean throughput / MFU
        self._tok_per_sec = []
        self._mfu = []

        #clear stale metrics 
        if not resume and os.path.exists(self.metrics_path):
            os.remove(self.metrics_path)

    def write_config(self, config):
        config = {'created': datetime.now().isoformat(timespec='seconds'), **config}
        with open(self.config_path, 'w') as f:
            json.dump(config, f, indent=2)

    def _append(self, record):
        with open(self.metrics_path, 'a') as f:
            f.write(json.dumps(record) + '\n')

    def record_train(self, step, train_loss, lr, grad_norm, dt_ms, tok_per_sec, mfu):
        self._tok_per_sec.append(tok_per_sec)
        if mfu is not None:
            self._mfu.append(mfu)
        self._append({
            'step': step, 'kind': 'train', 'train_loss': train_loss, 'lr': lr,
            'grad_norm': grad_norm, 'dt_ms': dt_ms,
            'tok_per_sec': tok_per_sec, 'mfu': mfu,
        })

    def record_eval(self, step, val_loss):
        ppl = perplexity(val_loss)
        self._append({'step': step, 'kind': 'eval',
                      'val_loss': val_loss, 'perplexity': ppl})
        return ppl

    def write_summary(self, step, best_val_loss, last_val_loss, total_tokens, status):
        mean = lambda xs: (sum(xs) / len(xs)) if xs else None
        summary = {
            'run_dir': self.run_dir,
            'status': status,
            'step': step,
            'best_val_loss': best_val_loss,
            'best_perplexity': perplexity(best_val_loss),
            'last_val_loss': last_val_loss,
            'last_perplexity': perplexity(last_val_loss),
            'mean_tok_per_sec': mean(self._tok_per_sec),
            'mean_mfu': mean(self._mfu),
            'total_tokens': total_tokens,
            'wall_time_s': time.time() - self.t_start,
        }
        with open(self.summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        return summary

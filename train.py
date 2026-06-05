"""
GPT-2 training loop with per-run experiment logging

Each run writes out-dir/run-name/ with config.json, metrics.jsonl
(val loss, perplexity, throughput, MFU) and summary.json. Resume reuses the
same run-name directory and checkpoint

Examples:
    #baseline run (run-name derived from config)
    python train.py --data-dir data/fineweb_edu

    #a config sweep entry with an explicit name
    python train.py --data-dir data/fineweb_edu --n-layer 8 --n-embd 640 --run-name big

    #resume that run
    python train.py --data-dir data/fineweb_edu --run-name big --resume
"""

import os
import math
import time
import argparse
from contextlib import nullcontext

import torch

from model import GPT, GPTConfig
from data import DataLoaderLite
from metrics import RunLogger, lookup_peak_tflops


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    # data / io
    p.add_argument('--data-dir', default='data/fineweb_edu')
    p.add_argument('--out-dir', default='out', help='base dir; each run lands in out-dir/<run-name>')
    p.add_argument('--run-name', default=None,
                   help='experiment id (default derived from config); also the resume target')
    p.add_argument('--resume', action='store_true', help='resume from the run dir checkpoint')
    # model
    p.add_argument('--n-layer', type=int, default=6)
<<<<<<< HEAD
    p.add_argument('--n-head', type=int, default=6)
    p.add_argument('--n-embd', type=int, default=384)
    p.add_argument('--block-size', type=int, default=512)
=======
    p.add_argument('--n-head', type=int, default=8)
    p.add_argument('--n-embd', type=int, default=512)
    p.add_argument('--block-size', type=int, default=1024)
    # architecture variants (toggleable, param-matched)
    p.add_argument('--rope', action='store_true', help='rotary position embeddings (replaces wpe)')
    p.add_argument('--rmsnorm', action='store_true', help='RMSNorm instead of LayerNorm')
    p.add_argument('--swiglu', action='store_true', help='SwiGLU MLP instead of GELU MLP')
>>>>>>> f95b1399d2d2aed6afdab24f8404e0b2def20dd2
    # optimization
    p.add_argument('--total-batch-size', type=int, default=98304,
                   help='tokens per optimizer step (uses grad accumulation)')
    p.add_argument('--batch-size', type=int, default=48, help='micro-batch (sequences)')
    p.add_argument('--max-steps', type=int, default=5000)
    p.add_argument('--max-lr', type=float, default=6e-4)
    p.add_argument('--min-lr-ratio', type=float, default=0.1)
    p.add_argument('--warmup-steps', type=int, default=500)
    p.add_argument('--weight-decay', type=float, default=0.1)
    p.add_argument('--grad-clip', type=float, default=1.0)
    # eval / logging / checkpointing
    p.add_argument('--eval-interval', type=int, default=100,
                   help='also the checkpoint cadence')
    p.add_argument('--eval-iters', type=int, default=50)
    p.add_argument('--log-interval', type=int, default=10)
    # misc
    p.add_argument('--device', default='cuda', help='cuda|mps|cpu (autodetected if unset)')
    p.add_argument('--seed', type=int, default=-1)
    p.add_argument('--compile', action='store_true', help='torch.compile the model')
    p.add_argument('--peak-tflops', type=float, default=None,
                   help='hardware peak TFLOPS for MFU (autodetected for known GPUs)')
    return p.parse_args()


def default_run_name(args):
    name = (f"L{args.n_layer}_H{args.n_head}_E{args.n_embd}_T{args.block_size}"
            f"_bs{args.total_batch_size}_lr{args.max_lr:g}")
    tags = [t for t, on in [('rope', args.rope), ('rms', args.rmsnorm),
                            ('swiglu', args.swiglu)] if on]
    return name + ('_' + '_'.join(tags) if tags else '')


def autodetect_device():
    if torch.cuda.is_available():
        return 'cuda'
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def make_lr_fn(max_lr, min_lr, warmup_steps, max_steps):
    def get_lr(it):
        if it < warmup_steps:
            return max_lr * (it + 1) / warmup_steps
        if it >= max_steps:
            return min_lr
        decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # 1 -> 0
        return min_lr + coeff * (max_lr - min_lr)
    return get_lr


@torch.no_grad()
def estimate_val_loss(model, val_loader, eval_iters, device, autocast_ctx):
    model.eval()
    val_loader.current_position = 0
    losses = torch.zeros(eval_iters)
    for i in range(eval_iters):
        x, y = val_loader.next_batch()
        x, y = x.to(device), y.to(device)
        with autocast_ctx:
            _, loss = model(x, y)
        losses[i] = loss.item()
    model.train()
    return losses.mean().item()


def main():
    args = parse_args()
    device = args.device or autodetect_device()

    torch.manual_seed(args.seed)
    if device == 'cuda':
        torch.cuda.manual_seed(args.seed)
        torch.set_float32_matmul_precision('high')

    # resolve hardware peak FLOPS for MFU
    peak_tflops = args.peak_tflops
    device_name = device
    if device == 'cuda':
        device_name = torch.cuda.get_device_name()
        if peak_tflops is None:
            peak_tflops = lookup_peak_tflops(device_name)
            if peak_tflops is None:
                print(f"WARNING: unknown GPU '{device_name}'; pass --peak-tflops for MFU")
    print(f"device: {device_name} | peak: "
          f"{f'{peak_tflops:.0f} TFLOPS' if peak_tflops else 'n/a (MFU disabled)'}")

    run_name = args.run_name or default_run_name(args)
    run_dir = os.path.join(args.out_dir, run_name)
    ckpt_path = os.path.join(run_dir, 'ckpt.pt')
    logger = RunLogger(run_dir, resume=args.resume)
    print(f"run dir: {run_dir}")

    # gradient accumulation to reach the desired tokens/step
    B, T = args.batch_size, args.block_size
    assert args.total_batch_size % (B * T) == 0, \
        "total-batch-size must be divisible by batch-size * block-size"
    grad_accum_steps = args.total_batch_size // (B * T)
    print(f"tokens/step: {args.total_batch_size:,} | micro-batch {B}x{T} "
          f"| grad-accum {grad_accum_steps}")

    train_loader = DataLoaderLite(os.path.join(args.data_dir, 'train.bin'), B, T)
    val_loader = DataLoaderLite(os.path.join(args.data_dir, 'val.bin'), B, T)

    config = GPTConfig(block_size=args.block_size, n_layer=args.n_layer,
                       n_head=args.n_head, n_embd=args.n_embd,
                       rope=args.rope, rmsnorm=args.rmsnorm, swiglu=args.swiglu)
    model = GPT(config).to(device)
    flops_per_token = model.flops_per_token()
    print(f"model parameters: {model.num_params() / 1e6:.1f}M (non-embedding)")

    logger.write_config({
        'run_name': run_name,
        'device': device,
        'device_name': device_name,
        'peak_tflops': peak_tflops,
        'model': config.__dict__,
        'n_params_non_embedding': model.num_params(non_embedding=True),
        'n_params_total': model.num_params(non_embedding=False),
        'flops_per_token': flops_per_token,
        'tokens_per_step': args.total_batch_size,
        'grad_accum_steps': grad_accum_steps,
        'batch_size': args.batch_size,
        'max_steps': args.max_steps,
        'max_lr': args.max_lr,
        'min_lr_ratio': args.min_lr_ratio,
        'warmup_steps': args.warmup_steps,
        'weight_decay': args.weight_decay,
        'grad_clip': args.grad_clip,
        'seed': args.seed,
        'args': vars(args),
    })

    optimizer = model.configure_optimizers(args.weight_decay, args.max_lr, device)
    get_lr = make_lr_fn(args.max_lr, args.max_lr * args.min_lr_ratio,
                        args.warmup_steps, args.max_steps)

    start_step = 0
    best_val = float('inf')
    if args.resume:
        assert os.path.exists(ckpt_path), f"no checkpoint to resume at {ckpt_path}"
        print(f"resuming from {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        train_loader.load_state_dict(ckpt['train_loader'])
        start_step = ckpt['step'] + 1
        best_val = ckpt.get('best_val', float('inf'))
        print(f"resumed at step {start_step}, best_val {best_val:.4f}")

    # compile after loading state so checkpoint keys stay clean
    if args.compile:
        model = torch.compile(model)

    # bf16 autocast on cuda; plain fp32 elsewhere (keeps mps/cpu portable)
    if device == 'cuda':
        autocast_ctx = torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    else:
        autocast_ctx = nullcontext()

    def save_checkpoint(step, val_loss):
        raw_model = model._orig_mod if hasattr(model, '_orig_mod') else model
        torch.save({
            'model': raw_model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'train_loader': train_loader.state_dict(),
            'config': config.__dict__,
            'step': step,
            'val_loss': val_loss,
            'best_val': best_val,
            'args': vars(args),
        }, ckpt_path)
        print(f"  saved checkpoint -> {ckpt_path} (step {step}, val {val_loss:.4f})")

    model.train()
    last_val_loss = float('nan')
    for step in range(start_step, args.max_steps):
        last_step = (step == args.max_steps - 1)

        # ---- evaluation ----
        if step % args.eval_interval == 0 or last_step:
            val_loss = estimate_val_loss(model, val_loader, args.eval_iters,
                                         device, autocast_ctx)
            last_val_loss = val_loss
            ppl = logger.record_eval(step, val_loss)
            print(f"step {step:5d} | val loss: {val_loss:.4f} | ppl: {ppl:.2f}")
            if val_loss < best_val:
                best_val = val_loss
            if step > start_step or last_step:
                save_checkpoint(step, val_loss)
            logger.write_summary(step, best_val, val_loss,
                                 (step + 1) * args.total_batch_size, 'running')

        # ---- training step (with gradient accumulation) ----
        t0 = time.time() #time pure training related section
        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(grad_accum_steps):
            x, y = train_loader.next_batch()
            x, y = x.to(device), y.to(device)
            with autocast_ctx:
                _, loss = model(x, y)
            loss = loss / grad_accum_steps
            loss_accum += loss.detach()
            loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        lr = get_lr(step)
        for g in optimizer.param_groups:
            g['lr'] = lr
        optimizer.step()

        if device == 'cuda':
            torch.cuda.synchronize()
        elif device == 'mps':
            torch.mps.synchronize()
        dt = (time.time() - t0)
        tok_per_sec = (B * T * grad_accum_steps) / dt
        mfu = (flops_per_token * tok_per_sec / (peak_tflops * 1e12)) if peak_tflops else None
        

        if step % args.log_interval == 0 or last_step:
            mfu_str = f"{mfu * 100:.1f}%" if mfu is not None else "n/a"
            print(f"step {step:5d} | loss: {loss_accum.item():.6f} | lr: {lr:.4e} "
                  f"| norm: {norm:.4f} | dt: {dt * 1000:.0f}ms "
                  f"| tok/s: {tok_per_sec:,.0f} | mfu: {mfu_str}")
            logger.record_train(step, loss_accum.item(), lr, float(norm),
                                dt * 1000, tok_per_sec, mfu)

    logger.write_summary(args.max_steps - 1, best_val, last_val_loss,
                         args.max_steps * args.total_batch_size, 'done')
    print(f"done. summary -> {os.path.join(run_dir, 'summary.json')}")


if __name__ == '__main__':
    main()

"""Generate text from a trained checkpoint.

Example:
    python sample.py --ckpt out/ckpt.pt --prompt "The history of" --num 3
"""

import argparse

import torch
from torch.nn import functional as F
import tiktoken

from model import GPT, GPTConfig


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', default='out/ckpt.pt')
    p.add_argument('--prompt', default='Hello, I am a language model,')
    p.add_argument('--num', type=int, default=3, help='number of samples')
    p.add_argument('--max-length', type=int, default=200)
    p.add_argument('--top-k', type=int, default=50)
    p.add_argument('--device', default=None)
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()


def autodetect_device():
    if torch.cuda.is_available():
        return 'cuda'
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def main():
    args = parse_args()
    device = args.device or autodetect_device()
    torch.manual_seed(args.seed)

    ckpt = torch.load(args.ckpt, map_location=device)
    config = GPTConfig(**ckpt['config'])
    model = GPT(config)
    model.load_state_dict(ckpt['model'])
    model.to(device).eval()
    print(f"loaded {args.ckpt} (step {ckpt.get('step')}, val {ckpt.get('val_loss')})")

    enc = tiktoken.get_encoding('gpt2')
    tokens = torch.tensor(enc.encode(args.prompt), dtype=torch.long)
    x = tokens.unsqueeze(0).repeat(args.num, 1).to(device)

    while x.size(1) < args.max_length:
        with torch.no_grad():
            logits, _ = model(x)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            topk_probs, topk_idx = torch.topk(probs, args.top_k, dim=-1)
            ix = torch.multinomial(topk_probs, 1)
            xcol = torch.gather(topk_idx, -1, ix)
            x = torch.cat((x, xcol), dim=1)

    for i in range(args.num):
        print('>', enc.decode(x[i, :args.max_length].tolist()))


if __name__ == '__main__':
    main()

"""One-time tokenization of FineWeb-Edu into flat uint16 memmaps.

Streams the FineWeb-Edu sample (no full download), encodes documents with the
GPT-2 tiktoken BPE (an <|endoftext|> token is prepended to each document), and
writes two files into the output directory:

    val.bin    - small held-out validation shard
    train.bin  - training tokens

GPT-2 token ids are < 50257, so they fit in uint16.

Example:
    python prepare_fineweb.py --train-tokens 100_000_000 --val-tokens 1_000_000
"""

import os
import argparse

import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out-dir', default='data/fineweb_edu',
                   help='where to write train.bin / val.bin')
    p.add_argument('--dataset', default='HuggingFaceFW/fineweb-edu')
    p.add_argument('--name', default='sample-10BT', help='dataset config name')
    p.add_argument('--train-tokens', type=int, default=100_000_000,
                   help='number of training tokens to write')
    p.add_argument('--val-tokens', type=int, default=1_000_000,
                   help='number of held-out validation tokens to write')
    p.add_argument('--doc-batch', type=int, default=1024,
                   help='documents per tiktoken batch encode')
    return p.parse_args()


def doc_token_chunks(dataset, name, batch_size, eot):
    """Stream documents and yield uint16 arrays of tokens, batch-encoded for speed."""
    enc = tiktoken.get_encoding('gpt2')
    ds = load_dataset(dataset, name=name, split='train', streaming=True) #load Huggingface dataset
    batch = []
    for doc in ds: #Cyvle through all documents in the dataset and tokenize them
        batch.append(doc['text'])
        if len(batch) >= batch_size:
            for ids in enc.encode_ordinary_batch(batch):
                yield np.array([eot] + ids, dtype=np.uint16)
            batch = []
    if batch:
        for ids in enc.encode_ordinary_batch(batch):
            yield np.array([eot] + ids, dtype=np.uint16)


def write_split(path, n_tokens, chunks):
    """Fill a preallocated uint16 memmap with exactly n_tokens from the chunk iterator."""
    arr = np.memmap(path, dtype=np.uint16, mode='w+', shape=(n_tokens,))
    idx = 0
    with tqdm(total=n_tokens, unit='tok', unit_scale=True, desc=os.path.basename(path)) as pbar:
        while idx < n_tokens:
            try:
                toks = next(chunks)
            except StopIteration:
                raise RuntimeError(
                    f"dataset exhausted after {idx:,} tokens, wanted {n_tokens:,}")
            take = min(len(toks), n_tokens - idx)
            arr[idx:idx + take] = toks[:take]
            idx += take
            pbar.update(take)
    arr.flush()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True) #If folder does not exist, create it

    enc = tiktoken.get_encoding('gpt2')
    eot = enc._special_tokens['<|endoftext|>']

    # single stream feeds both splits, so val and train never overlap
    chunks = doc_token_chunks(args.dataset, args.name, args.doc_batch, eot)

    val_path = os.path.join(args.out_dir, 'val.bin')
    train_path = os.path.join(args.out_dir, 'train.bin')

    print(f"writing {args.val_tokens:,} validation tokens -> {val_path}")
    write_split(val_path, args.val_tokens, chunks) #Write validation set from all chunks

    print(f"writing {args.train_tokens:,} training tokens -> {train_path}")
    write_split(train_path, args.train_tokens, chunks) #Write training set from all chunks

    print("Dataset has been loaded and processed")


if __name__ == '__main__':
    main()

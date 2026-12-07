"""
Tests for the architecture variants.

1. RoPE is unit-tested in isolation ( check if rotation correct, shapes/norm preserved and relative-position property)
2. Each variant's total parameter count stays within approx 2% of the baseline parameters
"""

import math

import torch

from model import (GPT, GPTConfig, build_rope_cache, apply_rope, swiglu_hidden)

torch.manual_seed(0)


#RoPE unit tests


def test_rope_shapes():
    B, nh, T, hd = 2, 4, 16, 8
    x = torch.randn(B, nh, T, hd)
    cos, sin = build_rope_cache(T, hd)
    #the tables come back already repeated over both halves of the head dim (T, hd),
    #so apply_rope can multiply them with q/k directly
    assert cos.shape == (T, hd) and sin.shape == (T, hd)
    assert torch.equal(cos[:, :hd // 2], cos[:, hd // 2:])
    assert torch.equal(sin[:, :hd // 2], sin[:, hd // 2:])
    out = apply_rope(x, cos, sin)
    assert out.shape == x.shape


def test_rope_identity_at_position_zero():
    #angle 0 -> cos=1, sin= 0 -> rotation is the identity
    hd = 8
    x = torch.randn(1, 1, 1, hd)
    cos, sin = build_rope_cache(1, hd)
    out = apply_rope(x, cos, sin)
    assert torch.allclose(out, x, atol=1e-6)


def test_rope_known_rotation():
    #single 2D pair, base=10000 -> theta_0 = 1, so angle at position p is p radians
    #q = (1, 0) rotated by p must land on (cos p, sin p)
    hd = 2
    p = 1
    x = torch.tensor([1.0, 0.0]).view(1, 1, 1, hd)
    cos, sin = build_rope_cache(p + 1, hd)
    out = apply_rope(x, cos[p:p + 1], sin[p:p + 1]).view(-1)
    expected = torch.tensor([math.cos(p), math.sin(p)])
    assert torch.allclose(out, expected, atol=1e-5), (out, expected)


def test_rope_preserves_norm():
    #rotation is orthogonal -> per-token vector norm is unchanged
    B, nh, T, hd = 2, 4, 16, 8
    x = torch.randn(B, nh, T, hd)
    cos, sin = build_rope_cache(T, hd)
    out = apply_rope(x, cos, sin)
    assert torch.allclose(out.norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_rope_relative_position():
    #test properta: <rope(q,m), rope(k,n)> depends only on m - n
    #this means tha shifting both positions by 1 leaves the score unchanged, since (m-1)-(n-1) = m-n
    T, hd = 16, 8
    q = torch.randn(hd)
    k = torch.randn(hd)
    cos, sin = build_rope_cache(T, hd)
    Q = apply_rope(q.expand(1, 1, T, hd).contiguous(), cos, sin)[0, 0]  # (T, hd)
    K = apply_rope(k.expand(1, 1, T, hd).contiguous(), cos, sin)[0, 0]
    scores = Q @ K.t()  #scores[m, n] = < rope(q,m), rope(k, n)>
    assert torch.allclose(scores[:-1, :-1], scores[1:, 1:], atol=1e-4)



#Parameter count tests


def _total_params(**flags):
    return GPT(GPTConfig(**flags)).num_params(non_embedding=False)


def test_param_counts_matched():
    base = _total_params()
    variants = {
        'rope': dict(rope=True),
        'rmsnorm': dict(rmsnorm=True),
        'swiglu': dict(swiglu=True),
        'all': dict(rope=True, rmsnorm=True, swiglu=True),
    }
    print(f"  baseline params: {base:,}")
    for name, flags in variants.items():
        p = _total_params(**flags)
        pct = (p - base) / base * 100
        print(f"  {name:8s}: {p:,} ({pct:+.2f}%)")
        assert abs(pct) < 2.0, f"{name} drifts {pct:.2f}% from baseline (>2%)"


def test_swiglu_hidden_is_two_thirds():
    #4x expansion shrunk by ~2/3 == 8/3, rounded to a multiple of 64
    h = swiglu_hidden(512)
    assert h % 64 == 0
    assert abs(h - 8 / 3 * 512) < 64  # within one rounding step of the ideal


#Forward and backward sanity test for every variant combination

def test_all_variants_forward_backward():
    cfg = dict(block_size=32, vocab_size=128, n_layer=2, n_head=4, n_embd=64)
    combos = [
        dict(), dict(rope=True), dict(rmsnorm=True), dict(swiglu=True),
        dict(rope=True, rmsnorm=True, swiglu=True),
    ]
    for flags in combos:
        model = GPT(GPTConfig(**cfg, **flags))
        #rope model must drop wpe; baseline must keep it
        assert ('wpe' in model.transformer) == (not flags.get('rope', False))
        x = torch.randint(0, cfg['vocab_size'], (2, cfg['block_size']))
        _, loss = model(x, x)
        assert torch.isfinite(loss), f"non-finite loss for {flags}"
        loss.backward()
        grads = [p.grad is not None and torch.isfinite(p.grad).all()
                 for p in model.parameters() if p.requires_grad]
        assert all(grads), f"bad grads for {flags}"


#--------------------------------------------------------------------------

if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)

"""Vanilla GPT-2 model definition (nanoGPT style)."""

import math
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


#--------- Variants (RMSNorm, RoPE,SwiGLU) which can be togggled via flags--------

class RMSNorm(nn.Module):
    #Root mean-square layer norm  with no mean subtraction ans no bias
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        #use float32 during normalization for stability and cast back to original type
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) #x/sqrt(sum of x_i**2 + eps)
        return (x * self.weight).to(dtype)


def build_rope_cache_old(seq_len, head_dim, base=10000.0):
    #Precompute the cos/sin tables for rotary embeddings with shape seq_len,head_dim/2
    assert head_dim % 2 == 0, "RoPE needs an even head dimensin"
    theta = 1.0 /(base ** (torch.arange(0, head_dim, 2).float() / head_dim)) #theta = 1/(10000**(2i/d))
    t = torch.arange(seq_len).float()
    freqs = torch.outer(t, theta)  #(seq_len, head_dim/2)
    return freqs.cos(), freqs.sin()


def build_rope_cache(seq_len, head_dim, base=10000.0, dtype=torch.float32):
    #Precompute the cos/sin tables for rotary embeddings with shape seq_len,head_dim
    #(each frequency repeated for both halves, so apply_rope needs no cat per call)
    assert head_dim % 2 == 0, "RoPE needs an even head dimensin"
    
    theta = 1.0 /(base ** (torch.arange(0, head_dim, 2).float() / head_dim)) #theta = 1/(10000**(2i/d))
    t = torch.arange(seq_len).float()
    freqs = torch.outer(t, theta)  #(seq_len, head_dim/2)
    
    cos = freqs.cos()
    sin = freqs.sin()
    
    cos = torch.cat([cos, cos],dim=-1) #seq_len, head_dim
    sin = torch.cat([sin, sin],dim=-1)
    return cos, sin

#Map (x1, x2) halves to (-x2, x1) for the rotary multiplication
def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x, cos, sin):
    #Rotate q/k by their absolute position, v stays as is

    #dtype = x.dtype #(B, n_head, T, head_dim)
    #x = x.float()
    #cos = torch.cat((cos, cos), dim=-1)[None, None].float()  #(1, 1, T, head_dim)
    #sin = torch.cat((sin, sin), dim=-1)[None, None].float()
    
    cos = cos[None, None, : , :].to(dtype=x.dtype)
    sin = sin[None, None, : , :].to(dtype=x.dtype)
    return x * cos + rotate_half(x) * sin


def make_norm(config): #make this dynamic based on flags chosed by the user
    return nn.RMSNorm(config.n_embd) if config.rmsnorm else nn.LayerNorm(config.n_embd) #use Pytorch RMSNorm implementation


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.flash_attn = bool(config.flash_attention)
        #key, query, value projections for all heads, but in a batch (hence *3)
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.use_rope = config.rope
        # not really a bias, more of a causal mask (only used in the slow path)
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(config.block_size, config.block_size))
            .view(1, 1, config.block_size, config.block_size),
        )

    def forward(self, x, cos=None, sin=None):
        B, T, C = x.shape
        qkv = self.c_attn(x)  # (B, T, 3*C)
        q, k, v = qkv.split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        if self.use_rope:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        if self.flash_attn:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)  # re-assemble all heads
        y = self.c_proj(y)
        return y


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate='tanh')
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x


def swiglu_hidden(n_embd, multiple_of=64):
    #Return hidden size for Swiglus 3 matrices to match the GELU sizes
    #Shrink 4x expansion in GELU by 2/3 since Sliglu has 3 projections vs 2 in GELU -> 4*2/3 = 8/3 & round to nice multiple
    hidden = 2 / 3 * 4 * n_embd
    return int(round(hidden / multiple_of)) * multiple_of


class SwiGLUMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = swiglu_hidden(config.n_embd)
        self.c_gate = nn.Linear(config.n_embd, hidden, bias=False)
        self.c_fc = nn.Linear(config.n_embd, hidden, bias=False)
        self.c_proj = nn.Linear(hidden, config.n_embd, bias=False)
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        return self.c_proj(F.silu(self.c_gate(x)) * self.c_fc(x)) #down(silu(gate(x)) * up(x))


class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = make_norm(config)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = make_norm(config)
        self.mlp = SwiGLUMLP(config) if config.swiglu else MLP(config)

    def forward(self, x, cos=None, sin=None):
        x = x + self.attn(self.ln_1(x), cos, sin)
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304  #padded GPT-2 vocab (50257) up to a nice multiple of 64
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 512
    flash_attention: bool = True
    #architecture variants (toggleable, param-matched)
    rope: bool = False        #RoPE (replaces learned wpe)
    rmsnorm: bool = False      #RMSNorm instead of LayerNorm
    swiglu: bool = False       #gated SwiGLU instead of GELU
    rope_base: float = 10000.0


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config

        modules = dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=make_norm(config),
        )
        if not config.rope:
            #RoPE replaces the learned positional embedding, else use positionalEmbedding
            modules['wpe'] = nn.Embedding(config.block_size, config.n_embd)
        self.transformer = nn.ModuleDict(modules)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        if config.rope:
            cos, sin = build_rope_cache(config.block_size,
                                        config.n_embd // config.n_head, config.rope_base)
            self.register_buffer('rope_cos', cos, persistent=False)
            self.register_buffer('rope_sin', sin, persistent=False)

        #weight sharing scheme (use same weights in token embedding matrix and lm head matrix)
        self.transformer.wte.weight = self.lm_head.weight

        #init params
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, 'NANOGPT_SCALE_INIT'):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            #wte is tied to lm_head, so it's counted once; subtract token and positional embeddings
            n -= self.transformer.wte.weight.numel()
            if 'wpe' in self.transformer:
                n -= self.transformer.wpe.weight.numel()
        return n

    def flops_per_token(self):
        """Approx forward+backward FLOPs per token (PaLM/Chinchilla 6N + attention).

        Used for Model FLOPs Utilization (MFU). N is the non-embedding parameter
        count, the output projection is added on top of it, and the last term
        accounts for the attention score/value matmuls.
        """
        cfg = self.config
        N = self.num_params(non_embedding=True)
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd // cfg.n_head, cfg.block_size
        #wte is tied to lm_head. As the input embedding it is a lookup and costs nothing,
        #but as the output projection it is a dense (n_embd x vocab_size) matmul for every
        #token: 1 forward + 2 backward. N leaves the matrix out, so count it here
        head = 6 * cfg.n_embd * cfg.vocab_size
        return 6 * N + head + 12 * L * H * Q * T

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.config.block_size, \
            f"Cannot forward sequence of length {T}, block size is {self.config.block_size}"
        tok_emb = self.transformer.wte(idx)
        if self.config.rope:
            x = tok_emb
            cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        else:
            pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
            x = tok_emb + self.transformer.wpe(pos)
            cos = sin = None

        for block in self.transformer.h:
            x = block(x, cos, sin)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def configure_optimizers(self, weight_decay, learning_rate, device):
        # all params that require grad
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
        # 2D params (matmuls + embeddings) get weight decay; biases / layernorms do not
        decay_params = [p for p in param_dict.values() if p.dim() >= 2]
        nodecay_params = [p for p in param_dict.values() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0},
        ]
        num_decay = sum(p.numel() for p in decay_params)
        num_nodecay = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay:,} parameters")
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and 'cuda' in device
        print(f"using fused AdamW: {use_fused}")
        optimizer = torch.optim.AdamW(
            optim_groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8, fused=use_fused
        )
        return optimizer

    @classmethod
    def from_pretrained(cls, model_type):
        """Load HuggingFace GPT-2 weights into this model (requires `transformers`)."""
        from transformers import GPT2LMHeadModel
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        print("loading weights from pretrained gpt: %s" % model_type)

        config_args = {
            'gpt2':        dict(n_layer=12, n_head=12, n_embd=768),
            'gpt2-medium': dict(n_layer=24, n_head=16, n_embd=1024),
            'gpt2-large':  dict(n_layer=36, n_head=20, n_embd=1280),
            'gpt2-xl':     dict(n_layer=48, n_head=25, n_embd=1600),
        }[model_type]
        config_args['vocab_size'] = 50257
        config_args['block_size'] = 1024

        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = [k for k in sd.keys() if not k.endswith('.attn.bias')]

        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()
        sd_keys_hf = [k for k in sd_hf.keys()
                      if not k.endswith('.attn.masked_bias') and not k.endswith('.attn.bias')]
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']

        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])
        return model

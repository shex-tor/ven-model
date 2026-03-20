"""
Venaura Transformer Model — built from scratch
GPT-style decoder-only architecture
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Config:
    """Model hyperparameters — tune these based on your GPU memory"""
    vocab_size    = 8000    # tokenizer vocabulary size
    max_seq_len   = 256     # maximum context length
    n_layers      = 6       # number of transformer blocks
    n_heads       = 6       # number of attention heads
    n_embed       = 384     # embedding dimensions (must be divisible by n_heads)
    dropout       = 0.1     # dropout rate
    ff_mult       = 4       # feedforward hidden size multiplier

    # Training
    batch_size    = 32
    learning_rate = 3e-4
    max_epochs    = 20
    eval_interval = 200     # evaluate every N steps
    eval_steps    = 50      # steps to average loss over during eval
    grad_clip     = 1.0     # gradient clipping

    # Generation
    temperature   = 0.8
    top_k         = 40


# ── Multi-Head Self Attention ──────────────────────────────────────────────────
class MultiHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embed % config.n_heads == 0
        self.n_heads   = config.n_heads
        self.head_dim  = config.n_embed // config.n_heads
        self.n_embed   = config.n_embed

        # Fused QKV projection for efficiency
        self.qkv_proj  = nn.Linear(config.n_embed, 3 * config.n_embed, bias=False)
        self.out_proj  = nn.Linear(config.n_embed, config.n_embed, bias=False)
        self.attn_drop = nn.Dropout(config.dropout)
        self.res_drop  = nn.Dropout(config.dropout)

        # Causal mask — prevents attending to future tokens
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(config.max_seq_len, config.max_seq_len))
            .view(1, 1, config.max_seq_len, config.max_seq_len)
        )

    def forward(self, x):
        B, T, C = x.shape  # batch, sequence length, channels

        # Compute Q, K, V
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(self.n_embed, dim=2)

        # Reshape to (B, n_heads, T, head_dim)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        scale  = 1.0 / math.sqrt(self.head_dim)
        scores = (q @ k.transpose(-2, -1)) * scale

        # Apply causal mask
        scores = scores.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        weights = F.softmax(scores, dim=-1)
        weights = self.attn_drop(weights)

        # Weighted sum of values
        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.res_drop(self.out_proj(out))
        return out


# ── Feed Forward Network ───────────────────────────────────────────────────────
class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config.n_embed * config.ff_mult
        self.net = nn.Sequential(
            nn.Linear(config.n_embed, hidden, bias=False),
            nn.GELU(),
            nn.Linear(hidden, config.n_embed, bias=False),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.net(x)


# ── Transformer Block ──────────────────────────────────────────────────────────
class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1  = nn.LayerNorm(config.n_embed)
        self.attn = MultiHeadAttention(config)
        self.ln2  = nn.LayerNorm(config.n_embed)
        self.ff   = FeedForward(config)

    def forward(self, x):
        # Pre-norm architecture (more stable training than post-norm)
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


# ── Venaura Transformer Model ──────────────────────────────────────────────────
class VenauraModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict({
            "token_embed": nn.Embedding(config.vocab_size, config.n_embed),
            "pos_embed":   nn.Embedding(config.max_seq_len, config.n_embed),
            "drop":        nn.Dropout(config.dropout),
            "blocks":      nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)]),
            "ln_f":        nn.LayerNorm(config.n_embed),
        })

        # Language model head — maps embeddings back to vocabulary
        self.lm_head = nn.Linear(config.n_embed, config.vocab_size, bias=False)

        # Tie token embedding weights with lm_head (reduces parameters, improves training)
        self.transformer["token_embed"].weight = self.lm_head.weight

        # Initialise weights
        self.apply(self._init_weights)

        print(f"Venaura model: {self.count_params()/1e6:.2f}M parameters")

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, tokens, targets=None):
        B, T = tokens.shape
        assert T <= self.config.max_seq_len, f"Sequence too long: {T} > {self.config.max_seq_len}"

        # Token + positional embeddings
        positions = torch.arange(T, device=tokens.device)
        x = self.transformer["drop"](
            self.transformer["token_embed"](tokens) +
            self.transformer["pos_embed"](positions)
        )

        # Pass through transformer blocks
        for block in self.transformer["blocks"]:
            x = block(x)

        # Final layer norm
        x = self.transformer["ln_f"](x)

        # Compute logits
        logits = self.lm_head(x)

        # Compute loss if targets provided
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                targets.view(-1),
                ignore_index=-1
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, tokens, max_new_tokens, temperature=0.8, top_k=40):
        """Generate new tokens autoregressively"""
        self.eval()
        for _ in range(max_new_tokens):
            # Crop to max_seq_len
            tokens_cond = tokens if tokens.size(1) <= self.config.max_seq_len \
                          else tokens[:, -self.config.max_seq_len:]

            logits, _ = self(tokens_cond)
            logits = logits[:, -1, :] / temperature

            # Top-k sampling — keeps only the top_k most likely tokens
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            probs     = F.softmax(logits, dim=-1)
            next_tok  = torch.multinomial(probs, num_samples=1)
            tokens    = torch.cat([tokens, next_tok], dim=1)

        return tokens
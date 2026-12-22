"""A Llama-style language model, written with the compiler's tensors.

The same model as in the cuda-llm-engine project, which has its own kernels.
Here the model only says what to compute. The kernels are the compiler's work.
"""
import numpy as np

import compiler as c
from models.weights import load_config, load_weights


def rms_norm(x, scale, eps):
    return x / ((x * x).mean(-1, keep=True) + eps).sqrt() * scale


def rotate(x, cos, sin):
    """Rotary positions: turns pairs of numbers by an angle that depends on the position."""
    half = x.shape[-1].value // 2
    a, b = x.slice(-1, 0, half), x.slice(-1, half, half)
    return c.concat([a * cos - b * sin, b * cos + a * sin], -1)


def build(folder, max_tokens=512, max_new=256, int8=False):
    """Returns the scores for the next token as a tensor, and the configuration.

    int8: round the tables of all matrix products to 8 bits per number
    """
    config, tables = load_config(folder), load_weights(folder)
    dim, heads, kv_heads, head_dim = config.dim, config.heads, config.kv_heads, config.head_dim
    sharing = heads // kv_heads

    n = c.symbol("n", 1, max_new)                   # tokens that are read now
    length = c.symbol("length", 1, max_tokens)      # tokens in the cache afterwards
    start = length - n

    def table(name):
        return c.weight(tables[name + ".weight"], name)

    def linear(x, name):
        weights = c.quantized(tables[name + ".weight"], name) if int8 else table(name)
        return x @ weights.transpose(0, 1)

    speeds = config.rope_theta ** (-np.arange(0, head_dim, 2) / head_dim)
    angles = np.outer(np.arange(max_tokens), speeds)
    cos = c.weight(np.cos(angles), "cos").slice(0, start, n).reshape(n, 1, head_dim // 2)
    sin = c.weight(np.sin(angles), "sin").slice(0, start, n).reshape(n, 1, head_dim // 2)

    def attention(x, layer):
        name = f"model.layers.{layer}.self_attn."
        q = rotate(linear(x, name + "q_proj").reshape(n, heads, head_dim), cos, sin)
        k = rotate(linear(x, name + "k_proj").reshape(n, kv_heads, head_dim), cos, sin)
        v = linear(x, name + "v_proj").reshape(n, kv_heads, head_dim)

        # The KV cache keeps the keys and values of all earlier tokens: [head, token, number]
        keys = c.state(f"{layer}.keys", kv_heads, max_tokens, head_dim)
        values = c.state(f"{layer}.values", kv_heads, max_tokens, head_dim)
        keys = keys.write(1, start, k.permute(1, 0, 2)).slice(1, 0, length)
        values = values.write(1, start, v.permute(1, 0, 2)).slice(1, 0, length)

        # Several query heads share one key/value head.
        keys, values = keys.repeat_each(0, sharing), values.repeat_each(0, sharing)
        scores = q.permute(1, 0, 2) @ keys.transpose(1, 2) * head_dim ** -0.5
        # A token may look at itself and at earlier tokens, never at later ones.
        own, other = c.arange(n, start).reshape(1, n, 1), c.arange(length).reshape(1, 1, length)
        scores = c.where(own, other, float("-inf"), scores)
        mixed = scores.softmax() @ values
        return linear(mixed.permute(1, 0, 2).reshape(n, dim), name + "o_proj")

    def feed_forward(x, layer):
        name = f"model.layers.{layer}.mlp."
        return linear(linear(x, name + "gate_proj").silu() * linear(x, name + "up_proj"),
                      name + "down_proj")

    def norm(x, name):
        return rms_norm(x, table(name), config.norm_eps)

    x = table("model.embed_tokens").take(c.input("tokens", n, limit=config.vocab))
    for layer in range(config.layers):
        x = x + attention(norm(x, f"model.layers.{layer}.input_layernorm"), layer)
        x = x + feed_forward(norm(x, f"model.layers.{layer}.post_attention_layernorm"), layer)
    # Only the last token's scores are needed to continue the text.
    x = norm(x, "model.norm").slice(0, n - 1, 1)
    tied = "lm_head.weight" not in tables
    return linear(x, "model.embed_tokens" if tied else "lm_head").reshape(config.vocab), config


class LanguageModel:
    def __init__(self, folder, target="cpu", options=c.Options(), max_tokens=512, max_new=256, int8=False):
        scores, self.config = build(folder, max_tokens, max_new, int8)
        self.program = c.compile([scores], target, options)
        self.max_tokens, self.max_new = max_tokens, max_new
        self.length = 0

    def reset(self):
        self.length = 0                 # old cache entries are simply overwritten

    def forward(self, tokens):
        """Reads tokens and returns the scores for the one that comes next."""
        if self.length + len(tokens) > self.max_tokens:
            raise ValueError(f"the text is longer than {self.max_tokens} tokens")
        for i in range(0, len(tokens), self.max_new):
            part = tokens[i:i + self.max_new]
            self.length += len(part)
            scores = self.program(tokens=part, length=self.length)
        return scores

    def generate(self, tokens, count):
        """Yields up to `count` new tokens, always the one with the highest score."""
        for _ in range(count):
            token = int(self.forward(tokens).argmax())
            if token in self.config.eos_ids:
                return
            yield token
            tokens = [token]

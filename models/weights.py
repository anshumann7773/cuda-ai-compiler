"""Reads a model folder: config.json and model.safetensors.

A .safetensors file is simple enough to read by hand:
    8 bytes   length N of the header
    N bytes   JSON: for each tensor its type, shape and position in the data
    the rest  the raw numbers
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Config:
    dim: int            # length of the vector that describes one token
    layers: int
    heads: int          # attention heads (queries)
    kv_heads: int       # key/value heads, each shared by heads / kv_heads queries
    hidden_dim: int     # width inside the feed-forward part
    vocab: int
    norm_eps: float
    rope_theta: float
    eos_ids: tuple      # tokens that end an answer

    @property
    def head_dim(self):
        return self.dim // self.heads


def load_config(folder):
    raw = json.loads((Path(folder) / "config.json").read_text())
    if raw["model_type"] != "llama":
        raise ValueError(f"only Llama models are supported, not {raw['model_type']}")
    if raw.get("rope_scaling"):
        raise ValueError("this model uses rope_scaling, which is not supported")
    eos = raw["eos_token_id"]
    return Config(
        dim=raw["hidden_size"],
        layers=raw["num_hidden_layers"],
        heads=raw["num_attention_heads"],
        kv_heads=raw["num_key_value_heads"],
        hidden_dim=raw["intermediate_size"],
        vocab=raw["vocab_size"],
        norm_eps=raw["rms_norm_eps"],
        rope_theta=raw["rope_theta"],
        eos_ids=tuple(eos) if isinstance(eos, list) else (eos,),
    )


def bfloat16_to_float32(raw):
    """A bfloat16 is the upper half of a float32, so the lower half becomes zeros."""
    return (raw.astype(np.uint32) << 16).view(np.float32)


def load_weights(folder):
    """Returns {name: float32 array}."""
    data = np.memmap(Path(folder) / "model.safetensors", dtype=np.uint8, mode="r")
    header_size = int.from_bytes(data[:8].tobytes(), "little")
    header = json.loads(data[8:8 + header_size].tobytes())
    body = data[8 + header_size:]

    weights = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        raw = body[start:end].tobytes()
        if info["dtype"] == "BF16":
            values = bfloat16_to_float32(np.frombuffer(raw, np.uint16))
        elif info["dtype"] == "F32":
            values = np.frombuffer(raw, np.float32)
        else:
            raise ValueError(f"{name}: type {info['dtype']} is not supported")
        weights[name] = values.reshape(info["shape"])
    return weights

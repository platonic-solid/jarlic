"""Llama (Llama 3.x) in NumPy, step by step as the PS4 GPU will do it (one token at a time, KV cache, optional Q4
weights). It is the yardstick for the GPU: same operations, same order, same weight format (pc/q4.py).

Differences from pc/qwen3_ref.py (Qwen3): no q/k RMSNorm, no output gate, llama3 RoPE scaling when the config asks
for it (factor, low/high frequency factors, original max position embeddings).

Run: python llama_ref.py [model_dir] ["prompt"] [--q4]
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

MODEL = HERE.parent / "models" / "Llama-3.2-3B"


class LazyWeights(dict):
    """Tensor name -> float32 array, read from the safetensors files only when asked.

    Reads the safetensors header directly (no torch needed: the file's tensors are bfloat16, which numpy lacks;
    bf16 -> f32 is the 16 bits shifted into the top half of a float32)."""

    def __init__(self, model_dir):
        super().__init__()
        self.files = {}
        for path in sorted(Path(model_dir).glob("*.safetensors")):
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(n))
                base = 8 + n
            for name, m in hdr.items():
                if name == "__metadata__":
                    continue
                a, b = m["data_offsets"]
                self.files[name] = (str(path), base + a, base + b, m["dtype"], m["shape"])

    def __getitem__(self, k):
        path, a, b, dt, shape = self.files[k]
        with open(path, "rb") as f:
            f.seek(a)
            raw = f.read(b - a)
        if dt == "BF16":
            return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
        if dt == "F32":
            return np.frombuffer(raw, np.float32).reshape(shape)
        if dt == "F16":
            return np.frombuffer(raw, np.float16).astype(np.float32).reshape(shape)
        raise ValueError(f"dtype {dt} not handled")

    def get(self, k, default=None):
        return self[k] if k in self.files else default

    def __contains__(self, k):
        return k in self.files


def load_weights(model_dir=MODEL):
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    return LazyWeights(model_dir), cfg


def rope_inv_freq(cfg):
    """1 / theta^(2i/head_dim) for the first half of the head, with llama3 scaling when the config has it."""
    hd = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    base = float(cfg.get("rope_theta", 10000.0))
    inv = base ** (-np.arange(0, hd, 2, dtype=np.float64) / hd)
    rs = cfg.get("rope_scaling") or {}
    if rs.get("rope_type", rs.get("type")) == "llama3":
        factor = float(rs["factor"])
        low = float(rs.get("low_freq_factor", 1.0))
        high = float(rs.get("high_freq_factor", 4.0))
        orig = float(rs.get("original_max_position_embeddings", 8192))
        wavelen = 2 * np.pi / inv
        low_w, high_w = orig / low, orig / high
        inv_f = np.where(wavelen > low_w, inv / factor, inv)
        smooth = (orig / wavelen - low) / (high - low)
        smoothed = (1 - smooth) * inv_f / factor + smooth * inv_f
        inv = np.where((wavelen >= high_w) & (wavelen <= low_w), smoothed, inv_f)
    return inv.astype(np.float32)


class Q4Matrix:
    """A Q4 weight kept packed (pc/q4.py); dequantized only while it is used."""

    def __init__(self, w):
        from q4 import quantize_q4
        self.packed, self.d16 = quantize_q4(w)

    def __matmul__(self, x):
        from q4 import dequantize_q4
        return dequantize_q4(self.packed, self.d16) @ x

    def row(self, i):
        from q4 import dequantize_q4
        return dequantize_q4(self.packed[i:i + 1], self.d16[i:i + 1])[0]


class Llama:
    def __init__(self, weights, cfg, q4=False, max_seq=2048):
        self.cfg = cfg
        self.n_layers, self.hidden = cfg["num_hidden_layers"], cfg["hidden_size"]
        self.n_heads, self.n_kv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.head_dim = cfg.get("head_dim") or self.hidden // self.n_heads
        self.eps = cfg["rms_norm_eps"]
        lin = Q4Matrix if q4 else (lambda w: w.astype(np.float32))
        g = weights.get
        self.embed = lin(weights["model.embed_tokens.weight"])
        self.lm_head = self.embed if cfg.get("tie_word_embeddings", False) else lin(weights["lm_head.weight"])
        self.final_norm = weights["model.norm.weight"]
        self.layers = []
        for i in range(self.n_layers):
            p = f"model.layers.{i}."
            self.layers.append(dict(
                attn_norm=g(p + "input_layernorm.weight"), mlp_norm=g(p + "post_attention_layernorm.weight"),
                wqkv=lin(np.concatenate([g(p + "self_attn.q_proj.weight"), g(p + "self_attn.k_proj.weight"),
                                         g(p + "self_attn.v_proj.weight")])),
                wo=lin(g(p + "self_attn.o_proj.weight")),
                wgu=lin(np.concatenate([g(p + "mlp.gate_proj.weight"), g(p + "mlp.up_proj.weight")])),
                wdown=lin(g(p + "mlp.down_proj.weight"))))
        inv = rope_inv_freq(cfg)
        ang = np.arange(max_seq, dtype=np.float64)[:, None] * inv.astype(np.float64)[None, :]
        self.cos, self.sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        self.kcache = np.zeros((self.n_layers, max_seq, self.n_kv, self.head_dim), np.float32)
        self.vcache = np.zeros_like(self.kcache)

    def rmsnorm(self, x, w):
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + self.eps) * w

    def rope(self, x, pos):           # x [heads, head_dim], rotate_half pairs (i, i + head_dim / 2)
        h = self.head_dim // 2
        c, s = self.cos[pos], self.sin[pos]
        a, b = x[:, :h], x[:, h:]
        return np.concatenate([a * c - b * s, b * c + a * s], axis=1)

    def step(self, token, pos):
        x = self.embed.row(token) if isinstance(self.embed, Q4Matrix) else self.embed[token].astype(np.float32)
        nq, nkv, hd = self.n_heads, self.n_kv, self.head_dim
        for i, L in enumerate(self.layers):
            h = self.rmsnorm(x, L["attn_norm"])
            qkv = L["wqkv"] @ h
            q = qkv[:nq * hd].reshape(nq, hd)
            k = qkv[nq * hd:(nq + nkv) * hd].reshape(nkv, hd)
            v = qkv[(nq + nkv) * hd:].reshape(nkv, hd)
            q = self.rope(q, pos)
            k = self.rope(k, pos)
            self.kcache[i, pos], self.vcache[i, pos] = k, v
            out = np.empty((nq, hd), np.float32)
            for head in range(nq):
                kv = head // (nq // nkv)
                scores = self.kcache[i, :pos + 1, kv] @ q[head] / np.sqrt(hd)
                p = np.exp(scores - scores.max())
                out[head] = (p / p.sum()) @ self.vcache[i, :pos + 1, kv]
            x = x + L["wo"] @ out.reshape(-1)
            h = self.rmsnorm(x, L["mlp_norm"])
            gu = L["wgu"] @ h
            gate, up = gu[:len(gu) // 2], gu[len(gu) // 2:]
            x = x + L["wdown"] @ (gate / (1 + np.exp(-gate)) * up)
        return self.lm_head @ self.rmsnorm(x, self.final_norm)

    def generate(self, prompt_ids, n):
        logits = None
        for pos, t in enumerate(prompt_ids):
            logits = self.step(t, pos)
        out = []
        for i in range(n):
            t = int(np.argmax(logits))
            out.append(t)
            logits = self.step(t, len(prompt_ids) + i)
        return out


def tokenizer(model_dir):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))


def main():
    pos = [a for a in sys.argv[1:] if not a.startswith("--")]
    q4 = "--q4" in sys.argv
    model_dir = Path(pos[0]) if pos else MODEL
    prompt = pos[1] if len(pos) > 1 else "The capital of Peru is"
    tok = tokenizer(model_dir)
    ids = tok.encode(prompt).ids
    weights, cfg = load_weights(model_dir)
    m = Llama(weights, cfg, q4=q4)
    out = m.generate(ids, 12)
    print(f"{'Q4  ' if q4 else 'FP32'} greedy: {tok.decode(out)!r}")


if __name__ == "__main__":
    main()

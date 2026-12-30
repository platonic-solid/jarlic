"""Gemma 4 (E4B / E2B / 12B Unified, text-only) in NumPy, step by step as the PS4 GPU will do it: one token at a
time, KV cache, optional Q4 weights (pc/q4.py, the same rounding as the GPU's q4i).

Reads the bf16 GGUF (unsloth/gemma-4-E4B-it-GGUF gemma-4-E4B-it-BF16.gguf; pc/gguf_read.py) and the reference for
the transformers `Gemma4TextModel` (modeling_gemma4.py):
  embed = embed_tokens[tok] * sqrt(hidden)            (bf16 constant, as the model's embed_scale buffer)
  per layer:
    h = rmsnorm(x, input_layernorm) -> attention -> v_norm on v (no scale) -> q_norm / k_norm per head ->
      RoPE per layer type (sliding: head_dim 256, theta 1e4; full: head_dim 512, p-RoPE 25 %: only dims 0..63
      and 256..319 rotate, theta 1e6) -> softmax(q k^T * 1.0) v -> o_proj -> rmsnorm(post_attention) -> x +=
    h = rmsnorm(x, pre_feedforward_layernorm) -> down(gelu_tanh(gate(h)) * up(h)) ->
      rmsnorm(post_feedforward) -> x +=
    p = per_layer_projection(gelu_tanh(per_layer_input_gate(x)) * per_layer_input[layer]) ->
      rmsnorm(post_per_layer_input_norm) -> x +=
    x *= layer_scalar
  x = rmsnorm(x, norm); logits = lm_head (= embed_tokens) @ x; logits = 30 tanh(logits / 30)
Per-Layer Embeddings (PLE): per_layer_input = (rmsnorm(per_layer_model_projection(embed) / sqrt(hidden), 256)
  + sqrt(256) * per_layer_token_embd[tok]) / sqrt(2)
KV sharing (E4B: last 18 of 42 layers): the last non-shared layer of each type (22 sliding, 23 full) stores its
  K/V (after k_norm / RoPE / v_norm) and every later layer of that type reuses them (no k/v weights).

Run: python gemma4_ref.py <gguf> --ids=2,105,2364,... [--n=12] [--fp32] [--top=5] [--qc=DIR]
"""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gguf_read import Gguf, LocalSource  # noqa: E402
from q4 import quantize_q4, dequantize_q4  # noqa: E402

F32 = 0
F16 = 1
BF16 = 30


def bf16_round(a):
    """float32 -> bf16 (round to nearest even), back as float32."""
    u = a.astype(np.float32).view(np.uint32)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.view(np.float32)


class Q4Mat:
    """A matrix kept packed (pc/q4.py); dequantized per chunk while it is used."""

    def __init__(self, w):
        self.rows, self.cols = w.shape
        self.packed, self.d16 = quantize_q4(w)
        self.chunk = max(256, (1 << 22) // max(1, self.cols))   # ~16 MiB of float32 dequantized at a time

    def __matmul__(self, x):
        if x.ndim == 1:
            out = np.empty(self.rows, np.float32)
            for r0 in range(0, self.rows, self.chunk):
                r1 = min(self.rows, r0 + self.chunk)
                out[r0:r1] = dequantize_q4(self.packed[r0:r1], self.d16[r0:r1]) @ x
            return out
        out = np.empty((self.rows, x.shape[1]), np.float32)
        for r0 in range(0, self.rows, self.chunk):
            r1 = min(self.rows, r0 + self.chunk)
            out[r0:r1] = dequantize_q4(self.packed[r0:r1], self.d16[r0:r1]) @ x
        return out

    def row(self, i):
        return dequantize_q4(self.packed[i:i + 1], self.d16[i:i + 1])[0]


class Gemma4:
    def __init__(self, gguf_path, q4=True, max_seq=1024, qc=None):
        self.g = Gguf(LocalSource(gguf_path))
        self.qc = qc
        m = self.g.meta
        self.m = m
        self.q4 = q4
        self.L = int(m["gemma4.block_count"])
        self.hidden = int(m["gemma4.embedding_length"])
        self.inter = int(m["gemma4.feed_forward_length"])
        self.n_heads = int(m["gemma4.attention.head_count"])
        self.n_kv = int(m["gemma4.attention.head_count_kv"])
        self.hd_s = int(m["gemma4.attention.key_length_swa"])
        self.hd_f = int(m["gemma4.attention.key_length"])
        self.window = int(m["gemma4.attention.sliding_window"])
        self.eps = float(m["gemma4.attention.layer_norm_rms_epsilon"])
        self.softcap = float(m["gemma4.final_logit_softcapping"])
        self.vocab = int(self.g.tensors["token_embd.weight"].dims[1])
        self.ple_dim = int(m["gemma4.embedding_length_per_layer_input"])
        self.shared = int(m["gemma4.attention.shared_kv_layers"])
        pat = m["gemma4.attention.sliding_window_pattern"]
        self.types = ["s" if pat[i] else "f" for i in range(self.L)]
        self.max_seq = max_seq
        self.embed_scale = float(bf16_round(np.float32(self.hidden ** 0.5)))
        self.ple_scale = float(bf16_round(np.float32(self.ple_dim ** 0.5)))
        self.proj_scale = float(np.float32(self.hidden ** -0.5))
        self.ple_input_scale = float(np.float32(2.0 ** -0.5))

        first_shared = self.L - self.shared
        # producer ("store") layer of each type: the last unshared layer of that type
        self.producer = {}
        for i in range(first_shared - 1, -1, -1):
            self.producer.setdefault(self.types[i], i)
        self.is_consumer = [i >= first_shared for i in range(self.L)]

        # RoPE tables: per type, cos/sin [max_seq][hd]
        self.rope = {}
        for typ, hd, base, part in (("s", self.hd_s, float(m["gemma4.rope.freq_base_swa"]), 1.0),
                                    ("f", self.hd_f, float(m["gemma4.rope.freq_base"]), 0.25)):
            n = hd // 2
            inv = np.zeros(n, np.float64)
            rot = int(part * hd // 2)
            inv[:rot] = 1.0 / (base ** (np.arange(0, 2 * rot, 2) / hd))
            ang = np.arange(max_seq, dtype=np.float64)[:, None] * inv[None, :]
            emb = np.concatenate([ang, ang], axis=1)        # [max_seq, hd]
            self.rope[typ] = (np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32))

        self.norm_cache = {}
        self.mat_cache = {}
        # KV caches: per layer [max_seq, n_kv, hd] (fp32 here); producers' shared states
        self.kcache = [np.zeros((max_seq, self.n_kv, self.hd_s if t == "s" else self.hd_f), np.float32)
                       for t in self.types]
        self.vcache = [np.zeros_like(k) for k in self.kcache]

    # ---- weights ---------------------------------------------------------------------------------------------
    def _f32(self, name):
        t = self.g.tensors[name]
        raw = self.g.read(t, 0, t.nbytes)
        shape = tuple(t.dims)[::-1]
        if t.type == BF16:
            return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape).copy()
        if t.type == F32:
            return np.frombuffer(raw, np.float32).reshape(shape).copy()
        if t.type == F16:
            return np.frombuffer(raw, np.float16).astype(np.float32).reshape(shape)
        raise ValueError(f"{name}: ggml type {t.type}")

    def norm(self, name):
        w = self.norm_cache.get(name)
        if w is None:
            w = self._f32(name)
            if w.ndim == 0 or w.size == 1:
                w = w.reshape(())
            self.norm_cache[name] = w
        return w

    def mat(self, name):
        m = self.mat_cache.get(name)
        if m is None:
            t = self.g.tensors[name]
            rows, cols = t.dims[1], t.dims[0]
            if self.q4 and rows % 64 == 0 and cols % 32 == 0:
                cp = os.path.join(self.qc, t.name.replace("/", "_") + ".packed.npy") if self.qc else None
                if cp and os.path.exists(cp):
                    m = Q4Mat.__new__(Q4Mat)
                    m.rows, m.cols = rows, cols
                    m.packed = np.load(cp, mmap_mode="r")
                    m.d16 = np.load(cp[:-len(".packed.npy")] + ".scales.npy", mmap_mode="r")
                    m.chunk = max(256, (1 << 22) // max(1, cols))
                    self.mat_cache[name] = m
                    return m
                m = Q4Mat.__new__(Q4Mat)
                m.rows, m.cols = rows, cols
                m.packed = np.empty((rows, cols // 2), np.uint8)
                m.d16 = np.empty((rows, cols // 32), np.float16)
                m.chunk = max(256, (1 << 22) // max(1, cols))
                step = max(64, (1 << 24) // (cols * 4)) // 64 * 64     # <= 64 MiB of float32 at a time
                for r0 in range(0, rows, step):
                    r1 = min(rows, r0 + step)
                    raw = self.g.read(t, r0 * cols * 2, (r1 - r0) * cols * 2)
                    a = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(r1 - r0, cols)
                    m.packed[r0:r1], m.d16[r0:r1] = quantize_q4(a)
                    del a, raw
                if cp:
                    os.makedirs(self.qc, exist_ok=True)
                    np.save(cp, m.packed)
                    np.save(cp[:-len(".packed.npy")] + ".scales.npy", m.d16)
                    print(f"  quantized {name} -> {cp}", flush=True)
            else:
                m = self._f32(name)
            self.mat_cache[name] = m
        return m

    def row(self, name, i):
        m = self.mat_cache.get(name)
        if isinstance(m, Q4Mat):
            return m.row(i)
        if m is not None:
            return m[i]
        t = self.g.tensors[name]
        cols = t.dims[0]
        raw = self.g.read(t, i * cols * 2, cols * 2)
        return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)

    def lin(self, name, x):
        return self.mat(name) @ x

    # ---- pieces ----------------------------------------------------------------------------------------------
    def rms(self, x, w=None, eps=None):
        eps = self.eps if eps is None else eps
        y = x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps))
        return y * w if w is not None else y

    @staticmethod
    def gelu_tanh(x):
        return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x * x * x)))

    def rope_apply(self, x, typ, pos):
        # x [heads, hd]; rotate_half pairs (i, i + hd/2)
        c, s = self.rope[typ]
        c, s = c[pos], s[pos]
        h = x.shape[-1] // 2
        a, b = x[..., :h], x[..., h:]
        return np.concatenate([a * c[:h] - b * s[:h], b * c[:h] + a * s[:h]], axis=-1)

    # ---- forward ---------------------------------------------------------------------------------------------
    def ple_inputs(self, tok, embed_vec):
        """per_layer_inputs [L, ple_dim] for one token: token identity + context projection."""
        idn = self.row("per_layer_token_embd.weight", tok) * self.ple_scale        # [L * ple_dim]
        idn = idn.reshape(self.L, self.ple_dim)
        ctx = self.lin("per_layer_model_proj.weight", embed_vec) * self.proj_scale   # [L * ple_dim]
        ctx = ctx.reshape(self.L, self.ple_dim)
        w = self.norm("per_layer_proj_norm.weight")
        ctx = self.rms(ctx, w)
        return (ctx + idn) * self.ple_input_scale

    def step(self, tok, pos):
        x = self.row("token_embd.weight", tok) * self.embed_scale
        ple = self.ple_inputs(tok, x)
        for i in range(self.L):
            typ = self.types[i]
            p = f"blk.{i}."
            hd = self.hd_s if typ == "s" else self.hd_f
            nq, nkv = self.n_heads, self.n_kv
            xr = x
            h = self.rms(x, self.norm(p + "attn_norm.weight"))
            q = self.lin(p + "attn_q.weight", h).reshape(nq, hd)
            q = self.rms(q, self.norm(p + "attn_q_norm.weight"))
            q = self.rope_apply(q, typ, pos)
            if self.is_consumer[i]:
                k = self.kcache[self.producer[typ]][pos]
                v = self.vcache[self.producer[typ]][pos]
            else:
                k = self.lin(p + "attn_k.weight", h).reshape(nkv, hd)
                k = self.rms(k, self.norm(p + "attn_k_norm.weight"))
                k = self.rope_apply(k, typ, pos)
                v = self.lin(p + "attn_v.weight", h).reshape(nkv, hd)
                v = self.rms(v)                                   # v_norm: no weight
                self.kcache[i][pos] = k
                self.vcache[i][pos] = v
            # attention over positions [lo, pos]; sliding window for sliding layers
            cache_i = self.producer[typ] if self.is_consumer[i] else i
            lo = max(0, pos - self.window + 1) if typ == "s" else 0
            K = self.kcache[cache_i][lo:pos + 1]                  # [n, nkv, hd]
            V = self.vcache[cache_i][lo:pos + 1]
            rep = nq // nkv
            out = np.empty((nq, hd), np.float32)
            for hh in range(nq):
                kv = hh // rep
                sc = K[:, kv, :] @ q[hh]                          # scaling = 1.0
                sc = sc - sc.max()
                pr = np.exp(sc)
                pr /= pr.sum()
                out[hh] = pr @ V[:, kv, :]
            o = self.lin(p + "attn_output.weight", out.reshape(-1))
            o = self.rms(o, self.norm(p + "post_attention_norm.weight"))
            x = xr + o
            # MLP
            xr = x
            h = self.rms(x, self.norm(p + "ffn_norm.weight"))
            g = self.lin(p + "ffn_gate.weight", h)
            u = self.lin(p + "ffn_up.weight", h)
            m = self.lin(p + "ffn_down.weight", self.gelu_tanh(g) * u)
            m = self.rms(m, self.norm(p + "post_ffw_norm.weight"))
            x = xr + m
            # PLE per-layer input residual
            xr = x
            g = self.gelu_tanh(self.lin(p + "inp_gate.weight", x)) * ple[i]
            pp = self.lin(p + "proj.weight", g)
            pp = self.rms(pp, self.norm(p + "post_norm.weight"))
            x = xr + pp
            x = x * float(self.norm(p + "layer_output_scale.weight"))
        x = self.rms(x, self.norm("output_norm.weight"))
        logits = self.lin("token_embd.weight", x)                 # tied lm_head
        if self.softcap > 0:
            logits = self.softcap * np.tanh(logits / self.softcap)
        return logits.astype(np.float32)

    def generate(self, ids, n, top=0):
        pos = 0
        logits = None
        for t in ids:
            logits = self.step(int(t), pos)
            pos += 1
        out = []
        for k in range(n):
            t = int(np.argmax(logits))
            if top:
                idx = np.argsort(-logits)[:top]
                print(f"  step {k}: top {top}: " + ", ".join(f"{int(j)}({logits[j]:.2f})" for j in idx), flush=True)
            out.append(t)
            print(f"  tok {k}: {t}", flush=True)
            logits = self.step(t, pos)
            pos += 1
        return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opt = {a.split("=", 1)[0][2:]: (a.split("=", 1)[1] if "=" in a else "1") for a in sys.argv[1:] if a.startswith("--")}
    gguf = Path(args[0])
    ids = [int(x) for x in opt.get("ids", "2,105,2364,107,3689,563,506,5279,529,7001,236881,106,107,105,4368,107").split(",")]
    n = int(opt.get("n", "12"))
    top = int(opt.get("top", "0"))
    q4 = "fp32" not in opt
    m = Gemma4(gguf, q4=q4, qc=opt.get("qc"))
    out = m.generate(ids, n, top=top)
    print("ids:", ",".join(map(str, out)))


if __name__ == "__main__":
    main()

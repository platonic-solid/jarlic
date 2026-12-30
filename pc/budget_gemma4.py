"""Memory budget of a Gemma 4 (E4B, E2B, 12B Unified) text-only clove on a base PS4: weights (q4i / q3i), KV cache,
RoPE tables and workspace, from the GGUF header alone (pc/gguf_read.py; local file or URL with --cache).

The weights: every matrix at q4i (0.5625 B/param) or q3i (0.4375) -- the PLE table (per_layer_token_embd, ~37 % of
E4B's parameters) is the obvious candidate for q3i. Norms and scalars stay f32. The last num_kv_shared_layers layers
have no K/V of their own (they reuse the producer layer's), so their k/v tensors are not counted.

KV cache (fp16): sliding layers keep only their window (a ring), full layers keep the whole context; the producer
("store") layers already are among them. Consumers cost nothing.
  python budget_gemma4.py <gguf|url> [--q3=ple,attn] [--ctx=8192] [--cache=DIR]
"""
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gguf_read import Gguf, open_source  # noqa: E402

MIB = 1 << 20
Q4, Q3 = 0.5625, 0.4375
# engine block ceilings seen on a base PS4 (pc/budget_9b.py: 4654 with the 448 MiB of flexible memory; the 27B
# budget: 5006 with 96)
BLOCK_FULL, BLOCK_THIN = 4654, 5006


def npar(t):
    n = 1
    for d in t.dims:
        n *= d
    return n


def budget(gguf_path, ctx=8192, q3=(), cache=None):
    g = Gguf(open_source(gguf_path, cache))
    m, t = g.meta, g.tensors
    n_layers = int(m["gemma4.block_count"])
    n_kv = int(m["gemma4.attention.head_count_kv"])
    hd_s, hd_f = int(m["gemma4.attention.key_length_swa"]), int(m["gemma4.attention.key_length"])
    window = int(m["gemma4.attention.sliding_window"])
    n_shared = int(m["gemma4.attention.shared_kv_layers"])
    pat = m["gemma4.attention.sliding_window_pattern"]
    types = ["s" if pat[i] else "f" for i in range(n_layers)]
    first_shared = n_layers - n_shared

    # --- weights by kind -------------------------------------------------------------------------------------------
    w = defaultdict(float)     # MiB
    npars = defaultdict(float)
    for name, x in t.items():
        if name.startswith("blk."):
            i = int(name.split(".")[1])
            leaf = name.split(".", 2)[2]
            if i >= first_shared and leaf in ("attn_k.weight", "attn_v.weight", "attn_k_norm.weight"):
                continue                                    # consumer layers: no K/V of their own
            kind = leaf
        else:
            kind = name
        if x.type != 30:                                    # norms / scalars stay f32
            w["norms (f32)"] += x.nbytes / MIB
            continue
        if kind.startswith("attn_q") or kind == "attn_output.weight":
            bucket = "attn q/o"
        elif kind.startswith("attn_k") or kind.startswith("attn_v"):
            bucket = "attn k/v"
        elif kind.startswith("ffn"):
            bucket = "ffn gate/up/down"
        elif kind == "token_embd.weight":
            bucket = "embed = lm_head"
        elif kind == "per_layer_token_embd.weight":
            bucket = "PLE table"
        elif kind in ("per_layer_model_proj.weight", "inp_gate.weight", "proj.weight"):
            bucket = "PLE projections"
        else:
            bucket = kind
        bpw = Q3 if any(bucket.startswith(k) or k == "all" for k in q3) else Q4
        w[bucket] += npar(x) * bpw / MIB
        npars[bucket] += npar(x)
    weights = sum(w.values())

    # --- KV cache (fp16: 2 bytes a value) --------------------------------------------------------------------------
    # unshared sliding layers: ring of `window` positions; unshared full layers: ctx positions
    n_s_unshared = sum(1 for i in range(first_shared) if types[i] == "s")
    n_f_unshared = sum(1 for i in range(first_shared) if types[i] == "f")
    kv_s = n_s_unshared * window * n_kv * hd_s * 2 * 2 / MIB          # K and V, fp16
    kv_f = n_f_unshared * ctx * n_kv * hd_f * 2 * 2 / MIB
    # (the two producer layers are among the unshared ones: layer 22 sliding keeps its ring, layer 23 full is kept)
    rope = ctx * ((hd_s // 2) * 2 + (hd_f // 2) * 2) * 4 / MIB        # cos + sin, fp32, per position (all dims)
    scratch = 64.0                                                    # activations / prompt batches / commands (est.)

    rows = []
    for k in sorted(w, key=lambda k: -w[k]):
        rows.append((k, npars.get(k, 0) / 1e6, w[k]))
    total = weights + kv_s + kv_f + rope + scratch
    return dict(rows=rows, weights=weights, kv_s=kv_s, kv_f=kv_f, rope=rope, scratch=scratch, total=total,
                n_s_unshared=n_s_unshared, n_f_unshared=n_f_unshared, first_shared=first_shared)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opt = {a[2:].split("=", 1)[0]: (a.split("=", 1)[1] if "=" in a else "1") for a in sys.argv[1:] if a.startswith("--")}
    gguf = args[0]
    cache = opt.get("cache")
    ctx = int(opt.get("ctx", "8192"))
    q3 = tuple(opt.get("q3", "").split(",")) if opt.get("q3") else ()
    b = budget(gguf, ctx, q3, cache)
    print(f"{Path(gguf).name}: ctx {ctx}, q3 on {', '.join(q3) or 'nothing'} "
          f"(unshared layers {b['first_shared']}: {b['n_s_unshared']} sliding + {b['n_f_unshared']} full)")
    print(f"{'item':28s} {'M params':>10s} {'MiB':>9s}")
    for k, p, mb in b["rows"]:
        print(f"{k:28s} {p:10.1f} {mb:9.1f}")
    print(f"{'weights':28s} {'':10s} {b['weights']:9.1f}")
    print(f"{'KV sliding (ring)':28s} {'':10s} {b['kv_s']:9.1f}")
    print(f"{'KV full layers':28s} {'':10s} {b['kv_f']:9.1f}")
    print(f"{'RoPE tables':28s} {'':10s} {b['rope']:9.1f}")
    print(f"{'workspace (est.)':28s} {'':10s} {b['scratch']:9.1f}")
    print(f"{'TOTAL':28s} {'':10s} {b['total']:9.1f}   (ceiling {BLOCK_FULL} with 448 flex, {BLOCK_THIN} thin)")


if __name__ == "__main__":
    main()

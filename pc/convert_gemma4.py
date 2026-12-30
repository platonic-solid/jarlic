"""Convert a Gemma 4 (E4B / E2B / 12B Unified, text-only) BF16 GGUF into Jarlic's model file: q4i weights + a "PMG4"
index (chat/assets_gemma4/model.idx). See docs/gemma4/NOTES.md for the architecture and the tensor map.

PMG4:
  header 192 bytes as PMDL/PML1: "PMG4", n_layers, hidden, inter, n_heads, n_kv, head_dim (sliding: 256), vocab,
      max_seq, eos, eos2, eps, rope_theta (sliding), weights path (128), weights size, n_tensors
  16 uint32 at 192: hd_s, hd_f, window, ple_dim, sliding mask (low 32), sliding mask (high), n_shared,
      producer sliding | producer full << 8, softcap (float bits), embed_scale (float bits), ple_scale (float bits),
      rope_theta_full (float bits), rope rotated pairs (full), 0, 0, 0
  records (36 bytes "<QQIIQI") from 256:
      embed (q4i), final_norm (f32), ple_table (q4row), ple_model_proj (q4i), ple_proj_norm (f32)
      then per layer i:
        attn_norm, post_attention_norm, ffn_norm, post_ffw_norm, post_norm (f32), layer_scale (f32), q (q4i),
        q_norm (f32), [k (q4i), k_norm (f32), v (q4i)  -- non-consumer layers only], o (q4i), gate, up, down (q4i),
        inp_gate, proj (q4i)

Run: python convert_gemma4.py <gguf> [--out-dir DIR] [--name FILE] [--max-seq N] [--check]
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from q4 import quantize_q4, interleave_q4, dequantize_q4  # noqa: E402
from gguf_read import Gguf, LocalSource  # noqa: E402

ROOT = HERE.parent
NAME = "gemma-4-e4b-q4i"
OUT_DIR = ROOT / "models" / "gemma-4-e4b"
ASSETS = ROOT / "chat" / "assets_gemma4"


def arg(name, default=None):
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return default


def fbits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def bf16_round(a):
    u = np.float32(a).view(np.uint32)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return float(u.view(np.float32))


class Reader:
    def __init__(self, gguf_path):
        self.g = Gguf(LocalSource(gguf_path))
        self.t = self.g.tensors
        m = self.g.meta
        self.m = m
        self.n_layers = int(m["gemma4.block_count"])
        self.hidden = int(m["gemma4.embedding_length"])
        pat = m["gemma4.attention.sliding_window_pattern"]
        self.types = ["s" if pat[i] else "f" for i in range(self.n_layers)]
        self.n_shared = int(m["gemma4.attention.shared_kv_layers"])
        self.first_shared = self.n_layers - self.n_shared

    def chunks(self, name, step=None):
        """Yield (row0, rows, float32 [rows, cols]) over the bf16 tensor, a slice of rows at a time."""
        t = self.t[name]
        rows, cols = t.dims[1], t.dims[0]
        if step is None:
            step = max(64, (1 << 24) // (cols * 4)) // 64 * 64     # <= 64 MiB of float32 at a time
        for r0 in range(0, rows, step):
            r1 = min(rows, r0 + step)
            raw = self.g.read(t, r0 * cols * 2, (r1 - r0) * cols * 2)
            a = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(r1 - r0, cols)
            yield r0, r1 - r0, a

    def f32(self, name):
        t = self.t[name]
        raw = self.g.read(t, 0, t.nbytes)
        if t.type == 30:   # BF16 (1-element scalars)
            return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).copy()
        return np.frombuffer(raw, np.float32).copy()


def convert(gguf_path, out_dir, assets, max_seq, name=NAME, q3=()):
    out_dir.mkdir(parents=True, exist_ok=True)
    assets.mkdir(parents=True, exist_ok=True)
    R = Reader(gguf_path)
    m, T = R.m, R.t
    hd_s = int(m["gemma4.attention.key_length_swa"])
    hd_f = int(m["gemma4.attention.key_length"])
    window = int(m["gemma4.attention.sliding_window"])
    ple_dim = int(m["gemma4.embedding_length_per_layer_input"])
    eps = float(m["gemma4.attention.layer_norm_rms_epsilon"])
    softcap = float(m["gemma4.final_logit_softcapping"])
    n_heads = int(m["gemma4.attention.head_count"])
    n_kv = int(m["gemma4.attention.head_count_kv"])
    hidden = int(m["gemma4.embedding_length"])
    inter = int(m["gemma4.feed_forward_length"])
    vocab = int(T["token_embd.weight"].dims[1])
    theta_s = float(m["gemma4.rope.freq_base_swa"])
    theta_f = float(m["gemma4.rope.freq_base"])
    producer = {}
    for i in range(R.first_shared - 1, -1, -1):
        producer.setdefault(R.types[i], i)

    bin_path = out_dir / f"{name}.bin"
    tensors, offset = [], 0

    with open(bin_path, "wb") as f:
        def put(key, data, rows=0, cols=0, scales=0, fmt=0):
            nonlocal offset
            pad = (-offset) % 256
            if pad:
                f.write(b"\0" * pad)
                offset += pad
            if isinstance(data, np.ndarray):
                data = data.tobytes()
            f.write(data)
            tensors.append(dict(key=key, offset=offset, size=len(data), rows=rows, cols=cols, scales=scales, fmt=fmt))
            offset += len(data)

        def put_norm(key, arr):
            put(key, arr.astype(np.float32).tobytes(), fmt=0)

        def put_q4i(key, gguf_name):
            t = T[gguf_name]
            rows, cols = t.dims[1], t.dims[0]
            assert rows % 64 == 0 and cols % 32 == 0, (key, rows, cols)
            nb = cols // 32
            nib = np.empty((rows // 64, nb, 64, 16), np.uint8)
            sc = np.empty((rows // 64, nb, 64), np.float16)
            for r0, rn, a in R.chunks(gguf_name):
                assert r0 % 64 == 0
                packed, d16 = quantize_q4(a)
                k0, k1 = r0 // 64, (r0 + rn) // 64
                nib[k0:k1] = packed.reshape(rn // 64, 64, nb, 16).transpose(0, 2, 1, 3)
                sc[k0:k1] = d16.reshape(rn // 64, 64, nb).transpose(0, 2, 1)
            nib = np.ascontiguousarray(nib)
            sc = np.ascontiguousarray(sc).tobytes()
            put(key, nib.tobytes() + sc, rows=rows, cols=cols, scales=nib.nbytes, fmt=3)

        def put_q4row(key, gguf_name):
            """q4row (fmt 4): per row, cols/2 nibble bytes then cols/32 fp16 scales."""
            t = T[gguf_name]
            rows, cols = t.dims[1], t.dims[0]
            rb = cols // 2 + cols // 16
            buf = bytearray(rows * rb)
            for r0, rn, a in R.chunks(gguf_name):
                packed, d16 = quantize_q4(a)
                for k in range(rn):
                    at = (r0 + k) * rb
                    buf[at:at + cols // 2] = packed[k].tobytes()
                    buf[at + cols // 2:at + rb] = d16[k].tobytes()
            put(key, bytes(buf), rows=rows, cols=cols, scales=cols // 2, fmt=4)

        embed_scale = bf16_round(hidden ** 0.5)
        ple_scale = bf16_round(ple_dim ** 0.5)
        put_q4i("embed", "token_embd.weight")
        put_norm("final_norm", R.f32("output_norm.weight"))
        put_q4row("ple_table", "per_layer_token_embd.weight")
        put_q4i("ple_model_proj", "per_layer_model_proj.weight")
        put_norm("ple_proj_norm", R.f32("per_layer_proj_norm.weight"))
        print(f"globals done, {offset / 2**20:.0f} MiB", flush=True)
        for i in range(R.n_layers):
            p = f"blk.{i}."
            full = R.types[i] == "f"
            consumer = i >= R.first_shared
            hd = hd_f if full else hd_s
            for nm in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm", "post_norm"):
                put_norm(f"{i}.{nm}", R.f32(p + nm + ".weight"))
            put_norm(f"{i}.layer_scale", R.f32(p + "layer_output_scale.weight"))
            put_q4i(f"{i}.q", p + "attn_q.weight")
            put_norm(f"{i}.q_norm", R.f32(p + "attn_q_norm.weight"))
            if not consumer:
                put_q4i(f"{i}.k", p + "attn_k.weight")
                put_norm(f"{i}.k_norm", R.f32(p + "attn_k_norm.weight"))
                put_q4i(f"{i}.v", p + "attn_v.weight")
            put_q4i(f"{i}.o", p + "attn_output.weight")
            put_q4i(f"{i}.gate", p + "ffn_gate.weight")
            put_q4i(f"{i}.up", p + "ffn_up.weight")
            put_q4i(f"{i}.down", p + "ffn_down.weight")
            put_q4i(f"{i}.inp_gate", p + "inp_gate.weight")
            put_q4i(f"{i}.proj", p + "proj.weight")
            print(f"layer {i + 1}/{R.n_layers} done, {offset / 2**20:.0f} MiB", end="\r", flush=True)
    print(f"\nweights {bin_path}: {offset / 2**20:.1f} MiB, {len(tensors)} tensors")

    smask = sum((1 << i) for i in range(R.n_layers) if R.types[i] == "s")
    head = struct.pack("<4s10I2f128sQI", b"PMG4", R.n_layers, hidden, inter, n_heads, n_kv, hd_s, vocab, max_seq,
                       1, 106, eps, theta_s, f"/data/{name}.bin".encode(), offset, len(tensors))
    ext = struct.pack("<16I", hd_s, hd_f, window, ple_dim, smask & 0xFFFFFFFF, smask >> 32, R.n_shared,
                      producer["s"] | producer["f"] << 8, fbits(softcap), fbits(embed_scale), fbits(ple_scale),
                      fbits(theta_f), 64, 0, 0, 0)
    recs = b"".join(struct.pack("<QQIIQI", t["offset"], t["size"], t["rows"], t["cols"], t["scales"], t["fmt"])
                    for t in tensors)
    (assets / "model.idx").write_bytes(head + ext + recs)
    (out_dir / "model.json").write_text(json.dumps(dict(meta={k: v for k, v in m.items() if isinstance(v, (int, float, str))},
                                                        size=offset, tensors=tensors), indent=1))
    print(f"index {assets / 'model.idx'}: PMG4, {len(tensors)} records, sliding mask {smask:#x}, "
          f"producers s={producer['s']} f={producer['f']}")
    return tensors


def check(gguf_path, out_dir, tensors, name=NAME):
    """Read back a few tensors and compare with quantize_q4 of the source."""
    R = Reader(gguf_path)
    bin_path = out_dir / f"{name}.bin"
    ok = True
    for key in ("embed", "3.q", "5.q", "23.k", "23.v", "3.gate", "3.down", "3.inp_gate", "3.proj",
                "ple_model_proj", "final_norm", "3.q_norm", "3.layer_scale"):
        t = next(x for x in tensors if x["key"] == key)
        with open(bin_path, "rb") as f:
            f.seek(t["offset"])
            blob = f.read(t["size"])
        if t["fmt"] == 3:
            ii, leaf = (None, key) if "." not in key else (int(key.split(".")[0]), key.split(".")[1])
            nm = {"embed": "token_embd.weight", "ple_model_proj": "per_layer_model_proj.weight"}.get(leaf)
            if nm is None:
                nm = f"blk.{ii}." + {"q": "attn_q", "k": "attn_k", "v": "attn_v", "o": "attn_output", "gate": "ffn_gate",
                                      "up": "ffn_up", "down": "ffn_down", "inp_gate": "inp_gate", "proj": "proj"}[leaf] + ".weight"
            good = True
            rows, cols = t["rows"], t["cols"]
            nb = cols // 32
            nib = np.frombuffer(blob[:t["scales"]], np.uint8).reshape(rows // 64, nb, 64, 16)
            sc = np.frombuffer(blob[t["scales"]:], np.float16).reshape(rows // 64, nb, 64)
            for r0, rn, a in R.chunks(nm):
                packed, d16 = quantize_q4(a)
                k0, k1 = r0 // 64, (r0 + rn) // 64
                good &= bool((nib[k0:k1] == packed.reshape(rn // 64, 64, nb, 16).transpose(0, 2, 1, 3)).all())
                good &= bool((sc[k0:k1] == d16.reshape(rn // 64, 64, nb).transpose(0, 2, 1)).all())
        elif t["fmt"] == 4:
            rows, cols = t["rows"], t["cols"]
            rb = cols // 2 + cols // 16
            good = True
            for r0, rn, a in R.chunks("per_layer_token_embd.weight"):
                packed, d16 = quantize_q4(a)
                for k in range(rn):
                    row = blob[(r0 + k) * rb:(r0 + k + 1) * rb]
                    good &= row[:cols // 2] == packed[k].tobytes() and row[cols // 2:] == d16[k].tobytes()
        else:
            tsrc = R.f32({"final_norm": "output_norm.weight", "ple_proj_norm": "per_layer_proj_norm.weight",
                          "3.q_norm": "blk.3.attn_q_norm.weight", "3.layer_scale": "blk.3.layer_output_scale.weight"}[key])
            arr = np.frombuffer(blob, np.float32)
            good = bool((arr == tsrc).all())
        print(f"check {key:14s} fmt {t['fmt']} {t['rows']}x{t['cols']}: {good}")
        ok &= good
    return ok


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    gguf = Path(args[0])
    od = Path(arg("out-dir", str(OUT_DIR)))
    assets = Path(arg("assets", str(ASSETS)))
    ms = int(arg("max-seq", "8192"))
    nm = arg("name", NAME)
    if "--check" in sys.argv and (od / "model.json").exists():
        tensors = json.loads((od / "model.json").read_text())["tensors"]
    else:
        tensors = convert(gguf, od, assets, ms, nm)
    if "--check" in sys.argv:
        sys.exit(0 if check(gguf, od, tensors, nm) else 1)

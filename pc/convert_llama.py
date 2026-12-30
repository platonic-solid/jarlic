"""Convert a Hugging Face Llama (Llama 3.x) checkpoint into Jarlic's PS4 model file: q4i weights + a "PML1" index.

Format (Jarlic's own; differs from PMDL/PMQ5, see pc/export_chat.py):
  header, 192 bytes, same as PMDL: "<4s10I2f128sQI" = magic "PML1", n_layers, hidden, inter, n_heads, n_kv,
      head_dim, vocab, max_seq, eos (eos_token_id), eos2 (<|eot_id|>), eps, rope_theta, weights path (128),
      weights size, n_tensors
  then 8 uint32 at 192: rope_dim, rope_kind (0 plain, 1 llama3 scaling), flags (bit 0 untied lm_head = has_head), 0,
      rope factor (float bits), low_freq_factor (float bits), high_freq_factor (float bits),
      original_max_position_embeddings
  records (36 bytes "<QQIIQI": offset, size, rows, cols, scales, fmt) from 224, in this order:
      embed, final_norm, then per layer: attn_norm, mlp_norm, wqkv, wo, wgu, wdown; then lm_head if untied
  fmt: 0 f32 (norms: rows = cols = 0), 3 q4i (pc/q4.py: interleave_q4; scales = byte length of the nibble part)

Run: python convert_llama.py [--model-dir DIR] [--out-dir DIR] [--name FILE] [--max-seq N] [--q3-gate-up] [--check]
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from q4 import quantize_q4, interleave_q4  # noqa: E402
from q3 import quantize_q3, interleave_q3  # noqa: E402
from llama_ref import LazyWeights  # noqa: E402

ROOT = HERE.parent
NAME = "llama-3.2-3b-q4i"
MODEL_DIR = ROOT / "models" / "Llama-3.2-3B"
OUT_DIR = ROOT / "models" / "llama-3.2-3b"


def arg(name, default=None):
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return default


def fbits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def deinterleave_q4(nib, sc, rows, cols):
    """Inverse of q4.interleave_q4: back to packed [rows, cols / 2] and scales [rows, cols / 32]."""
    nb = cols // 32
    p = np.frombuffer(nib, np.uint8).reshape(rows // 64, nb, 64, 16).transpose(0, 2, 1, 3).reshape(rows, nb * 16)
    s = np.frombuffer(sc, np.float16).reshape(rows // 64, nb, 64).transpose(0, 2, 1).reshape(rows, nb)
    return np.ascontiguousarray(p), np.ascontiguousarray(s)


def convert(model_dir, out_dir, max_seq, name=NAME, q3_gu=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((model_dir / "config.json").read_text())
    w = LazyWeights(model_dir)
    n_layers = cfg["num_hidden_layers"]
    hidden, inter = cfg["hidden_size"], cfg["intermediate_size"]
    n_heads, n_kv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    hd = cfg.get("head_dim") or hidden // n_heads
    vocab = cfg["vocab_size"]
    tied = bool(cfg.get("tie_word_embeddings", False))
    rs = cfg.get("rope_scaling") or {}
    rope_kind = 1 if rs.get("rope_type", rs.get("type")) == "llama3" else 0
    eos = int(cfg.get("eos_token_id", 2))
    eos2 = 128009 if rope_kind else eos          # <|eot_id|> for Llama 3.x

    bin_path = out_dir / f"{name}.bin"
    tensors, offset = [], 0

    with open(bin_path, "wb") as f:
        def put(key, data, rows=0, cols=0, scales=0, fmt=0):
            nonlocal offset
            pad = (-offset) % 256
            if pad:
                f.write(b"\0" * pad)
                offset += pad
            f.write(data)
            tensors.append(dict(key=key, offset=offset, size=len(data), rows=rows, cols=cols, scales=scales, fmt=fmt))
            offset += len(data)

        def put_norm(key, arr):
            put(key, arr.astype(np.float32).tobytes())

        def put_q4i(key, mat):
            packed, d16 = quantize_q4(mat if mat.dtype == np.float32 else mat.astype(np.float32))
            nib, sc = interleave_q4(packed, d16)
            put(key, nib + sc, rows=mat.shape[0], cols=mat.shape[1], scales=len(nib), fmt=3)

        def put_q3i(key, mat):   # q3i (pc/q3.py): 3.5 bits a weight, for the largest matrices (gate/up)
            q, d16 = quantize_q3(mat if mat.dtype == np.float32 else mat.astype(np.float32))
            wb, sb = interleave_q3(q, d16)
            put(key, wb + sb, rows=mat.shape[0], cols=mat.shape[1], scales=len(wb), fmt=5)

        put_q4i("embed", w["model.embed_tokens.weight"])
        put_norm("final_norm", w["model.norm.weight"])
        for i in range(n_layers):
            p = f"model.layers.{i}."
            put_norm(f"{i}.attn_norm", w[p + "input_layernorm.weight"])
            put_norm(f"{i}.mlp_norm", w[p + "post_attention_layernorm.weight"])
            put_q4i(f"{i}.wqkv", np.concatenate([w[p + "self_attn.q_proj.weight"], w[p + "self_attn.k_proj.weight"],
                                                 w[p + "self_attn.v_proj.weight"]]))
            put_q4i(f"{i}.wo", w[p + "self_attn.o_proj.weight"])
            wgu = np.concatenate([w[p + "mlp.gate_proj.weight"], w[p + "mlp.up_proj.weight"]])
            if q3_gu:
                put_q3i(f"{i}.wgu", wgu)
            else:
                put_q4i(f"{i}.wgu", wgu)
            put_q4i(f"{i}.wdown", w[p + "mlp.down_proj.weight"])
            print(f"layer {i + 1}/{n_layers} done, {offset / 2**20:.0f} MiB", end="\r", flush=True)
        if not tied:
            put_q4i("lm_head", w["lm_head.weight"])
    print(f"\nweights {bin_path}: {offset / 2**20:.1f} MiB, {len(tensors)} tensors")

    head = struct.pack("<4s10I2f128sQI", b"PML1", n_layers, hidden, inter, n_heads, n_kv, hd, vocab, max_seq,
                       eos, eos2, float(cfg["rms_norm_eps"]), float(cfg["rope_theta"]),
                       f"/data/{name}.bin".encode(), offset, len(tensors))
    ext = struct.pack("<8I", hd, rope_kind, 0 if tied else 1, 0,
                      fbits(rs.get("factor", 1.0)), fbits(rs.get("low_freq_factor", 1.0)),
                      fbits(rs.get("high_freq_factor", 4.0)), int(rs.get("original_max_position_embeddings", 8192)))
    recs = b"".join(struct.pack("<QQIIQI", t["offset"], t["size"], t["rows"], t["cols"], t["scales"], t["fmt"])
                    for t in tensors)
    (out_dir / "model.idx").write_bytes(head + ext + recs)
    (out_dir / "model.json").write_text(json.dumps(dict(config=cfg, size=offset, tensors=tensors), indent=1))
    print(f"index {out_dir / 'model.idx'}: PML1, {len(tensors)} records, rope_kind {rope_kind}, tied {tied}")
    return tensors


def check(model_dir, out_dir, tensors, name=NAME):
    """Read the written weights back and confirm the index records match (deinterleave == quantize)."""
    cfg = json.loads((model_dir / "config.json").read_text())
    w = LazyWeights(model_dir)
    bin_path = out_dir / f"{name}.bin"
    ok = True
    for key in ("embed", "3.wqkv", "3.wgu", "3.wdown", "final_norm"):
        t = next(x for x in tensors if x["key"] == key)
        with open(bin_path, "rb") as f:
            f.seek(t["offset"])
            blob = f.read(t["size"])
        if t["fmt"] == 5:   # q3i: words + scales, the size the layout gives
            same = t["size"] == t["rows"] * (t["cols"] // 32) * 12 + t["rows"] * (t["cols"] // 32) * 2
            print(f"check {key:12s} fmt 5 {t['rows']}x{t['cols']} size ok: {same}")
            ok &= same
            continue
        if t["fmt"] == 3:
            if key == "embed":
                src = w["model.embed_tokens.weight"]
            else:
                p = f"model.layers.{key.split('.')[0]}."
                if key.endswith("wqkv"):
                    src = np.concatenate([w[p + "self_attn.q_proj.weight"], w[p + "self_attn.k_proj.weight"],
                                          w[p + "self_attn.v_proj.weight"]])
                elif key.endswith("wgu"):
                    src = np.concatenate([w[p + "mlp.gate_proj.weight"], w[p + "mlp.up_proj.weight"]])
                else:
                    src = w[p + "mlp.down_proj.weight"]
            packed, d16 = quantize_q4(src.astype(np.float32))
            p2, s2 = deinterleave_q4(blob[:t["scales"]], blob[t["scales"]:], t["rows"], t["cols"])
            same = bool((p2 == packed).all() and (s2 == d16).all())
        else:
            same = bool((np.frombuffer(blob, np.float32) == w["model.norm.weight"].astype(np.float32)).all())
        print(f"check {key:12s} fmt {t['fmt']} {t['rows']}x{t['cols']} scales {t['scales']}: {same}")
        ok &= same
    return ok


if __name__ == "__main__":
    md = Path(arg("model-dir", str(MODEL_DIR)))
    od = Path(arg("out-dir", str(OUT_DIR)))
    ms = int(arg("max-seq", "4096"))
    nm = arg("name", NAME)
    if "--check" in sys.argv and (od / "model.json").exists():
        tensors = json.loads((od / "model.json").read_text())["tensors"]
    else:
        tensors = convert(md, od, ms, nm, q3_gu="--q3-gate-up" in sys.argv)
    if "--check" in sys.argv:
        sys.exit(0 if check(md, od, tensors, nm) else 1)

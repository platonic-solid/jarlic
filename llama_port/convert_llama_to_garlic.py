#!/usr/bin/env python3
"""
Convert a Hugging Face Llama/Mistral safetensors model into a single
aligned Q4 binary weight file + garlic_config.json sidecar.

Requirements: pip install numpy safetensors
"""
import argparse
import json
from pathlib import Path
import numpy as np
from safetensors import safe_open

# TODO(garlic): adjust ALIGN_BYTES and Q4 packing layout to match Garlic's
# existing Q4 OpenCL kernel expectations (see pc/ scripts in garlic-llm).
ALIGN_BYTES = 256
DEFAULT_GROUP_SIZE = 32


def align_offset(offset: int, align: int = ALIGN_BYTES) -> int:
    return (offset + align - 1) & ~(align - 1)


def quantize_q4_rowwise(tensor: np.ndarray, group_size: int = DEFAULT_GROUP_SIZE) -> bytes:
    """
    Symmetric INT4 quantization per group of `group_size` weights along the last dim.
    Packed format per group: [FP16 scale (2 bytes)] + [group_size // 2 packed nibble bytes].
    """
    assert tensor.ndim == 2, f"Expected 2D matrix, got {tensor.shape}"
    rows, cols = tensor.shape
    assert cols % group_size == 0, f"cols ({cols}) must divide by group_size ({group_size})"

    w = tensor.astype(np.float32).reshape(rows, cols // group_size, group_size)
    max_abs = np.max(np.abs(w), axis=-1, keepdims=True)
    scales = np.where(max_abs > 0, max_abs / 7.0, 1.0).astype(np.float16)

    q = np.clip(np.round(w / scales.astype(np.float32)), -8, 7).astype(np.int8)
    # Shift [-8, 7] -> [0, 15] and pack two 4-bit values per uint8 byte
    u = (q + 8).astype(np.uint8)
    packed = (u[..., 0::2] | (u[..., 1::2] << 4))

    # Interleave per-group: [2-byte fp16 scale][packed nibbles]
    scale_bytes = scales.view(np.uint8)  # (rows, n_groups, 2)
    combined = np.concatenate([scale_bytes, packed], axis=-1)
    return combined.tobytes()


def build_tensor_index(model_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for st_path in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(st_path), framework="np") as f:
            for key in f.keys():
                index[key] = st_path
    return index


def load_tensor(name: str, index: dict[str, Path]) -> np.ndarray:
    if name not in index:
        raise KeyError(f"Missing tensor in safetensors: {name}")
    with safe_open(str(index[name]), framework="np") as f:
        return f.get_tensor(name)


def write_aligned(fout, data: bytes, offset: int) -> tuple[int, int]:
    aligned = align_offset(offset)
    if aligned > offset:
        fout.write(b"\x00" * (aligned - offset))
    fout.write(data)
    return aligned, aligned + len(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="HF model directory with config.json + *.safetensors")
    ap.add_argument("--out-dir", required=True, help="Output directory for weights.bin + garlic_config.json")
    ap.add_argument("--group-size", type=int, default=DEFAULT_GROUP_SIZE)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hf_cfg = json.loads((model_dir / "config.json").read_text())
    index = build_tensor_index(model_dir)

    n_layers = hf_cfg["num_hidden_layers"]
    dim = hf_cfg["hidden_size"]
    n_heads = hf_cfg["num_attention_heads"]
    n_kv_heads = hf_cfg.get("num_key_value_heads", n_heads)
    head_dim = hf_cfg.get("head_dim", dim // n_heads)
    sliding_window = hf_cfg.get("sliding_window") or 0
    tied = bool(hf_cfg.get("tie_word_embeddings", False))

    offsets: dict[str, dict] = {}
    cursor = 0
    bin_path = out_dir / "weights.bin"

    def emit_f16(name: str, key: str):
        nonlocal cursor
        arr = load_tensor(name, index).astype(np.float16).tobytes()
        start, cursor = write_aligned(fout, arr, cursor)
        offsets[key] = {"offset": start, "bytes": len(arr), "dtype": "fp16"}

    def emit_q4(name: str, key: str):
        nonlocal cursor
        blob = quantize_q4_rowwise(load_tensor(name, index), args.group_size)
        start, cursor = write_aligned(fout, blob, cursor)
        offsets[key] = {"offset": start, "bytes": len(blob), "dtype": "q4_g32"}

    with open(bin_path, "wb") as fout:
        # Embeddings in FP16 for fast direct lookup (or switch to emit_q4 to save VRAM)
        emit_f16("model.embed_tokens.weight", "tok_embeddings")

        for l in range(n_layers):
            p = f"model.layers.{l}"
            emit_f16(f"{p}.input_layernorm.weight", f"layers.{l}.attn_norm")
            emit_q4(f"{p}.self_attn.q_proj.weight", f"layers.{l}.wq")
            emit_q4(f"{p}.self_attn.k_proj.weight", f"layers.{l}.wk")
            emit_q4(f"{p}.self_attn.v_proj.weight", f"layers.{l}.wv")
            emit_q4(f"{p}.self_attn.o_proj.weight", f"layers.{l}.wo")
            emit_f16(f"{p}.post_attention_layernorm.weight", f"layers.{l}.ffn_norm")
            emit_q4(f"{p}.mlp.gate_proj.weight", f"layers.{l}.w_gate")
            emit_q4(f"{p}.mlp.up_proj.weight", f"layers.{l}.w_up")
            emit_q4(f"{p}.mlp.down_proj.weight", f"layers.{l}.w_down")

        emit_f16("model.norm.weight", "final_norm")
        if not tied and "lm_head.weight" in index:
            emit_q4("lm_head.weight", "lm_head")

    out_cfg = {
        "arch": "ARCH_MISTRAL_SWA" if sliding_window > 0 else "ARCH_LLAMA_GQA",
        "quant_type": "QUANT_Q4_G32",
        "group_size": args.group_size,
        "row_align_bytes": ALIGN_BYTES,
        "vocab_size": hf_cfg["vocab_size"],
        "dim": dim,
        "hidden_dim": hf_cfg["intermediate_size"],
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "max_seq_len": args.max_seq_len,
        "sliding_window": sliding_window,
        "rope_theta": float(hf_cfg.get("rope_theta", 10000.0)),
        "norm_eps": float(hf_cfg.get("rms_norm_eps", 1e-5)),
        "tie_word_embeddings": tied,
        "bos_token_id": hf_cfg.get("bos_token_id", 1),
        "eos_token_id": hf_cfg.get("eos_token_id", 2),
        "total_weight_bytes": cursor,
        "tensors": offsets,
    }
    (out_dir / "garlic_config.json").write_text(json.dumps(out_cfg, indent=2))
    print(f"Wrote {bin_path} ({cursor / (1024**3):.2f} GiB) and garlic_config.json")


if __name__ == "__main__":
    main()

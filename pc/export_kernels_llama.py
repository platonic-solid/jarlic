"""Jarlic: the Llama kernels: shaders/llama.cl -> <out>/kernels.bin (default chat/assets_llama).

The shape is compiled in: --head-dim (128 for 3B/8B, 64 for 1B), --rope-dim (default: the head dim), --max-seq (must
equal the PML1 index's max_seq), --out (the assets folder). The file is compiled with the OpenCL C the toolchain's
zig has; --defs goes through to the compiler as -D flags.

Run: python export_kernels_llama.py [--head-dim=64] [--rope-dim=64] [--max-seq=4096] [--out=chat/assets_llama_1b]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_chat  # noqa: E402


def arg(name, default=None):
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return default


if __name__ == "__main__":
    hd = arg("head-dim", "128")
    rd = arg("rope-dim", hd)
    ms = arg("max-seq", "4096")
    out = Path(arg("out", str(HERE.parent / "chat" / "assets_llama")))
    out.mkdir(parents=True, exist_ok=True)
    export_chat.OUT = out
    export_chat.CLANG = export_chat.CLANG + [f"-DHEAD_DIM={hd}", f"-DROPE_DIM={rd}", f"-DMAX_SEQ={ms}"]
    export_chat.export_kernels("llama")

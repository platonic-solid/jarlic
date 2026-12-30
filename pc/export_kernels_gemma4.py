"""Jarlic: the Gemma 4 E4B kernels: shaders/gemma4.cl -> <out>/kernels.bin (default chat/assets_gemma4).

The shape is compiled in: --max-seq (the full-attention layers' cache; must equal the PMG4 index's max_seq) and
--window (the sliding layers' ring; must equal the index's window, a multiple of 64). The file is compiled with the
OpenCL C the toolchain's zig has; --defs goes through to the compiler as -D flags.

Run: python export_kernels_gemma4.py [--max-seq=8192] [--window=512] [--out=chat/assets_gemma4]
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
    ms = arg("max-seq", "8192")
    win = arg("window", "512")
    out = Path(arg("out", str(HERE.parent / "chat" / "assets_gemma4")))
    out.mkdir(parents=True, exist_ok=True)
    export_chat.OUT = out
    export_chat.CLANG = export_chat.CLANG + [f"-DMAX_SEQ={ms}", f"-DWINDOW={win}"]
    export_chat.export_kernels("gemma4")

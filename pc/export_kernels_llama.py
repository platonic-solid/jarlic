"""Jarlic: the Llama kernels: shaders/llama.cl -> chat/assets_llama/kernels.bin.

Run: python export_kernels_llama.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_chat  # noqa: E402

if __name__ == "__main__":
    final = HERE.parent / "chat" / "assets_llama"
    final.mkdir(parents=True, exist_ok=True)
    export_chat.OUT = final
    export_chat.export_kernels("llama")

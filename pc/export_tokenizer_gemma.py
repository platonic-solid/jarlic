"""Write chat/assets_gemma4/tokenizer.bin for Gemma 4 (GemmaTokenizer / BF16 GGUF): the PTOK container of
pc/export_chat.py, magic "PTKG" (chat/tokenizer.c: Gemma mode), same layout:

  "PTKG", n_vocab, n_merges, byte_id[256], per token: flag(1), len(2), bytes, then merges (a, b, a+b) 12 bytes each.

Gemma's tokenizer is SentencePiece-style BPE on text whose spaces are U+2581 (▁): normalizer Replace(" "→"▁"), BPE
merges over the whole text (no Qwen/Llama pre-token regex), byte fallback with the 256 `<0xXX>` tokens.
Here the tokens' bytes are the *display* form (▁ written as a plain space, so the UI/API print them as they read);
the `<0xXX>` byte tokens keep the single raw byte they stand for. The flag byte: bit 0 special (added_tokens, as
before), bit 1 a byte token. tok_load builds a codepoint -> id table from these bytes (space read as ▁).

Run: python export_tokenizer_gemma.py [tokenizer.json] [--out=chat/assets_gemma4/tokenizer.bin]
                                     [--cases=FILE]   (hex text + expected ids for tests/tokenizer_gemma_test.c)
"""
import json
import re
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL_DIR = ROOT / "models" / "gemma-4-E4B"
OUT = ROOT / "chat" / "assets_gemma4" / "tokenizer.bin"
BYTE_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")
SP = "\u2581"


def arg(name, default=None):
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return default


def export(model_dir, out):
    tj = json.loads((Path(model_dir) / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = tj["model"]["vocab"]
    merges = tj["model"]["merges"]
    added = tj["added_tokens"]
    n = max(max(vocab.values()), max(a["id"] for a in added)) + 1
    raw = [b""] * n
    flag = [0] * n
    byte_id = [0] * 256
    for tok, i in vocab.items():
        m = BYTE_RE.match(tok)
        if m:
            b = int(m.group(1), 16)
            raw[i] = bytes([b])
            flag[i] = 2
            byte_id[b] = i
        else:
            raw[i] = tok.replace(SP, " ").encode("utf-8")
    if not all(byte_id):
        raise SystemExit("a byte token is missing")
    for a in added:
        raw[a["id"]] = a["content"].encode("utf-8")
        flag[a["id"]] = 1
    mrec = []
    for a, b in merges:
        ab = a + b
        if ab not in vocab:
            raise SystemExit(f"merge {a!r}+{b!r} has no token")
        mrec.append(struct.pack("<III", vocab[a], vocab[b], vocab[ab]))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = struct.pack("<4sII", b"PTKG", n, len(mrec)) + struct.pack("<256I", *byte_id)
    data += b"".join(struct.pack("<BH", flag[i], len(r)) + r for i, r in enumerate(raw))
    data += b"".join(mrec)
    out.write_bytes(data)
    nsp = sum(1 for t in vocab if SP in t)
    print(f"tokenizer.bin (PTKG, Gemma 4): {n} tokens ({nsp} with ▁), {len(mrec)} merges, {len(data) / 1e6:.2f} MB -> {out}")
    return out


CASES = [
    "The capital of France is",
    "What is the capital of France?",
    "Hola, ¿qué tal? Hello world 123 =====",
    "  leading spaces and  double  spaces ",
    "line one\nline two\n\nline four\n",
    "\n\n\n",
    "tabs\tand\r\nnewlines\r\n",
    "Hello, world! It's 2026; can't stop.",
    "¿Qué es esto? ¡Hola! — «guillemets»…",
    "Привет, мир! Это тест.",
    "你好世界，这是一个测试。",
    "こんにちは世界。テストです。",
    "สวัสดีชาวโลก",
    "😀😃😄 👨‍👩‍👧‍👦 🇺🇸 ❤️",
    "1234567890 3.14159 100% $50 #tag @user",
    "<|turn>user\nWhat is the capital of France?<turn|>\n<|turn>model\n",
    "def f(x):\n    return x ** 2  # comment\n",
    "a" * 300,
    "aa" * 250,
    " " * 80 + "word",
    "The quick brown fox jumps over the lazy dog. " * 12,
    "0123456789" * 40,
    "https://example.com/path?query=value&x=1#frag",
    "e=mc², ½ + ¼ = ¾, ±√∞",
    "\u00a0non\u00a0breaking\u00a0spaces\u00a0",
    "multiple     spaces     between     words",
]


def cases(model_dir, path):
    from tokenizers import Tokenizer
    tj = json.loads((Path(model_dir) / "tokenizer.json").read_text(encoding="utf-8"))
    tj["added_tokens"] = []   # (the engine's encode is plain text: special tokens are put in by the templates as ids;
    tk = Tokenizer.from_str(json.dumps(tj))   #  so the cases are what tokenizers gives without matching added tokens)
    lines = []
    for t in CASES:
        ids = tk.encode(t, add_special_tokens=False).ids
        dec = tk.decode(ids, skip_special_tokens=False)
        if dec != t:
            print(f"warning: HF decode differs for {t!r}: {dec!r}")
        lines.append(t.encode("utf-8").hex() + "\t" + ",".join(map(str, ids)))
    Path(path).write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} cases -> {path}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    md = Path(args[0]) if args else MODEL_DIR
    out = export(md, arg("out", str(OUT)))
    if arg("cases"):
        cases(md, arg("cases"))

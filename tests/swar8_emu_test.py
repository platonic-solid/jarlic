"""The 9B's 8-token SWAR kernels (shaders/swar8.h) as compiled for the console (gfx701), run in the emulator
(pc/gcn_emu.py): issue #63.2 lets one dispatch run 1 << lg sets of 8 tokens (lg in acc's bits 8+, the set index in
GID's low lg bits, a tile's sets neighbouring groups). For every swar_mv8_* / swar3_mv8_* kernel, 2 and 4 sets in one
dispatch must give bit for bit what the same kernel gives one set a dispatch (lg 0), with the accumulate flag 0 and 1,
for q4s and q3s. The split-K kernel (one set a dispatch, lg 0, as the engine runs it) is only checked to run cleanly
and write non-zero parts.

Run (from the repository's root): python tests/swar8_emu_test.py [asm]
    (GARLIC_TOOLCHAIN = the folder with zig/; asm: a chat_lab.s to use instead of compiling shaders/chat_lab.cl)
"""
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pc"))
import gcn_emu as emu  # noqa: E402
from gpu import CLANG  # noqa: E402

# name, waves a workgroup, split-K parts, weight format (6: q4s, 8: q3s)
KERNELS = [("swar_mv8_w8", 8, 1, 6), ("swar_mv8_w8_r4", 8, 1, 6), ("swar_mv8_w4_r2_o5", 4, 1, 6),
           ("swar_mv8_w4_r2", 4, 1, 6),
           ("swar_mv8_w8_s2", 8, 2, 6), ("swar3_mv8_w8", 8, 1, 8), ("swar3_mv8_w4", 4, 1, 8),
           ("swar3_mv8_w4_r2", 4, 1, 8)]

fails = checks = 0


def check(cond, what):
    global fails, checks
    checks += 1
    print(f"  {'ok  ' if cond else 'FAIL'} {what}", flush=True)
    if not cond:
        fails += 1


def case(asm, name, waves, split, fmt, sets, acc, M=256, K=192, seed=7):
    """The kernel on random data for `sets` sets of 8 tokens: one set a dispatch (lg 0) against `sets` sets in one
    dispatch (lg = log2 sets). Returns whether their bits are the same."""
    rng = np.random.default_rng(seed)
    nb, tiles, nt = K // 32, M // 128, 8 * sets
    w = rng.integers(0, 2**32, tiles * nb * (128 * 4 if fmt == 6 else 384), dtype=np.uint32)
    sc = rng.uniform(0.0005, 0.05, size=tiles * nb * 64 * 2).astype(np.float16)
    x8 = rng.integers(-127, 128, size=(nt, K)).astype(np.int32)
    dx = rng.uniform(0.0005, 0.05, size=(nt, nb)).astype(np.float32)
    init = rng.integers(-10000, 10000, size=(nt, nb)).astype(np.int32)
    y0 = rng.standard_normal((nt * split, M)).astype(np.float32)

    def go(lg, tok0, nsets):
        k = emu.parse_kernel(asm, name)
        mem = emu.Memory(64 << 20)
        put = lambda arr: (lambda a: (mem.write(a, arr), a)[1])(mem.alloc(max(np.asarray(arr).nbytes, 4)))
        aw, asc, ax8, adx, ainit = put(w), put(sc), put(x8), put(dx), put(init)
        nrows = nsets * 8 * split
        ay = put(np.zeros(nt * split * M, np.float32))
        if acc:
            mem.write(ay, y0[tok0 * split:tok0 * split + nrows])
        ka = emu.pack_args("ppppppuuup", aw, asc, ax8 + tok0 * K * 4, adx + tok0 * nb * 4, ainit + tok0 * nb * 4, ay,
                           K, M, acc | (lg << 8), 0)
        emu.run(k, mem, tiles * split * (1 << lg), 64 * waves, ka)
        return mem.read(ay, nrows * M).reshape(nrows, M).copy()

    sep = np.concatenate([go(0, 8 * s, 1) for s in range(sets)], axis=0)
    if split > 1:   # (one set a dispatch, as the engine runs it: nothing ran sets together)
        return bool(np.isfinite(sep).all()) and float(np.abs(sep).max()) > 0
    bat = go({2: 1, 4: 2}[sets], 0, sets)
    return bool(np.array_equal(sep.view(np.uint32), bat.view(np.uint32)))


def main():
    t0 = time.time()
    if len(sys.argv) > 1:
        asm = Path(sys.argv[1]).read_text()
    else:
        with tempfile.TemporaryDirectory() as td:
            s = Path(td) / "chat_lab.s"
            subprocess.run(CLANG + ["-S", str(ROOT / "shaders" / "chat_lab.cl"), "-o", str(s)], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            asm = s.read_text()
    print(f"assembly: {time.time() - t0:.0f} s", flush=True)
    for name, waves, split, fmt in KERNELS:
        for sets, acc in ((4, 0), (2, 1)):
            what = f"{name} sets={sets} acc={acc}" + (" (split-K, one set a dispatch)" if split > 1 else "")
            check(case(asm, name, waves, split, fmt, sets, acc), what)
    print(f"\n{checks} checks, {fails} failed ({time.time() - t0:.0f} s)")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

"""The sliding-window attention of shaders/gemma4.cl (g4s_attn_part / g4s_attn_combine, the ring of WINDOW) in
NumPy, step by step as the kernel computes it, against the plain causal attention over the last WINDOW positions.
Checks the ring indices, the block range of the window and the mask at both ends (lo and pos) for positions across
block and window boundaries. Run: python gemma4_attn_sw_test.py
"""
import numpy as np

WINDOW, BLOCK, HD, NQ, NKV = 512, 64, 256, 8, 2
GQ = NQ // NKV
MAXB = WINDOW // BLOCK + 1   # a window of 512 positions spans up to 9 aligned blocks
rng = np.random.default_rng(1)


def attn_part_sw(q, kc, vc, pos, scale=1.0):
    """q [NQ][HD]; kc [NKV][HD][WINDOW], vc [WINDOW][NKV][HD] (the ring). Returns the kernel's out (or part/m/s)."""
    lo = max(0, pos - (WINDOW - 1))
    fb, lb = lo // BLOCK, pos // BLOCK
    nblocks = lb - fb + 1
    part = np.zeros((NQ, MAXB, HD))
    pm = np.zeros((NQ, MAXB))
    ps = np.zeros((NQ, MAXB))
    out = np.zeros((NQ, HD))
    for b in range(nblocks):
        p0 = (fb + b) * BLOCK
        cnt = min(BLOCK, pos + 1 - p0)          # positions p0 .. p0 + cnt - 1 exist (<= pos)
        lmin = max(0, lo - p0)                   # lanes below lmin are before the window
        lp0 = p0 % WINDOW                        # ring slot of p0 (blocks never straddle the ring's end)
        for kv in range(NKV):
            qd = q[kv * GQ:(kv + 1) * GQ] * scale          # [GQ][HD]
            sc = np.full((GQ, BLOCK), -np.inf)
            for lane in range(BLOCK):
                if lmin <= lane < cnt:
                    sc[:, lane] = qd @ kc[kv][:, lp0 + lane]
            m = sc.max(axis=1)                              # [GQ]
            e = np.where(np.isfinite(sc), np.exp(sc - m[:, None]), 0.0)
            s = e.sum(axis=1)
            o = np.zeros((GQ, HD))
            for jj in range(BLOCK):
                jc = jj if jj < cnt else cnt - 1
                vv = vc[lp0 + jc][kv]
                o += e[:, jj, None] * vv[None, :]
            for h in range(GQ):
                qh = kv * GQ + h
                if nblocks <= 1:
                    out[qh] = o[h] / s[h]
                else:
                    part[qh, b] = o[h]
                    pm[qh, b] = m[h]
                    ps[qh, b] = s[h]
    return out, part, pm, ps, nblocks


def combine(part, pm, ps, nblocks):
    out = np.zeros((NQ, HD))
    for h in range(NQ):
        m = pm[h, :nblocks].max()
        o = np.zeros(HD)
        s = 0.0
        for b in range(nblocks):
            w = np.exp(pm[h, b] - m)
            o += w * part[h, b]
            s += w * ps[h, b]
        out[h] = o / s
    return out


def main():
    nseq = 2100
    kseq = rng.standard_normal((nseq, NKV, HD)) * 0.1
    vseq = rng.standard_normal((nseq, NKV, HD)) * 0.1
    kc = np.zeros((NKV, HD, WINDOW))
    vc = np.zeros((WINDOW, NKV, HD))
    positions = list(range(0, 140)) + [300, 510, 511, 512, 513, 575, 576, 577, 1023, 1024, 1025, 2000]
    worst = 0.0
    for pos in positions:
        for p in range(0, pos + 1):               # the ring after writing positions 0 .. pos
            for kv in range(NKV):
                kc[kv][:, p % WINDOW] = kseq[p, kv]
                vc[p % WINDOW][kv] = vseq[p, kv]
        q = rng.standard_normal((NQ, HD)) * 0.1
        out, part, pm, ps, nb = attn_part_sw(q, kc, vc, pos)
        if nb > 1:
            out = combine(part, pm, ps, nb)
        lo = max(0, pos - (WINDOW - 1))
        ref = np.zeros((NQ, HD))
        for h in range(NQ):
            kv = h // GQ
            sc = np.array([kseq[p, kv] @ q[h] for p in range(lo, pos + 1)])
            sc -= sc.max()
            e = np.exp(sc) / np.exp(sc).sum()
            ref[h] = e @ np.stack([vseq[p, kv] for p in range(lo, pos + 1)])
        err = float(np.abs(out - ref).max())
        worst = max(worst, err)
        assert err < 1e-9, (pos, nb, err)
    print(f"sliding attention (ring, window mask): {len(positions)} positions match the reference; worst error {worst:.2e}")


if __name__ == "__main__":
    main()

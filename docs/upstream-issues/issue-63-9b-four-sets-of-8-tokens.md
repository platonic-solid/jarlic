# Upstream issue #63 — captured 2026-12-30 for reference
# Issue # One more idea for the 9B: start the 4 sets of 8 tokens together (with code)

https://github.com/leonardo-alegria/garlic-llm/issues/63 · @aznurdemordis-star · 2026-12-27T22:34:41Z

---

Hi! This is a follow-up to my first issue. I found one more thing that speeds up prompt reading on the base PS4, and most of the gain needs no shader change.

| Base PS4, 9B | 1.23 | With my first issue | With this too |
|---|---|---|---|
| Five-step tool chain | 44.5 s | 35.7 s | **31.5 s** |
| Prompt reading (435 tokens) | 4.91 s | 4.40 s | **3.79 s** |

The last column is from two runs (31.7 s and 31.5 s), the others from one run each, on one console at temperature 0. The replies were the same. Generation speed does not change.

### 1. One wait instead of four

A 32-token batch runs each product as 4 dispatches of 8 tokens, with a `CS_PARTIAL_FLUSH` and an `ACQUIRE_MEM` after each. These 4 write different rows of Y and read nothing the others write, so one wait after the last is enough. I split `dispatch()` into `dispatch_go()` and `dispatch_wait()`:

```c
// swar_groups, shortened (split-K variants still wait, because they share yp)
for (; n - t0 >= 8; t0 += 8)
    k = swar_chunk_go(e, t, w, v8, 8, t0, Y, acc, gate);   // starts it, no flush
dispatch_wait(e, k);                                       // one flush + acquire for all
```

### 2. The 4 sets share the weights

The 4 dispatches also read the same weights from memory 4 times. If one dispatch runs all 4 sets, with a tile's sets as neighbouring groups, the L2 can serve the later ones. The kernel only needs a few lines at the top, with `lg` in the upper bits of `acc`:

```c
uint lg = acc >> 8, set = (GID & ((1u << lg) - 1u)) * N;   // 1 << lg sets of N = 8 tokens
tile = GID >> lg, acc &= 255u;
x8 += (ulong)set * cols, dx += set * nb, init += set * nb, y += (ulong)set * rows;
```

GPU time in ms for 32 tokens on the base PS4, with the same bits in every column:

| Shape | Wait after each set | One wait | 4 sets per dispatch |
|---|---|---|---|
| q4s 12416x4096 | 2.005 | 1.745 | **1.633** |
| q4s 4096x4096 | 0.721 | 0.662 | **0.616** |
| q3s 24576x4096 | 3.543 | 3.229 | **3.121** |
| q4s 4096x12288 | 2.151 | 1.884 | **1.822** |

For the attention's q, k, v (10240x4096), `w4_r2_o5` was best with 2 sets per dispatch (1.928 to 1.565 ms), but a load-ahead `w4_r2` (from my first issue) with the same bits did better with 4 (1.985 to 1.300 ms).

### One thing that did not work

I also tried feeding the activations through `lds_direct` instead of SGPRs. The read itself costs the same (1.17 cycles per product either way), but writing M0 before each product brings it to 2.08, so those kernels were 1.7 to 2.6 times slower.

### Not tested

PS4 Pro (its 64-token batches should be able to use this too), the 27B, voice and dictation.

As before, I worked on this with the help of an AI assistant and ran it on my own PS4. 

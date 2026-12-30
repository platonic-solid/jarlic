# Upstream issue #62 — captured 2026-12-30 for reference
# Issue # Two ideas to make the 9B faster on a base PS4 (with code)

https://github.com/leonardo-alegria/garlic-llm/issues/62 · @aznurdemordis-star · 2026-12-27T21:18:46Z

---

Hi, and thank you for Garlic LLM! I tried two optimizations on top of 1.23 on my base PS4 (firmware 14.02), and both helped:

| Base PS4, 9B | 1.23 | With both |
|---|---|---|
| Five-step tool chain | 44.5 s | **35.7 s** |
| Prompt reading (435 tokens) | 4.91 s | **4.40 s** |
| Generation (76-token reply) | 50.2 tok/s | **53.0 tok/s** |

These are single runs on one console at temperature 0. The tool calls and the final answer were the same.

### 1. Fewer disk writes during tool chains (`chat/api_run.inc`)

On the 9B, the two state copies don't both fit in the work memory, so 1.23 writes and reads back the tip's file (about 50 MiB) at every step. Instead, the question's copy can go to disk once, at the run's first tip, and the tips stay in memory:

```c
// the tip takes the start of the work memory once the question's copy is in its file
static uint64_t api_tip_buf(void) { return api_q_where == API_IN_FILE ? eng.asr.ws_begin : api_tip_after(); }
static int api_can_tip(void) { return api_q_where == API_IN_FILE ? api_can_snap(0) : api_can_both(); }

// in api_read_prompt, for the 9B:
if (tip && from_q && api_q_where == API_IN_PARK && !api_can_both() && api_can_snap(0) &&
    api_park_worth(api_snap_n, API_PARK_STEP) && api_park_out(0, api_snap_n) == 0)
    api_q_where = API_IN_FILE;
```

`api_tip_after()` is the old `api_tip_buf()`, and `api_can_both()` is the old `api_can_tip()`. `api_copy_load` also has to read the question's copy from its file, and `api_conv_keep` has to skip when the work memory holds a tip. If the write fails, the 1.23 behaviour is kept. This saves about 1.8 s per step from the third request on.

### 2. Load the activations ahead in the SWAR kernels (`shaders/`)

LLVM's code loads 8 activations, waits on `lgkmcnt(0)`, does 8 products, then starts again: about 30 waits per block with 8 tokens. With two 16-SGPR buffers taking turns, each step's activations are requested one step earlier:

```c
#define SWP_LOAD16(d, base, off) __asm__ volatile("s_load_dwordx16 %0, %1, %2" : "=&s"(d) : "s"(base), "s"(off))
#define SWP_WAIT(d) __asm__ volatile("s_waitcnt lgkmcnt(0)" : "+s"(d))
#define SWP_MAD(acc, p, xs) __asm__ volatile("v_mad_i32_i24 %0, %1, %2, %0" : "+v"(acc) : "v"(p), "s"(xs))

// main loop, shortened: N tokens, 2 half blocks of 16 products each
SWP_LOAD16(xv[0], xa, 0u);
for (uint i = 0; i < 2 * N; i++) {                 // unrolled
    uint t = i % N, n = i + 1;
    SWP_WAIT(xv[i & 1]);                           // this step's activations, requested one step earlier
    if (n < 2 * N)                                 // request the next step's
        SWP_LOAD16(xv[n & 1], xa + (n / N) * 64, (n % N) * cols * 4);
    if (t == 0) HALF(p, ws, i / N);                // unpack the weights once for all tokens
    SWP_MAD16(a[t], p, xv[i & 1]);                 // 16 products
}
```

Two things I ran into:

- The products need `volatile` too. Otherwise LLVM groups them and the waits end up back to back again.
- The integer sums are exact and the float sums keep their order, so the bits don't change **as long as the new kernel has the same waves and split as the one it replaces**. All 20 kernels match in your GCN emulator (I had to let it accept `vcc` as a load offset). When I let start-up timing choose freely, it picked other splits and some temperature-0 replies changed, so I only swap same-split kernels in `swar_base`.

### Not tested

PS4 Pro, the 27B, voice and dictation, and Quit Garlic with these changes.

I worked on this with the help of an AI assistant  and ran it on my own PS4. 

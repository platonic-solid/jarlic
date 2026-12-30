// Jarlic: Gemma 4 (E4B / E2B / 12B Unified, text only) decode kernels for the PS4 GPU (GCN gfx701), compiled by
// LLVM from OpenCL C 1.2 without its standard headers. See docs/gemma4/NOTES.md for the architecture.
//
// A token: embed (token_embd, q4i) * embed_scale; PLE: per_layer_token_embd row (q4row) * 16, plus
// per_layer_model_proj(embed) / sqrt(hidden) -> rmsnorm 256 -> + idn -> / sqrt(2); then per layer:
//   rmsnorm(attn_norm) -> q (q4i) -> q_norm + RoPE; k/v (q4i, non-consumer layers only) -> k_norm + RoPE,
//   v_norm (no weight) -> cache (sliding: ring of WINDOW; full: MAX_SEQ, p-RoPE with the mask baked in the rope
//   table) -> attention (scale 1.0) -> o (q4i) -> rmsnorm(post_attention_norm) += x ->
//   rmsnorm(ffn_norm) -> GeGLU: down(gelu_tanh(gate) * up) -> rmsnorm(post_ffw_norm) += x ->
//   ple: gelu_tanh(inp_gate(x)) * ple[layer] -> proj -> rmsnorm(post_norm) += x -> x *= layer_scale
// final norm -> token_embd (tied lm_head) -> softcap 30.
//
// Two attention geometries (pc/export_kernels_gemma4.py compiles MAX_SEQ and WINDOW in; the PMG4 index gives the
// same numbers to the engine):
//   full layers (head_dim 512, 2 kv heads): attn.h with ATTN_NAME(g4f_) and ATTN_V_NORM (weightless RMS norm of
//     v before the cache); its qk_rope_cache, attn_part and attn_combine are used as they are;
//   sliding layers (head_dim 256, window 512): g4s_qkv_rope / g4s_attn_part / g4s_attn_combine below, a ring of
//     WINDOW positions (k [n_kv][hd][WINDOW], v [WINDOW][n_kv][hd] as attn.h) and the window mask.
// KV sharing (layers from first_shared on) reuses the producer layer's cache: those layers only run the q part
// (n_kv = 0: the kernel's grid is n_heads groups).

#include "common.h"

#ifndef MAX_SEQ
#define MAX_SEQ 8192       // the full-attention layers' cache (the PMG4 index's max_seq must match)
#endif
#ifndef WINDOW
#define WINDOW 512         // the sliding layers' window (multiple of 64: a block never wraps)
#endif
// The sliding cache is a ring of WINDOW + 64 positions: batched prompt reads (up to 64 rows) write the whole batch's
// K/V first, and a row at p still finds its window [p - WINDOW + 1, p] (positions p + 1 .. p + 63 only overwrite
// slots of positions p - WINDOW - 63 .. p - WINDOW - 1, below the window). The engine allocates the same size.
#define RING (WINDOW + 64)

// ---- full attention: attn.h with head_dim 512 (p-RoPE: ROPE_DIM 512, the rope table has cos=1/sin=0 past the
// rotated pairs) and v_norm -----------------------------------------------------------------------------------------
#define HEAD_DIM 512
#define ROPE_DIM 512
#define ATTN_NAME(x) g4f_##x
#define ATTN_V_NORM
#include "attn.h"
#undef HEAD_DIM
#undef ROPE_DIM
#undef ATTN_NAME
#undef ATTN_V_NORM

#include "prefill.h"   // the prompt in batches: mm_q4i_rows (rmsnorm_rows, silu_mul_rows)

// ---- PLE -----------------------------------------------------------------------------------------------------------
// out[0..cols) = dequantized row `tok` of a q4row matrix (cols/2 nibble bytes, then cols/32 fp16 scales), times
// scale; tok from `forced` or the GPU's last pick, as embed_q4i. Used for per_layer_token_embd (cols 10752).
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void embed_q4row(global const uchar* w, global const uint* last, uint forced, global float* out, uint cols, float scale) {
    uint tok = forced != NO_TOKEN ? forced : *last;
    ulong rb = cols / 2 + cols / 16;
    global const uchar* row = w + (ulong)tok * rb;
    global const ushort* sc = (global const ushort*)(row + cols / 2);
    for (uint i = LID; i < cols; i += 256) {
        uint blk = i >> 5, j = i & 31;
        uint byte = row[blk * 16 + (j & 15)];
        uint q = j < 16 ? (byte & 15u) : (byte >> 4);
        out[i] = ((float)q - 8.0f) * h2f(sc[blk]) * scale;
    }
}

// The per-layer inputs of PLE: for each of `slices` layers (a group of 256 threads each), a 256-wide RMS norm of
// ctx (already scaled by hidden^-0.5), plus idn, times comb_scale. ctx and idn are [slices][dim], dim <= 256;
// norm_w [dim]. Thread j < dim owns element j.
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void ple_combine(global const float* ctx, global const float* idn, global const float* norm_w, global float* out,
                 uint slices, uint dim, float eps, float ctx_scale, float comb_scale) {
    local float red[256];
    uint s = GID, j = LID;
    if (s >= slices) return;
    float c = j < dim ? ctx[s * dim + j] * ctx_scale : 0.0f;
    float ss = c * c;
    float sum = group_sum(red, ss);
    if (j < dim) {
        float r = rsq(sum / (float)dim + eps);
        out[s * dim + j] = (c * r * norm_w[j] + idn[s * dim + j]) * comb_scale;
    }
}

static float g4_tanh(float z) {   // tanh by exp2 (clamped: beyond 15 it is 1)
    z = __builtin_fminf(__builtin_fmaxf(z, -15.0f), 15.0f);
    float e = exp_(z + z);
    return (e - 1.0f) / (e + 1.0f);
}

// h[i] = gelu_tanh(a[i]) * b[i] (GeGLU; also the PLE gate with a = inp_gate(x), b = ple slice)
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void gelu_mul(global const float* a, global const float* b, global float* h, uint n) {
    uint i = GID * 256 + LID;
    if (i < n) {
        float x = a[i];
        float g = 0.5f * x * (1.0f + g4_tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
        h[i] = g * b[i];
    }
}

// x[i] *= s
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void scale_f32(global float* x, float s, uint n) {
    uint i = GID * 256 + LID;
    if (i < n) x[i] *= s;
}

// x += rmsnorm(y) * w  (one group of 256 threads over n <= 4096)
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void rmsnorm_add(global float* x, global const float* y, global const float* w, uint n, float eps) {
    local float red[256];
    float ss = 0.0f;
    for (uint i = LID; i < n; i += 256) ss += y[i] * y[i];
    float r = rsq(group_sum(red, ss) / (float)n + eps);
    for (uint i = LID; i < n; i += 256) x[i] += y[i] * r * w[i];
}

// Gemma 4's final logit softcap: logits = cap * tanh(logits / cap) (cap 30)
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void softcap(global float* logits, uint n, float cap) {
    uint i = GID * 256 + LID;
    if (i < n) logits[i] = cap * g4_tanh(logits[i] / cap);
}

// ---- sliding attention: head_dim 256, ring of WINDOW positions -----------------------------------------------
#define G4S_HD 256
#define G4S_EPT (G4S_HD / 64)                    // elements of a head per thread, with 64 threads
#define G4S_DPW (G4S_HD / 4)                     // dimensions per wave in the score pass
#define G4S_BLOCK 64
#define G4S_MAXB (WINDOW / G4S_BLOCK + 1)        // aligned blocks a window of WINDOW positions can touch (9)
#define G4S_GQ 4                                 // q heads per kv head (8 / 2)
typedef _Float16 g4s_halfv_t __attribute__((ext_vector_type(G4S_EPT)));

// Groups 0..n_heads-1: q (RMS norm with q_norm + RoPE, in place in qkv). Next n_kv: k (k_norm + RoPE -> ring).
// Next n_kv: v (RMS norm without weight -> ring). n_kv = 0: the q groups only (a consumer layer: no cache).
kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void g4s_qkv_rope(global float* qkv, global const float* q_norm, global const float* k_norm, global const float* rope,
                  global half_t* kcache, global half_t* vcache, uint pos, uint n_heads, uint n_kv, float eps) {
    local float red[64];
    local float hv[G4S_HD];
    uint g = GID, j = LID;
    uint lp = pos % RING;
    if (g < n_heads + n_kv) {
        global float* h = qkv + g * G4S_HD;
        float x[G4S_EPT];
        float ss = 0.0f;
        for (uint m = 0; m < G4S_EPT; m++) {
            x[m] = h[j + 64 * m];
            ss += x[m] * x[m];
        }
        red[j] = ss;
        BARRIER();
        for (uint s = 32; s > 0; s >>= 1) {
            if (j < s) red[j] += red[j + s];
            BARRIER();
        }
        float r = rsq(red[0] / (float)G4S_HD + eps);
        global const float* w = g < n_heads ? q_norm : k_norm;
        for (uint m = 0; m < G4S_EPT; m++) {
            x[m] *= r * w[j + 64 * m];
            hv[j + 64 * m] = x[m];
        }
        BARRIER();
        const uint rh = G4S_HD / 2;
        global const float* rp = rope + (ulong)pos * G4S_HD;
        for (uint m = 0; m < G4S_EPT; m++) {
            uint i = j + 64 * m;
            float c = rp[i % rh], s = rp[rh + i % rh];
            float y = i < rh ? x[m] * c - hv[i + rh] * s : x[m] * c + hv[i - rh] * s;
            if (g < n_heads) h[i] = y;
            else kcache[((ulong)(g - n_heads) * G4S_HD + i) * RING + lp] = (half_t)y;
        }
    } else if (g < n_heads + 2 * n_kv) {
        uint kv = g - n_heads - n_kv;
        global const float* v = qkv + (n_heads + n_kv + kv) * G4S_HD;
        float vv[G4S_EPT], ss = 0.0f;
        for (uint m = 0; m < G4S_EPT; m++) {
            vv[m] = v[j + 64 * m];
            ss += vv[m] * vv[m];
        }
        red[j] = ss;
        BARRIER();
        for (uint s = 32; s > 0; s >>= 1) {
            if (j < s) red[j] += red[j + s];
            BARRIER();
        }
        float r = rsq(red[0] / (float)G4S_HD + eps);
        global half_t* dst = vcache + ((ulong)lp * n_kv + kv) * G4S_HD;
        for (uint m = 0; m < G4S_EPT; m++) dst[j + 64 * m] = (half_t)(vv[m] * r);
    }
}

// attn.h's attn_part over the window: group g = b * n_kv + kv, b = 0 .. n_blocks - 1 the blocks of 64 positions
// from the first block inside the window (lo = max(0, pos - WINDOW + 1)) to the block of pos; lanes before lo or
// past pos are masked (weight 0). The cache is the ring: position p at p % WINDOW (a block of 64 never wraps).
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void g4s_attn_part(global const float* q, global const half_t* kcache, global const half_t* vcache, global float* part,
                   global float* out, uint pos, uint n_heads, uint n_kv, float scale) {
    local float qd[G4S_GQ][G4S_HD];
    local float ps[4][G4S_GQ][G4S_BLOCK];
    local float w[G4S_GQ][G4S_BLOCK];
    local float red[G4S_GQ][G4S_BLOCK];
    local float acc[4][G4S_GQ][G4S_HD];
    uint t = LID, wv = t >> 6, lane = t & 63;
    uint kv = GID % n_kv, b = GID / n_kv, gq = n_heads / n_kv;
    uint lo = pos >= WINDOW - 1 ? pos - (WINDOW - 1) : 0;
    uint fb = lo / G4S_BLOCK;
    uint p0 = (fb + b) * G4S_BLOCK;
    uint cnt = pos + 1 - p0 < G4S_BLOCK ? pos + 1 - p0 : G4S_BLOCK;
    uint lmin = lo > p0 ? lo - p0 : 0;
    int valid = lane >= lmin && lane < cnt;
    uint nblocks = pos / G4S_BLOCK - fb + 1;
    int direct = nblocks <= 1;
    uint lp0 = p0 % RING;

    for (uint i = t; i < G4S_GQ * G4S_HD; i += 256)
        qd[i / G4S_HD][i % G4S_HD] = i / G4S_HD < gq ? q[kv * gq * G4S_HD + i] * scale : 0.0f;
    BARRIER();

    float a[G4S_GQ] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid) {
        global const half_t* k = kcache + ((ulong)kv * G4S_HD + wv * G4S_DPW) * RING + lp0 + lane;
#pragma unroll
        for (uint i = 0; i < G4S_DPW; i++) {
            float kf = (float)k[(ulong)i * RING];
            for (uint h = 0; h < G4S_GQ; h++) a[h] += qd[h][wv * G4S_DPW + i] * kf;
        }
    }
    for (uint h = 0; h < G4S_GQ; h++) ps[wv][h][lane] = a[h];
    BARRIER();

    float sc = valid ? ps[0][wv][lane] + ps[1][wv][lane] + ps[2][wv][lane] + ps[3][wv][lane] : -3.0e38f;
    red[wv][lane] = sc;
    BARRIER();
    for (uint st = 32; st > 0; st >>= 1) {
        if (lane < st) red[wv][lane] = __builtin_fmaxf(red[wv][lane], red[wv][lane + st]);
        BARRIER();
    }
    float m = red[wv][0];
    BARRIER();
    float e = valid ? exp_(sc - m) : 0.0f;
    w[wv][lane] = e;
    red[wv][lane] = e;
    BARRIER();
    for (uint st = 32; st > 0; st >>= 1) {
        if (lane < st) red[wv][lane] += red[wv][lane + st];
        BARRIER();
    }
    float sum = red[wv][0];

    float o[G4S_GQ][G4S_EPT];
    for (uint h = 0; h < G4S_GQ; h++)
        for (uint d = 0; d < G4S_EPT; d++) o[h][d] = 0.0f;
    global const g4s_halfv_t* v = (global const g4s_halfv_t*)(vcache + ((ulong)lp0 * n_kv + kv) * G4S_HD) + lane;
#pragma unroll
    for (uint j = 0; j < G4S_BLOCK / 4; j++) {
        uint jj = wv + 4 * j, jc = jj < cnt ? jj : cnt - 1;
        g4s_halfv_t vv = v[(ulong)jc * n_kv * (G4S_HD / G4S_EPT)];
        float vf[G4S_EPT];
        for (uint d = 0; d < G4S_EPT; d++) vf[d] = (float)vv[d];
        for (uint h = 0; h < G4S_GQ; h++) {
            float ww = w[h][jj];
            for (uint d = 0; d < G4S_EPT; d++) o[h][d] += ww * vf[d];
        }
    }
    for (uint h = 0; h < G4S_GQ; h++)
        for (uint d = 0; d < G4S_EPT; d++) acc[wv][h][G4S_EPT * lane + d] = o[h][d];
    BARRIER();
    for (uint i = t; i < gq * G4S_HD; i += 256) {
        uint h = i / G4S_HD, d = i % G4S_HD, qh = kv * gq + h;
        float r = acc[0][h][d] + acc[1][h][d] + acc[2][h][d] + acc[3][h][d];
        if (direct) out[qh * G4S_HD + d] = r / red[h][0];
        else part[((ulong)qh * G4S_MAXB + b) * G4S_HD + d] = r;
    }
    if (!direct && lane == 0 && wv < gq) {
        uint qh = kv * gq + wv;
        global float* pm = part + (ulong)n_heads * G4S_MAXB * G4S_HD;
        pm[qh * G4S_MAXB + b] = m;
        pm[(n_heads + qh) * G4S_MAXB + b] = sum;
    }
}

// One group of G4S_HD threads per q head: merge the window's blocks (attn.h's attn_combine, G4S_MAXB blocks).
kernel __attribute__((reqd_work_group_size(G4S_HD, 1, 1)))
void g4s_attn_combine(global const float* part, global float* out, uint n_heads, uint n_blocks) {
    uint h = GID, t = LID;
    global const float* pm = part + (ulong)n_heads * G4S_MAXB * G4S_HD + h * G4S_MAXB;
    global const float* psum = pm + n_heads * G4S_MAXB;
    float m = -3.0e38f;
    for (uint b = 0; b < n_blocks; b++) m = __builtin_fmaxf(m, pm[b]);
    float o = 0.0f, sum = 0.0f;
    for (uint b = 0; b < n_blocks; b++) {
        float wb = exp_(pm[b] - m);
        o += wb * part[((ulong)h * G4S_MAXB + b) * G4S_HD + t];
        sum += wb * psum[b];
    }
    out[h * G4S_HD + t] = o / sum;
}

// ---- the prompt in batches (engine.c gemma4_prefill) -----------------------------------------------------------
// Y[v][o] (+)= sum_c W[o][c] X[v][c] for v < n, W q4i: as prefill.h's mm_q4i_rows, but the output rows are ldy floats
// apart (so q, k and v land in their slices of one q|k|v row [n][ldy]). X rows are cols floats apart.
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void g4_mm_rows(global const uint4v* restrict w, global const half_t* restrict sc, global const float* restrict X,
                global float* restrict Y, uint cols, uint rows, uint n, uint ldy, uint accumulate) {
    local float part[4][MM_ROWS][64];
    uint l = LID & 63, nb = cols / 32, nch = (n + MM_ROWS - 1) / MM_ROWS;
    uint wv = __builtin_amdgcn_readfirstlane(LID >> 6);
    uint tile = GID / nch, r0 = (GID % nch) * MM_ROWS;
    uint nv = n - r0 < MM_ROWS ? n - r0 : MM_ROWS;
    ulong tb = (ulong)tile * nb * 64;
    global const uint4v* wp = w + tb + l;
    global const half_t* sp = sc + tb + l;
    global const float* x0 = X + (ulong)r0 * cols;
    float acc[MM_ROWS];
    for (uint v = 0; v < MM_ROWS; v++) acc[v] = 0.0f;
    for (uint b = wv; b < nb; b += 4) {
        uint4v q = wp[(ulong)b * 64];
        float d = (float)sp[(ulong)b * 64], m8 = -8.0f * d;
        uint ws[4] = {q.x, q.y, q.z, q.w};
        float wf[32];
        for (uint k = 0; k < 4; k++) {
            uint lo = ws[k] & 0x0F0F0F0Fu, hi = (ws[k] >> 4) & 0x0F0F0F0Fu;
            __asm__("" : "+v"(lo), "+v"(hi));
            wf[4 * k] = (float)(lo & 0xFFu) * d + m8;
            wf[4 * k + 1] = (float)((lo >> 8) & 0xFFu) * d + m8;
            wf[4 * k + 2] = (float)((lo >> 16) & 0xFFu) * d + m8;
            wf[4 * k + 3] = (float)(lo >> 24) * d + m8;
            wf[16 + 4 * k] = (float)(hi & 0xFFu) * d + m8;
            wf[16 + 4 * k + 1] = (float)((hi >> 8) & 0xFFu) * d + m8;
            wf[16 + 4 * k + 2] = (float)((hi >> 16) & 0xFFu) * d + m8;
            wf[16 + 4 * k + 3] = (float)(hi >> 24) * d + m8;
        }
#pragma unroll
        for (uint v = 0; v < MM_ROWS; v++)
            if (v < nv) {
                global const float* xb = x0 + (ulong)v * cols + b * 32;
                float s = 0.0f;
                for (uint j = 0; j < 32; j++) s += wf[j] * xb[j];
                acc[v] += s;
            }
    }
    for (uint v = 0; v < MM_ROWS; v++) part[wv][v][l] = acc[v];
    BARRIER();
    for (uint v = wv; v < nv; v += 4) {
        float r = part[0][v][l] + part[1][v][l] + part[2][v][l] + part[3][v][l];
        global float* y = Y + (ulong)(r0 + v) * ldy + tile * 64 + l;
        *y = accumulate ? *y + r : r;
    }
}

// GeGLU over rows: h[v][j] = gelu_tanh(a[v][j]) * b[v][j], n a row, rows tokens
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void gelu_mul_rows(global const float* a, global const float* b, global float* h, uint n, uint rows) {
    uint i = GID * 256 + LID;
    if (i >= n * rows) return;
    float x = a[i];
    h[i] = 0.5f * x * (1.0f + g4_tanh(0.7978845608f * (x + 0.044715f * x * x * x))) * b[i];
}

// The PLE gate over rows: out[v][j] = gelu_tanh(a[v][j]) * ple[v * ldple + slice * dim + j] (dim <= n)
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void gelu_mul_slice_rows(global const float* a, global const float* ple, global float* out, uint rows, uint dim,
                         uint slice, uint ldple) {
    uint i = GID * 256 + LID;
    if (i >= rows * dim) return;
    uint v = i / dim, j = i - v * dim;
    float x = a[i];
    out[i] = 0.5f * x * (1.0f + g4_tanh(0.7978845608f * (x + 0.044715f * x * x * x))) *
             ple[(ulong)v * ldple + (ulong)slice * dim + j];
}

// x += rmsnorm(y) * w for each row (one group of 256 threads a row)
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void rmsnorm_add_rows(global float* x, global const float* y, global const float* w, uint n, float eps) {
    local float red[256];
    x += (ulong)GID * n;
    y += (ulong)GID * n;
    float ss = 0.0f;
    for (uint i = LID; i < n; i += 256) ss += y[i] * y[i];
    float r = rsq(group_sum(red, ss) / (float)n + eps);
    for (uint i = LID; i < n; i += 256) x[i] += y[i] * r * w[i];
}

// ple_combine over rows: group GID = v * slices + s (row v, layer s)
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void ple_combine_rows(global const float* ctx, global const float* idn, global const float* norm_w, global float* out,
                      uint slices, uint dim, float eps, float ctx_scale, float comb_scale) {
    local float red[256];
    uint g = GID, s = g % slices, v = g / slices, j = LID;
    ulong base = ((ulong)v * slices + s) * dim;
    float c = j < dim ? ctx[base + j] * ctx_scale : 0.0f;
    float sum = group_sum(red, c * c);
    if (j < dim) {
        float r = rsq(sum / (float)dim + eps);
        out[base + j] = (c * r * norm_w[j] + idn[base + j]) * comb_scale;
    }
}

// The dictation's kernels (Parakeet, Nemotron: engine.c asr_encoder_parakeet / nemotron run from the model's own
// kernels.bin; without them "speech to text" crashed the app on the console, CE-34878-0)
#include "parakeet.cl"
#include "nemotron.cl"

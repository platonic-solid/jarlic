// The 9B's prompt products with 8 tokens a read of the weights (chat/engine_swar.inc): next to spec.h's kernels for
// 1..4 tokens, the 8-token variants that won one of the 9B's shapes on the console (pc/swar_lotes_ps4.txt); swar_tune
// picks one per shape at start-up. Every token's sums keep the order of spec.h's kernel with the same waves and split,
// so a token's bits are the ones it gets 1 to 4 tokens at a time with that layout.
// One dispatch runs 1 << lg sets of 8 tokens together (issue #63.2), lg in acc's bits 8+ (its low byte is the
// accumulate flag) and the set index in GID's low lg bits: a tile's sets are its neighbouring groups, so the L2 can
// serve the later ones the weights the first read. Each set reads and writes its own rows, so its sums are the ones
// it gets alone (the set offsets x8, dx and init by its first token and y by its first output row, at the top).
// Included last by chat_lab.cl, so the kernels before keep their place and bytes in kernels.bin. The study in
// shaders/swar_lotes.cl uses the macros only (SWAR8_NO_KERNELS): it makes the same kernels itself.
#ifndef SWAR8_H
#define SWAR8_H

// spec.h's SWAR_MVS / SWAR3_MVS with the waves' sums gathered R tokens at a time: the LDS holds R tokens instead of N
// (fewer bytes, so more groups fit in a CU), at the cost of one barrier more a round. The loop over the blocks and the
// order of every token's sums (its blocks, then waves 0, 1, ...) are spec.h's, line for line.
#define SWAR_MVS_R(NAME, N, WAVES, SPLIT, R)                                                                          \
    kernel __attribute__((reqd_work_group_size(64 * (WAVES), 1, 1)))                                                  \
    void NAME(global const uint4v* restrict w, global const half2v* restrict sc, global const int* restrict x8,       \
              global const float* restrict dx, global const int* restrict init, global float* restrict y,             \
              uint cols, uint rows, uint acc, global const uint* gate) {                                              \
        local float part[(WAVES) * 2 * (R) * 64];                                                                     \
        if (gate && *gate) return;                                                                                    \
        uint l = LID & 63, nb = cols / 32;                                                                            \
        uint wv = __builtin_amdgcn_readfirstlane(LID >> 6);                                                           \
        uint lg = acc >> 8, set = (GID & ((1u << lg) - 1u)) * (N);                                                    \
        uint tile = (GID >> lg) / (SPLIT), sp_ = (GID >> lg) % (SPLIT);                                               \
        acc &= 255u;                                                                                                  \
        x8 += (ulong)set * cols, dx += set * nb, init += set * nb, y += (ulong)set * rows;                            \
        global const uint4v* wp = w + (ulong)tile * nb * 128 + l;                                                     \
        global const half2v* sp = sc + (ulong)tile * nb * 64 + l;                                                     \
        float accA[N], accB[N];                                                                                       \
        _Pragma("unroll") for (uint t = 0; t < (N); t++) accA[t] = accB[t] = 0.0f;                                    \
        for (uint b = sp_ * (WAVES) + wv; b < nb; b += (WAVES) * (SPLIT)) {                                           \
            uint4v q0 = wp[(ulong)b * 128], q1 = wp[(ulong)b * 128 + 64];                                             \
            half2v s2 = sp[(ulong)b * 64];                                                                            \
            float dA = (float)s2.x, dB = (float)s2.y;                                                                 \
            uint ws[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};                                            \
            uint16v xv[2];                                                                                            \
            int p[16], a[N];                                                                                          \
            _Pragma("unroll") for (uint t = 0; t < (N); t++) a[t] = init[t * nb + b];                                 \
            ulong xa = (ulong)(x8 + (ulong)b * 32);                                                                   \
            SWP_LOAD16(xv[0], xa, 0u);                                                                                \
            _Pragma("unroll") for (uint i = 0; i < 2 * (N); i++) {                                                    \
                uint t = i % (N), n = i + 1;                                                                          \
                SWP_WAIT(xv[i & 1]);                                                                                  \
                if (n < 2 * (N)) SWP_LOAD16(xv[n & 1], xa + (n / (N)) * 64, (n % (N)) * cols * 4);                    \
                if (t == 0) {   /* the half's weights, unpacked once for all tokens */                                \
                    _Pragma("unroll") for (uint k = 0; k < 4; k++) {                                                  \
                        uint wk = ws[(i / (N)) * 4 + k];                                                              \
                        p[4 * k] = (int)(wk & 0x000F000Fu);                                                           \
                        p[4 * k + 1] = (int)((wk >> 4) & 0x000F000Fu);                                                \
                        p[4 * k + 2] = (int)((wk >> 8) & 0x000F000Fu);                                                \
                        p[4 * k + 3] = (int)((wk >> 12) & 0x000F000Fu);                                               \
                    }                                                                                                 \
                }                                                                                                     \
                SWP_MAD16(a[t], p, xv[i & 1]);                                                                        \
            }                                                                                                         \
            _Pragma("unroll") for (uint t = 0; t < (N); t++) {                                                        \
                int lo = (a[t] << 16) >> 16;                                                                          \
                int hi = a[t] - lo; /* 65536 * sum for row B; the 1/65536 goes in at the end */                       \
                float d = dx[t * nb + b];                                                                             \
                accA[t] += (float)lo * (dA * d);                                                                      \
                accB[t] += (float)hi * (dB * d);                                                                      \
            }                                                                                                         \
        }                                                                                                             \
        _Pragma("unroll") for (uint r0 = 0; r0 < (N); r0 += (R)) {                                                    \
            if (r0) BARRIER(); /* wave 0 has read the previous round */                                               \
            _Pragma("unroll") for (uint u = 0; u < (R); u++) {                                                        \
                if (r0 + u < (N)) {                                                                                   \
                    part[(wv * 2 * (R) + 2 * u) * 64 + l] = accA[r0 + u];                                             \
                    part[(wv * 2 * (R) + 2 * u + 1) * 64 + l] = accB[r0 + u];                                         \
                }                                                                                                     \
            }                                                                                                         \
            BARRIER();                                                                                                \
            if (wv == 0) {                                                                                            \
                _Pragma("unroll") for (uint u = 0; u < (R); u++) {                                                    \
                    if (r0 + u < (N)) {                                                                               \
                        uint t = r0 + u;                                                                              \
                        float ra = 0.0f, rb = 0.0f;                                                                   \
                        for (uint k = 0; k < (WAVES); k++) {                                                          \
                            ra += part[(k * 2 * (R) + 2 * u) * 64 + l];                                               \
                            rb += part[(k * 2 * (R) + 2 * u + 1) * 64 + l];                                           \
                        }                                                                                             \
                        rb *= (1.0f / 65536.0f);                                                                      \
                        global float* yt = y + ((ulong)sp_ * (N) + t) * rows + tile * 128 + l;                        \
                        if ((SPLIT) == 1 && acc) {                                                                    \
                            yt[0] += ra;                                                                              \
                            yt[64] += rb;                                                                             \
                        } else {                                                                                      \
                            yt[0] = ra;                                                                               \
                            yt[64] = rb;                                                                              \
                        }                                                                                             \
                    }                                                                                                 \
                }                                                                                                     \
            }                                                                                                         \
        }                                                                                                             \
    }

#define SWAR3_MVS_R(NAME, N, WAVES, SPLIT, R)                                                                         \
    kernel __attribute__((reqd_work_group_size(64 * (WAVES), 1, 1)))                                                  \
    void NAME(global const uint* restrict w, global const half2v* restrict sc, global const int* restrict x8,         \
              global const float* restrict dx, global const int* restrict init, global float* restrict y,             \
              uint cols, uint rows, uint acc, global const uint* gate) {                                              \
        local float part[(WAVES) * 2 * (R) * 64];                                                                     \
        if (gate && *gate) return;                                                                                    \
        uint l = LID & 63, nb = cols / 32;                                                                            \
        uint wv = __builtin_amdgcn_readfirstlane(LID >> 6);                                                           \
        uint lg = acc >> 8, set = (GID & ((1u << lg) - 1u)) * (N);                                                    \
        uint tile = (GID >> lg) / (SPLIT), sp_ = (GID >> lg) % (SPLIT);                                               \
        acc &= 255u;                                                                                                  \
        x8 += (ulong)set * cols, dx += set * nb, init += set * nb, y += (ulong)set * rows;                            \
        global const uint* wt = w + (ulong)tile * nb * 384;                                                           \
        global const half2v* sp = sc + (ulong)tile * nb * 64 + l;                                                     \
        float accA[N], accB[N];                                                                                       \
        _Pragma("unroll") for (uint t = 0; t < (N); t++) accA[t] = accB[t] = 0.0f;                                    \
        for (uint b = sp_ * (WAVES) + wv; b < nb; b += (WAVES) * (SPLIT)) {                                           \
            global const uint* wb = wt + (ulong)b * 384;                                                              \
            uint4v q0 = ((global const uint4v*)wb)[l];                                                                \
            uint2v q1 = ((global const uint2v*)(wb + 256))[l];                                                        \
            half2v s2 = sp[(ulong)b * 64];                                                                            \
            float dA = (float)s2.x, dB = (float)s2.y;                                                                 \
            uint ws[6] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y};                                                        \
            uint16v xv[2];                                                                                            \
            int p[16], a[N];                                                                                          \
            _Pragma("unroll") for (uint t = 0; t < (N); t++) a[t] = init[t * nb + b] >> 1;                            \
            ulong xa = (ulong)(x8 + (ulong)b * 32);                                                                   \
            SWP_LOAD16(xv[0], xa, 0u);                                                                                \
            _Pragma("unroll") for (uint i = 0; i < 2 * (N); i++) {                                                    \
                uint t = i % (N), n = i + 1;                                                                          \
                SWP_WAIT(xv[i & 1]);                                                                                  \
                if (n < 2 * (N)) SWP_LOAD16(xv[n & 1], xa + (n / (N)) * 64, (n % (N)) * cols * 4);                    \
                if (t == 0) {   /* the half's weights (columns 0..15 or 16..31), unpacked once for all tokens */      \
                    if ((i / (N)) == 0) {                                                                             \
                        _Pragma("unroll") for (uint k = 0; k < 3; k++)                                                \
                            _Pragma("unroll") for (uint j = 0; j < 5; j++)                                            \
                                p[5 * k + j] = (int)((ws[k] >> (3 * j)) & 0x00070007u);                               \
                        p[15] = (int)(ws[3] & 0x00070007u);                                                           \
                    } else {                                                                                          \
                        _Pragma("unroll") for (uint j = 0; j < 4; j++)                                                \
                            p[j] = (int)((ws[3] >> (3 * (j + 1))) & 0x00070007u);                                     \
                        _Pragma("unroll") for (uint k = 0; k < 2; k++)                                                \
                            _Pragma("unroll") for (uint j = 0; j < 5; j++)                                            \
                                p[4 + 5 * k + j] = (int)((ws[4 + k] >> (3 * j)) & 0x00070007u);                       \
                        p[14] = (int)(((ws[0] >> 15) & 0x00010001u) | ((ws[1] >> 14) & 0x00020002u) |                 \
                                      ((ws[2] >> 13) & 0x00040004u));                                                 \
                        p[15] = (int)(((ws[3] >> 15) & 0x00010001u) | ((ws[4] >> 14) & 0x00020002u) |                 \
                                      ((ws[5] >> 13) & 0x00040004u));                                                 \
                    }                                                                                                 \
                }                                                                                                     \
                SWP_MAD16(a[t], p, xv[i & 1]);                                                                        \
            }                                                                                                         \
            _Pragma("unroll") for (uint t = 0; t < (N); t++) {                                                        \
                int lo = (a[t] << 16) >> 16;                                                                          \
                int hi = a[t] - lo; /* 65536 * sum for row B; the 1/65536 goes in at the end */                       \
                float d = dx[t * nb + b];                                                                             \
                accA[t] += (float)lo * (dA * d);                                                                      \
                accB[t] += (float)hi * (dB * d);                                                                      \
            }                                                                                                         \
        }                                                                                                             \
        _Pragma("unroll") for (uint r0 = 0; r0 < (N); r0 += (R)) {                                                    \
            if (r0) BARRIER(); /* wave 0 has read the previous round */                                               \
            _Pragma("unroll") for (uint u = 0; u < (R); u++) {                                                        \
                if (r0 + u < (N)) {                                                                                   \
                    part[(wv * 2 * (R) + 2 * u) * 64 + l] = accA[r0 + u];                                             \
                    part[(wv * 2 * (R) + 2 * u + 1) * 64 + l] = accB[r0 + u];                                         \
                }                                                                                                     \
            }                                                                                                         \
            BARRIER();                                                                                                \
            if (wv == 0) {                                                                                            \
                _Pragma("unroll") for (uint u = 0; u < (R); u++) {                                                    \
                    if (r0 + u < (N)) {                                                                               \
                        uint t = r0 + u;                                                                              \
                        float ra = 0.0f, rb = 0.0f;                                                                   \
                        for (uint k = 0; k < (WAVES); k++) {                                                          \
                            ra += part[(k * 2 * (R) + 2 * u) * 64 + l];                                               \
                            rb += part[(k * 2 * (R) + 2 * u + 1) * 64 + l];                                           \
                        }                                                                                             \
                        rb *= (1.0f / 65536.0f);                                                                      \
                        global float* yt = y + ((ulong)sp_ * (N) + t) * rows + tile * 128 + l;                        \
                        if ((SPLIT) == 1 && acc) {                                                                    \
                            yt[0] += ra;                                                                              \
                            yt[64] += rb;                                                                             \
                        } else {                                                                                      \
                            yt[0] = ra;                                                                               \
                            yt[64] = rb;                                                                              \
                        }                                                                                             \
                    }                                                                                                 \
                }                                                                                                     \
            }                                                                                                         \
        }                                                                                                             \
    }

// Names as in spec.h: swar[3]_mv8_w<waves>[_s<split>], then _r<R> (the waves' sums gathered R tokens at a time) and
// _o5 (at least 5 waves a SIMD). The activations are loaded ahead (issue #62.2, SWP_LOAD16 in spec.h), except in
// swar_mv8_w4_r2_o5: at 5 waves a SIMD the two 16-SGPR buffers do not fit (LLVM spills), so it keeps its own loads.
// Registers and LDS (VGPR / SGPR allocated, bytes; waves a SIMD as the fixed table says): mv8_w8 68/104, 32768 (4);
// mv8_w8_r4 72/104, 16384 (4); mv8_w4_r2 72/104, 4096 (4); mv8_w8_s2 68/104, 32768 (4); mv8_w4_r2_o5 44/80, 4096 (5);
// swar3_mv8_w4_r2 56/96, 4096 (4).
// SWAR_MVS_R as it was before the load-ahead (issue #62.2), for the _o5 instance: at 5 waves a SIMD the two 16-SGPR
// activation buffers do not fit (LLVM spills 68 bytes of scratch), so that kernel keeps LLVM's own loads.
#define SWAR_MVS_R_PLAIN(NAME, N, WAVES, SPLIT, R)                                                                    \
    kernel __attribute__((reqd_work_group_size(64 * (WAVES), 1, 1)))                                                  \
    void NAME(global const uint4v* restrict w, global const half2v* restrict sc, global const int* restrict x8,       \
              global const float* restrict dx, global const int* restrict init, global float* restrict y,             \
              uint cols, uint rows, uint acc, global const uint* gate) {                                              \
        local float part[(WAVES) * 2 * (R) * 64];                                                                     \
        if (gate && *gate) return;                                                                                    \
        uint l = LID & 63, nb = cols / 32;                                                                            \
        uint wv = __builtin_amdgcn_readfirstlane(LID >> 6);                                                           \
        uint lg = acc >> 8, set = (GID & ((1u << lg) - 1u)) * (N);                                                    \
        uint tile = (GID >> lg) / (SPLIT), sp_ = (GID >> lg) % (SPLIT);                                               \
        acc &= 255u;                                                                                                  \
        x8 += (ulong)set * cols, dx += set * nb, init += set * nb, y += (ulong)set * rows;                            \
        global const uint4v* wp = w + (ulong)tile * nb * 128 + l;                                                     \
        global const half2v* sp = sc + (ulong)tile * nb * 64 + l;                                                     \
        float accA[N], accB[N];                                                                                       \
        _Pragma("unroll") for (uint t = 0; t < (N); t++) accA[t] = accB[t] = 0.0f;                                    \
        for (uint b = sp_ * (WAVES) + wv; b < nb; b += (WAVES) * (SPLIT)) {                                           \
            uint4v q0 = wp[(ulong)b * 128], q1 = wp[(ulong)b * 128 + 64];                                             \
            half2v s2 = sp[(ulong)b * 64];                                                                            \
            float dA = (float)s2.x, dB = (float)s2.y;                                                                 \
            uint ws[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};                                            \
            int p[32];                                                                                                \
            _Pragma("unroll") for (uint k = 0; k < 8; k++) {                                                          \
                p[4 * k] = (int)(ws[k] & 0x000F000Fu);                                                                \
                p[4 * k + 1] = (int)((ws[k] >> 4) & 0x000F000Fu);                                                     \
                p[4 * k + 2] = (int)((ws[k] >> 8) & 0x000F000Fu);                                                     \
                p[4 * k + 3] = (int)((ws[k] >> 12) & 0x000F000Fu);                                                    \
            }                                                                                                         \
            _Pragma("unroll") for (uint t = 0; t < (N); t++) {                                                        \
                global const int* xb = x8 + (ulong)t * cols + b * 32;                                                 \
                int a = init[t * nb + b];                                                                             \
                _Pragma("unroll") for (uint j = 0; j < 32; j++) SWAR_MAD(a, p[j], xb[j]);                             \
                int lo = (a << 16) >> 16;                                                                             \
                int hi = a - lo; /* 65536 * sum for row B; the 1/65536 goes in at the end */                          \
                float d = dx[t * nb + b];                                                                             \
                accA[t] += (float)lo * (dA * d);                                                                      \
                accB[t] += (float)hi * (dB * d);                                                                      \
            }                                                                                                         \
        }                                                                                                             \
        _Pragma("unroll") for (uint r0 = 0; r0 < (N); r0 += (R)) {                                                    \
            if (r0) BARRIER(); /* wave 0 has read the previous round */                                               \
            _Pragma("unroll") for (uint u = 0; u < (R); u++) {                                                        \
                if (r0 + u < (N)) {                                                                                   \
                    part[(wv * 2 * (R) + 2 * u) * 64 + l] = accA[r0 + u];                                             \
                    part[(wv * 2 * (R) + 2 * u + 1) * 64 + l] = accB[r0 + u];                                         \
                }                                                                                                     \
            }                                                                                                         \
            BARRIER();                                                                                                \
            if (wv == 0) {                                                                                            \
                _Pragma("unroll") for (uint u = 0; u < (R); u++) {                                                    \
                    if (r0 + u < (N)) {                                                                               \
                        uint t = r0 + u;                                                                              \
                        float ra = 0.0f, rb = 0.0f;                                                                   \
                        for (uint k = 0; k < (WAVES); k++) {                                                          \
                            ra += part[(k * 2 * (R) + 2 * u) * 64 + l];                                               \
                            rb += part[(k * 2 * (R) + 2 * u + 1) * 64 + l];                                           \
                        }                                                                                             \
                        rb *= (1.0f / 65536.0f);                                                                      \
                        global float* yt = y + ((ulong)sp_ * (N) + t) * rows + tile * 128 + l;                        \
                        if ((SPLIT) == 1 && acc) {                                                                    \
                            yt[0] += ra;                                                                              \
                            yt[64] += rb;                                                                             \
                        } else {                                                                                      \
                            yt[0] = ra;                                                                               \
                            yt[64] = rb;                                                                              \
                        }                                                                                             \
                    }                                                                                                 \
                }                                                                                                     \
            }                                                                                                         \
        }                                                                                                             \
    }
#ifndef SWAR8_NO_KERNELS
// The instances below run up to 4 sets of 8 tokens in one dispatch (issue #63.2): spec.h's SWAR_MVS / SWAR3_MVS
// take the set from GID's low lg bits, lg from acc's bits 8+ (as SWAR_MVS_R / SWAR3_MVS_R above do). A set's
// tokens are its first token's rows of x8 / dx / init and its own rows of y.
#undef SWAR_TILE
#define SWAR_TILE(N, SPLIT)                                                                                        \
    uint lg = acc >> 8, set = (GID & ((1u << lg) - 1u)) * (N);                                                    \
    uint tile = (GID >> lg) / (SPLIT), sp_ = (GID >> lg) % (SPLIT);                                               \
    acc &= 255u;                                                                                                  \
    x8 += (ulong)set * cols, dx += set * nb, init += set * nb, y += (ulong)set * rows;
SWAR_MVS(swar_mv8_w8, 8, 8, 1)
SWAR_MVS_R(swar_mv8_w8_r4, 8, 8, 1, 4)
SWAR_MVS_R(swar_mv8_w4_r2, 8, 4, 1, 2)
SWAR_MVS(swar_mv8_w8_s2, 8, 8, 2)
SWAR3_MVS(swar3_mv8_w8, 8, 8, 1)
SWAR3_MVS(swar3_mv8_w4, 8, 4, 1)
SWAR3_MVS_R(swar3_mv8_w4_r2, 8, 4, 1, 2)
// spec.h's macros start with the keyword `kernel`: a macro of that name adds the attribute to the instance below it
// (it does not expand itself again)
#define kernel kernel __attribute__((amdgpu_waves_per_eu(5)))
SWAR_MVS_R_PLAIN(swar_mv8_w4_r2_o5, 8, 4, 1, 2)
#undef kernel
#endif
#endif

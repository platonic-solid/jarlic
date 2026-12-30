// Jarlic: Llama 3.x decode-step kernels for the PS4 GPU (GCN gfx701), compiled by LLVM from OpenCL C 1.2 without its
// standard headers. Same building blocks as the Qwen3-era kernels (shaders/qwen3.cl):
//   embed -> layers x (norm, wqkv, RoPE + cache, attention, wo, add, norm, gate/up, SiLU x up, down, add)
//   -> final norm -> logits -> sample.
// No RMS norm on q and k (ATTN_NO_QK_NORM), no output gate, no Gated DeltaNet layers, no MTP head.
// The RoPE table (cos then sin, [MAX_SEQ][ROPE_DIM]) is built on the CPU (chat/engine.c): the llama3 scaling lives
// there, the kernel only reads the table, as with Qwen3.5.
//
// Shape: Llama 3.2 3B -- 28 layers, hidden 3072, 24 heads / 8 kv heads (3 q heads per kv head), head_dim 128,
// RoPE on all 128 dims, vocab 128256. MAX_SEQ must equal the PML1 index's max_seq (rope table and cache).
// fp16 KV cache (k transposed [n_kv][head_dim][max_seq], v [max_seq][n_kv][head_dim]), no ATTN_SPLIT, no V_INT8.

// The shape is compiled in (pc/export_kernels_llama.py sets it; HEAD_DIM 128 for 3B/8B, 64 for 1B).
#ifndef HEAD_DIM
#define HEAD_DIM 128
#endif
#ifndef ROPE_DIM
#define ROPE_DIM 128
#endif
#ifndef MAX_SEQ
#define MAX_SEQ 4096
#endif

#define ATTN_NO_QK_NORM
#include "common.h"
#include "attn.h"
#include "prefill.h"   // Jarlic: the prompt in batches (mm_q4i_rows, rmsnorm_rows, silu_mul_rows: engine.c prefill)
#include "parakeet.cl"   // Jarlic: the dictation's kernels (engine.c asr_encoder_*; missing -> crash on use)
#include "nemotron.cl"

#include "model_config.h"
#include <stdint.h>
#include <stddef.h>

/* Opaque handle for a GPU-resident tensor (Garlic direct memory address/offset).
 * TODO(garlic): typedef this to Garlic's real buffer descriptor struct. */
typedef struct {
    uint64_t gpu_addr;
    size_t   bytes;
} gpu_buf_t;

/* Per-layer weight pointers into the single aligned Garlic weight allocation */
typedef struct {
    gpu_buf_t attn_norm;  /* [dim] FP16/FP32 */
    gpu_buf_t wq;         /* [q_dim, dim] quantized */
    gpu_buf_t wk;         /* [kv_dim, dim] quantized */
    gpu_buf_t wv;         /* [kv_dim, dim] quantized */
    gpu_buf_t wo;         /* [dim, q_dim] quantized */

    gpu_buf_t ffn_norm;   /* [dim] FP16/FP32 */
    gpu_buf_t w_gate;     /* [hidden_dim, dim] quantized */
    gpu_buf_t w_up;       /* [hidden_dim, dim] quantized */
    gpu_buf_t w_down;     /* [dim, hidden_dim] quantized */
} llama_layer_weights_t;

typedef struct {
    gpu_buf_t tok_embeddings; /* [vocab_size, dim] */
    llama_layer_weights_t *layers;
    gpu_buf_t final_norm;     /* [dim] */
    gpu_buf_t lm_head;        /* [vocab_size, dim] (or aliased if tied) */
} llama_weights_t;

/* Scratch & KV-cache buffers allocated once in Garlic memory */
typedef struct {
    gpu_buf_t x;        /* [dim] current residual stream */
    gpu_buf_t xb;       /* [dim] normed input */
    gpu_buf_t xb2;      /* [dim] attention/ffn output */
    gpu_buf_t q;        /* [q_dim] */
    gpu_buf_t k;        /* [kv_dim] */
    gpu_buf_t v;        /* [kv_dim] */
    gpu_buf_t hb;       /* [hidden_dim] gate */
    gpu_buf_t hb2;      /* [hidden_dim] up */
    gpu_buf_t logits;   /* [vocab_size] */

    /* KV cache: [n_layers, max_seq_len, kv_dim] (4-bit or FP16) */
    gpu_buf_t k_cache;
    gpu_buf_t v_cache;
} llama_run_state_t;

/* Abstract GPU backend ops — wire these to Garlic's PM4/OpenCL dispatchers.
 * TODO(garlic): map each function pointer to the real shader launcher. */
typedef struct {
    void (*embed_lookup)(gpu_buf_t out, gpu_buf_t table, int32_t token, uint32_t dim);
    void (*rmsnorm)(gpu_buf_t out, gpu_buf_t x, gpu_buf_t weight, uint32_t dim, float eps);
    void (*matmul_q)(gpu_buf_t out, gpu_buf_t x, gpu_buf_t w,
                     uint32_t out_dim, uint32_t in_dim, quant_type_t qt, uint32_t group_size);
    void (*rope)(gpu_buf_t q, gpu_buf_t k, uint32_t pos,
                 uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim, float theta);
    void (*kv_store)(gpu_buf_t k_cache, gpu_buf_t v_cache,
                     gpu_buf_t k, gpu_buf_t v,
                     uint32_t layer, uint32_t pos, uint32_t kv_dim, uint32_t max_seq_len);
    void (*gqa_attention)(gpu_buf_t out, gpu_buf_t q,
                          gpu_buf_t k_cache, gpu_buf_t v_cache,
                          uint32_t layer, uint32_t pos,
                          uint32_t n_heads, uint32_t n_kv_heads,
                          uint32_t head_dim, uint32_t max_seq_len, uint32_t sliding_window);
    void (*add_residual)(gpu_buf_t x, gpu_buf_t dx, uint32_t n);
    void (*swiglu)(gpu_buf_t out, gpu_buf_t gate, gpu_buf_t up, uint32_t hidden_dim);
    void (*sync_gpu)(void); /* Wait for final PM4 fence before CPU reads logits */
} llama_ops_t;

/* Single-token decode forward pass.
 * Returns 0 on success. For prompt prefill, call in a loop or swap in a batched kernel later. */
int llama_forward_token(
    const model_config_t  *cfg,
    const llama_weights_t *w,
    llama_run_state_t     *s,
    const llama_ops_t     *ops,
    int32_t                token,
    uint32_t               pos
) {
    if (pos >= cfg->max_seq_len) return -1;

    const uint32_t dim    = cfg->dim;
    const uint32_t q_dim  = mc_q_dim(cfg);
    const uint32_t kv_dim = mc_kv_dim(cfg);
    const uint32_t h_dim  = cfg->hidden_dim;

    /* 1. Token embedding lookup into residual stream s->x */
    ops->embed_lookup(s->x, w->tok_embeddings, token, dim);

    /* 2. Transformer layers */
    for (uint32_t l = 0; l < cfg->n_layers; l++) {
        const llama_layer_weights_t *lw = &w->layers[l];

        /* Pre-attention RMSNorm */
        ops->rmsnorm(s->xb, s->x, lw->attn_norm, dim, cfg->norm_eps);

        /* Q, K, V projections */
        ops->matmul_q(s->q, s->xb, lw->wq, q_dim,  dim, cfg->quant_type, cfg->group_size);
        ops->matmul_q(s->k, s->xb, lw->wk, kv_dim, dim, cfg->quant_type, cfg->group_size);
        ops->matmul_q(s->v, s->xb, lw->wv, kv_dim, dim, cfg->quant_type, cfg->group_size);

        /* Rotary Position Embeddings (in-place on Q and K) */
        ops->rope(s->q, s->k, pos, cfg->n_heads, cfg->n_kv_heads, cfg->head_dim, cfg->rope_theta);

        /* Append K, V to cache */
        ops->kv_store(s->k_cache, s->v_cache, s->k, s->v, l, pos, kv_dim, cfg->max_seq_len);

        /* Grouped-Query Attention (with optional sliding window for Mistral/Ministral) */
        ops->gqa_attention(s->xb2, s->q, s->k_cache, s->v_cache,
                           l, pos, cfg->n_heads, cfg->n_kv_heads,
                           cfg->head_dim, cfg->max_seq_len, cfg->sliding_window);

        /* Output projection + residual add */
        ops->matmul_q(s->xb, s->xb2, lw->wo, dim, q_dim, cfg->quant_type, cfg->group_size);
        ops->add_residual(s->x, s->xb, dim);

        /* Pre-FFN RMSNorm */
        ops->rmsnorm(s->xb, s->x, lw->ffn_norm, dim, cfg->norm_eps);

        /* SwiGLU MLP: down(silu(gate(xb)) * up(xb)) */
        ops->matmul_q(s->hb,  s->xb, lw->w_gate, h_dim, dim, cfg->quant_type, cfg->group_size);
        ops->matmul_q(s->hb2, s->xb, lw->w_up,   h_dim, dim, cfg->quant_type, cfg->group_size);
        ops->swiglu(s->hb, s->hb, s->hb2, h_dim);
        ops->matmul_q(s->xb, s->hb, lw->w_down, dim, h_dim, cfg->quant_type, cfg->group_size);

        /* FFN residual add */
        ops->add_residual(s->x, s->xb, dim);
    }

    /* 3. Final RMSNorm & LM head logits */
    ops->rmsnorm(s->xb, s->x, w->final_norm, dim, cfg->norm_eps);
    ops->matmul_q(s->logits, s->xb, w->lm_head, cfg->vocab_size, dim, cfg->quant_type, cfg->group_size);

    /* Ensure GPU finishes before CPU runs temperature/top-p sampling */
    ops->sync_gpu();
    return 0;
}

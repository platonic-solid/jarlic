#ifndef MODEL_CONFIG_H
#define MODEL_CONFIG_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

typedef enum {
    ARCH_UNKNOWN = 0,
    ARCH_QWEN35,      /* Existing Garlic LLM 9B path */
    ARCH_BONSAI_27B,  /* Existing Garlic LLM 27B ternary path */
    ARCH_LLAMA_GQA,   /* Generic RMSNorm + RoPE + GQA + SwiGLU */
    ARCH_MISTRAL_SWA  /* Same as ARCH_LLAMA_GQA with sliding window */
} model_arch_t;

typedef enum {
    QUANT_Q4_G32 = 0, /* 4-bit weights, FP16 scale per 32 weights */
    QUANT_Q3_G32 = 1, /* Optional 3-bit for larger matrices */
    QUANT_TERNARY = 2 /* -1, 0, +1 (Bonsai / BitNet style) */
} quant_type_t;

typedef struct {
    model_arch_t arch;
    quant_type_t quant_type;
    uint32_t     group_size;      /* e.g. 32 or 64 */
    uint32_t     row_align_bytes; /* GPU alignment boundary (TODO(garlic): verify) */

    /* Core Transformer dimensions */
    uint32_t vocab_size;
    uint32_t dim;             /* hidden_size */
    uint32_t hidden_dim;      /* intermediate_size (SwiGLU FFN) */
    uint32_t n_layers;
    uint32_t n_heads;         /* query heads */
    uint32_t n_kv_heads;      /* key/value heads (GQA) */
    uint32_t head_dim;        /* dim / n_heads (or explicit for Phi/Gemma) */

    /* Context & RoPE */
    uint32_t max_seq_len;
    uint32_t sliding_window;  /* 0 = full causal attention */
    float    rope_theta;
    float    norm_eps;
    bool     tie_word_embeddings;

    /* Special tokens */
    int32_t  bos_token_id;
    int32_t  eos_token_id;

    /* Exact byte offsets into the aligned .bin weight file */
    uint64_t total_weight_bytes;
} model_config_t;

/* Derived helpers */
static inline uint32_t mc_kv_dim(const model_config_t *c) {
    return c->n_kv_heads * c->head_dim;
}

static inline uint32_t mc_q_dim(const model_config_t *c) {
    return c->n_heads * c->head_dim;
}

static inline uint32_t mc_kv_mul(const model_config_t *c) {
    return c->n_heads / c->n_kv_heads;
}

/* Load sidecar config.json from disk (returns 0 on success, <0 on error).
 * Wire this to Garlic's existing JSON parser or a tiny strstr/sscanf helper. */
int model_config_load_json(const char *json_path, model_config_t *out);

#endif /* MODEL_CONFIG_H */

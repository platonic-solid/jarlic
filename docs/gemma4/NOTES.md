# Gemma 4 E4B clove — architecture notes and plan

Decision (2026-12-30): the next clove after the Llama family is **Gemma 4 E4B** (`google/gemma-4-E4B-it`,
Apache 2.0, released 2026-03). Gemma 4 12B Unified does not fit a base PS4 at 4/3-bit (11.95B params: q4i 6387 MiB,
q3i 4968 MiB against ~5000 MiB); Unsloth's UD-IQ2_M (4.21 GB / 4018 MiB) would fit only with our own 2.5-bit
format. E4B at q4i fits like the 9B (~4005 MiB of weights → ~4240 MiB at 8K, 4369 at 16K) and shares the whole
architecture with E2B and 12B Unified, so the engine path serves the family.

## Sources

- HF `google/gemma-4-E4B-it`: `config.json`, `tokenizer.json` (262 144 tokens, 514 653 merges), `chat_template.jinja`,
  `tokenizer_config.json` (fetched into `models/gemma-4-E4B/`, ignored by git).
- Weights for conversion: `unsloth/gemma-4-E4B-it-GGUF` → `gemma-4-E4B-it-BF16.gguf` (15 053 097 856 B, text-only,
  720 tensors, 7.518 B params), on Dell at `~/garlic/models/gemma4/`. Audio/vision projections are a separate
  `mmproj` (skipped for a text-only clove). Google's QAT `q4_0` GGUF is 5.15 GB (doesn't fit); Unsloth's QAT
  `UD-Q4_K_XL` is 4.22 GB — a fallback source if bf16-derived q4i quality disappoints.
- Reference code: transformers `modeling_gemma4.py` (Gemma4TextModel / Gemma4TextAttention / Gemma4TextDecoderLayer
  / Gemma4TextRotaryEmbedding) + `modeling_rope_utils.py` (`_compute_proportional_rope_parameters`).

## Architecture (text-only, from config.json + GGUF metadata)

- 42 layers, hidden 2560, inter 10240, vocab 262 144 (tied: lm_head = token_embd), 8 q heads, 2 KV heads,
  eps 1e-6, `final_logit_softcapping` 30, context 131 072, sliding window 512.
- **Hybrid layers**: full attention at 5, 11, 17, 23, 29, 35, 41 (rest sliding).
  - sliding: head_dim 256, RoPE over all 256 dims (rotate_half pairs (i, i+128)), theta 10 000.
  - full: head_dim 512, **proportional RoPE** (p-RoPE): only 64 of the 256 pairs rotate (dims 0..63 & 256..319),
    inv_freq[i] = 1e6^(-2i/512) for i < 64, 0 after (cos = 1, sin = 0); 192 pairs untouched. GGUF's
    `rope_freqs.weight` (256,) is the mask: 64 × 1.0 then 192 × 1e30.
- **Attention** (Gemma4TextAttention): scaling = **1.0** (no 1/sqrt(d)); q → per-head RMSNorm (`attn_q_norm`, weight
  [head_dim]) → RoPE; k → `attn_k_norm` → RoPE; v → RMSNorm **without weight** (`v_norm`); GQA 4:1
  (8/2). sliding mask: positions pos-511..pos; full: 0..pos.
- **KV sharing** (`num_kv_shared_layers` 18): layers 24..41 are consumers — no k_proj/v_proj/k_norm/v_norm (the GGUF
  still carries tensors, skip them). Producer ("store") layers: **22** (sliding) and **23** (full). A consumer
  reuses its producer's K/V (post-norm, post-RoPE) for every position; sliding consumers still mask to the window,
  so the producer 22 only needs a 512 ring; producer 23 (full) needs the whole context.
- **Decoder layer** (Gemma4TextDecoderLayer), sandwich norms (plain weight, not 1+w):
  `h = rmsnorm(x, attn_norm); o = rmsnorm(o_proj(attn(h)), post_attention_norm); x += o;`
  `h = rmsnorm(x, ffn_norm); m = rmsnorm(down(GeGLU(gate(h), up(h))), post_ffw_norm); x += m;`
  GeGLU = `gelu_pytorch_tanh(g) * u`, gelu_tanh(x) = 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))).
- **Per-Layer Embeddings (PLE)** (Gemma 4 keeps Gemma 3n's):
  `idn = per_layer_token_embd[tok] * 16` (sqrt(256)); `ctx = rmsnorm_256(per_layer_model_proj(embed) / sqrt(2560))`;
  `ple = (ctx + idn) / sqrt(2)` reshaped [42][256] (embed = token_embd[tok] * bf16(sqrt(2560)) = 50.5 here; the
  model's embed_scale buffer is bf16).
  In each layer after the FFN: `p = rmsnorm(proj(gelu_tanh(inp_gate(x)) * ple[i]), post_norm); x += p;` then
  `x *= layer_scalar[i]` (layer_output_scale, 1 float a layer).
- Final: `x = rmsnorm(x, output_norm); logits = token_embd @ x; logits = 30 tanh(logits / 30)`.

### GGUF tensor names (llama.cpp) ↔ HF module

| GGUF | HF | shape [out, in] |
|---|---|---|
| `token_embd.weight` | `embed_tokens` (also lm_head) | [262144, 2560] |
| `per_layer_token_embd.weight` | `embed_tokens_per_layer` | [262144, 10752] (42×256) — PLE table, 2.82 B params |
| `per_layer_model_proj.weight` | `per_layer_model_projection` | [10752, 2560] |
| `per_layer_proj_norm.weight` | `per_layer_projection_norm` | [256] |
| `output_norm.weight` | `norm` | [2560] |
| `blk.N.attn_norm` | `input_layernorm` | [2560] |
| `blk.N.post_attention_norm` | `post_attention_layernorm` | [2560] |
| `blk.N.ffn_norm` | `pre_feedforward_layernorm` | [2560] |
| `blk.N.post_ffw_norm` | `post_feedforward_layernorm` | [2560] |
| `blk.N.post_norm` | `post_per_layer_input_norm` | [2560] |
| `blk.N.layer_output_scale` | `layer_scalar` | [1] |
| `blk.N.attn_q` / `attn_q_norm` | `q_proj` / `q_norm` | [2048 or 4096, 2560] / [256 or 512] |
| `blk.N.attn_k` / `attn_k_norm` | `k_proj` / `k_norm` | [512 or 1024, 2560] / [256 or 512] |
| `blk.N.attn_v` | `v_proj` (+ weightless v_norm) | [512 or 1024, 2560] |
| `blk.N.attn_output` | `o_proj` | [2560, 2048 or 4096] |
| `blk.N.ffn_gate` / `ffn_up` / `ffn_down` | MLP | [10240, 2560] / [10240, 2560] / [2560, 10240] |
| `blk.N.inp_gate` | `per_layer_input_gate` | [256, 2560] |
| `blk.N.proj` | `per_layer_projection` | [2560, 256] |

## Verified so far

- `pc/gemma4_ref.py` (NumPy, q4 weights, GGUF reader; `--qc=DIR` keeps the quantized matrices as .npy): the
  chat-template prompt ids `2,105,2364,107,3689,563,506,5279,529,7001,236881,106,107,105,4368,107`
  ("<bos><|turn>user\nWhat is the capital of France?<turn|>\n<|turn>model\n") give greedy
  `818, 5279, 529, 7001, 563, 5213, 50429, 84750, 106` = **"The capital of France is **Paris**.<turn|>"** — a
  correct answer, so the forward matches the model's intent (RoPE p-RoPE, KV sharing, PLE, gelu, softcap).
  ~7 s a token in pure NumPy on 4 cores (q4 matmuls with dequantize per chunk); quantization of 4.7 B params
  ~6 min the first time.
- `pc/budget_gemma4.py` (q4i weights, fp16 KV): weights 4005 MiB (ffn 1772, PLE table 1512, embed 360, attn q/o
  276, PLE proj 44, attn k/v 39, norms 2), KV sliding ring 20, KV full layers 128 @8K, RoPE 24, workspace ~64 →
  **4241 MiB @8K**, 4369 @16K, 4625 @32K (ceiling 4654 with 448 MiB flexible, 5006 thin).
  PLE table at q3i saves 394 MiB; TQ 4-bit KV on the 4 full layers makes their 128 MiB → ~32 MiB.
- `pc/convert_gemma4.py` (Dell: 165 s, 3.2 GB RSS): writes `models/gemma-4-e4b/gemma-4-e4b-q4i.bin`
  (4 199 881 216 B = 4005.3 MiB, 665 records) and `chat/assets_gemma4/model.idx` (PMG4, 24 196 B; sliding mask
  0x1f7df7df7df, producers s=22 f=23); `--check` re-reads embed, q/k/v, gate/up/down, inp_gate, proj, ple_model_proj
  and the norms and confirms they are quantize_q4 of the BF16 GGUF.

## Plan (next steps)

1. `pc/convert_gemma4.py`: BF16 GGUF → `/data/gemma-4-e4b-q4i.bin` + `chat/assets_gemma4/model.idx` (new magic
   `PMG4`): 192-byte base header + extension (sliding mask, ple_dim, softcap, window, embed scale, producer
   layers) then 36-byte records. Weights: matrices q4i (fmt 3), PLE table **q4row** (fmt 4: contiguous row, 6048 B
   a token, one lookup per token), norms/scale f32 (fmt 0). Layout draft: embed, final_norm, ple_table, ple_proj,
   ple_norm; then per layer: 5 norms + layer_scale (f32), q, q_norm, o, ffn(gate, up, down), inp_gate, proj; plus
   k, k_norm, v only on non-consumer layers.
2. **done** — `pc/export_tokenizer_gemma.py` writes `chat/assets_gemma4/tokenizer.bin` (9.0 MB, magic `PTKG`,
   same container as PTOK: 262 144 tokens, 514 653 merges; token bytes are the display form, ▁ written as a space;
   flag bit 1 marks the 256 `<0xXX>` byte tokens, bit 0 special = the 24 added_tokens). `chat/tokenizer.c` Gemma
   mode: `tok_load` accepts `PTKG` and builds a codepoint → id table (19 227 single-codepoint tokens → 65 536
   slots, 768 KiB); `encode_gemma` normalizes space → ▁, looks each codepoint up (else byte fallback), then merges
   the symbols by rank with a heap over the whole text (no pre-token regex). Special tokens are not matched in
   text: the templates push their ids (`<|turn>` 105, `<turn|>` 106, `<|channel>` 100, `<channel|>` 101,
   `<|tool_call>` 48, `<tool_call|>` 49, `<|tool_response>` 50, `<tool_response|>` 51, `<|"|>` 52, `<|think|>` 98,
   `<bos>` 2, `<eos>` 1). `tests/tokenizer_gemma_test.c` + `tests/gemma_tok_cases.txt`: 26 cases equal Hugging Face
   tokenizers' ids (added tokens off), every encoding decodes back through `tok_piece`, 4/16/100 KB texts round-trip
   (3.4 bytes a token), max respected; the PTOK test still passes.
3. **done (decode kernels)** — `shaders/gemma4.cl` + `pc/export_kernels_gemma4.py` -> `chat/assets_gemma4/kernels.bin`
   (27 kernels, 50 060 B of code, no spills):
   - full layers: `#include "attn.h"` with HEAD_DIM 512, ROPE_DIM 512, `ATTN_NAME(x) g4f_##x` and the new
     `ATTN_V_NORM` (attn.h's v branch: weightless RMS norm of each head, eps — used by Gemma); `g4f_qk_rope_cache`,
     `g4f_attn_part`, `g4f_attn_combine` (LDS 47 KiB). qk_rope_cache does q_norm/k_norm (both weighted) and RoPE
     from the table; the p-RoPE mask (cos 1 / sin 0 past 64 pairs) is baked into the CPU rope table.
   - sliding layers (head_dim 256, ring WINDOW=512): `g4s_qkv_rope` (groups: n_heads q with q_norm+RoPE in place;
     n_kv k with k_norm+RoPE into the ring k [n_kv][256][WINDOW]; n_kv v with v_norm into ring v
     [WINDOW][n_kv][256]; **n_kv = 0 -> q only**, for the KV-sharing consumers), `g4s_attn_part` / `g4s_attn_combine`
     (attn.h's flash-decoding over the blocks of the window; `lo = max(0, pos-511)`, first block `lo/64`, last
     `pos/64`: **a window touches up to 9 aligned blocks** (G4S_MAXB = WINDOW/64 + 1), lanes before lo or past pos
     masked; ring slot p % WINDOW, a 64-block never wraps).
   - new small kernels: `embed_q4row` (PLE row, q4row -> float * scale), `ple_combine` (per slice of 256:
     rmsnorm(ctx*scale, norm_w) + idn, * comb_scale), `gelu_mul` (GeGLU, also the PLE gate), `scale_f32`,
     `rmsnorm_add` (x += rmsnorm(y)*w), `softcap` (30 tanh(x/30)).
   - `tests/gemma4_attn_sw_test.py`: the sliding ring/window/block math in NumPy against plain attention — 152
     positions across block and window boundaries match (worst error 5.6e-17).
   - grids (engine): embed_q4i 1 group; scale_f32 ceil(n/256); embed_q4row 1; block_sums ceil((n/32)/256) (2 groups
     for 10240/10752); matvec_q4i rows/64; ple_combine 42; g4s_qkv_rope / g4f_qk_rope_cache n_heads + 2 n_kv
     (consumer: n_heads); attn_part nblocks * n_kv (sliding nblocks = pos/64 - max(0,pos-511)/64 + 1; full
     nblocks = ceil((pos+1)/64)); attn_combine n_heads when nblocks > 1; gelu_mul ceil(n/256); rmsnorm_add 1;
     softcap ceil(vocab/256). qkv scratch: q [n_heads][hd], k [n_kv][hd], v [n_kv][hd] contiguous (full: 6144
     floats; sliding: 3072). sliding part buffer: n_heads * 9 * 258 * 4 = 74 KiB; full: n_heads * (MAX_SEQ/64) *
     514 * 4 = 2.1 MiB at 8K.
   - not yet: batched prefill rows (mm_q4i_rows can serve the same matrices; gelu_mul_rows, rmsnorm_rows from
     prefill.h) — first engine version reads prompts token by token.
4. **done** — Engine (`engine.h`, `engine_index.inc`, `engine.c`): `e->gemma4`; PMG4 parsed (16-word extension, 5
   global records + 17/14 a layer); `e->head_dim` = 512 for the shared buffers (e->attn, e->qkv, part), `g4_hd_s`
   256 for sliding; two CPU-built rope tables (`g4_rope_s` [max_seq][256] θ10k, `g4_rope_f` [max_seq][512] θ1e6
   with the p-RoPE mask: cos 1 / sin 0 past 64 pairs); caches: 20 sliding rings (window 512; k [n_kv][256][512],
   v [512][n_kv][256]) + 4 full caches [n_kv][512][max_seq], the 18 consumers have none and read the producer's
   (22 sliding, 23 full); PLE buffers; `g4_lscale[42]` read from the file. `gemma4_step` (called from `step()`):
   embed_q4i → * embed_scale; embed_q4row (PLE) + per_layer_model_proj → ple_combine; per layer: rmsnorm, q/k/v
   matvecs, g4s_qkv_rope / g4f_qk_rope_cache (n_kv = 0 for consumers: q only), g4s/g4f attn_part (+ combine when
   >1 block), o, rmsnorm_add, GeGLU (gelu_mul), down, rmsnorm_add, PLE: inp_gate → gelu_mul with the ple slice →
   proj → rmsnorm_add(post_norm) → scale_f32(layer_scale); final norm, matvec embed (tied head), softcap 30,
   sample. Prompt is read token by token (no batched prefill yet: `e->pf = 0`).
5. **done** — Chat (`main.c`): system_ids = `<bos>` [ `<|turn>system\n` trimmed text `<turn|>\n`] (set_prompt 2:
   bos only); start_turn: [if need_close: `<turn|>\n`] `<|turn>user\n{text}<turn|>\n<|turn>model\n`; no thinking;
   REPLY_END = `<turn|>` 106 or `<eos>` 1 (already via eos/eos2); MODEL_NAME "Gemma-4-E4B".
   API (`api_run.inc`, `api_proto.c`): `api_prompt_gemma4` — the template with system/developer, user, model,
   tool declarations (`<|tool>` declaration:NAME{description:<|"|>..<|"|>,parameters:{properties:{..},required:[..],
   type:<|"|>OBJECT<|"|>}} `<tool|>`), model tool_calls (`<|tool_call>call:NAME{k:v,...}<tool_call|>`, keys bare,
   quotes as id 52), tool responses (`<|tool_response>response:NAME{value:<|"|>content<|"|>}<tool_response|>`, name
   from the call's id) inside the model turn, no `<turn|>` at the end of tool results and `api_g4_open` makes
   `api_turn_gemma4` add no `<|turn>model\n` then (also no header after a trailing call: it adds `<|tool_response>`
   to prompt the answer); tool_choice required/named forces `<|tool_call>call:NAME{`. Tool-call markers 48/49 go
   into the reply text; `api_parse_tool_calls_gemma` turns `<|tool_call>call:NAME{...}<tool_call|>` into
   ApiToolCall (strings `<|"|>..<|"|>`, objects with bare keys, arrays, numbers/true/false/null), text before the
   first call = content, only offered names, trailing blanks only. No thinking channel. Tool schemas are emitted in
   source order (the template's dictsort is not done).
   Tests: `tests/api_run_test.c` — test_gemma4_prompt (user only, system trimmed, tools declaration, call+response
   flow + api_turn, forced call), test_gemma4_calls (parse: strings with commas/braces inside, objects, arrays,
   numbers/null, two calls, text before, unoffered/cut/trailing text rejected, parallel_tool_calls false):
   2903 checks, 0 failed. `tests/load_index_test.c` updated for PML1/PML4 rec0 & per-layer counts (38 checks, 0).
6. **done** — `build_chat.py --gemma4` → `build/chat/IV0000-PSAI00013_00-PS4LOCALAICHAT13.pkg` ("Jarlic Gemma
   test", 77.5 MB; assets = chat/assets + assets_gemma4's kernels.bin, model.idx, tokenizer.bin). Staged on the
   console: `/data/pkg/Jarlic-Gemma-test.pkg`, `/data/gemma-4-e4b-q4i.bin` (4 199 881 216 B).

## First console run — what to look for

- `kernels.bin` 27 kernels; `Gemma 4: 42 layers; sliding window 512 (ring cache), full 24 at context 8192; KV
  sharing from layer 24 (producers 22 sliding, 23 full); head dims 256 sliding / 512 full; PLE 256` then
  `language model ready; GPU memory used ~4200 of ~4654 MiB`.
- Chat: short question → expected answer like the reference ("The capital of France is **Paris**."). Prompt is read
  token by token: count ~? s for a short question; measure tokens/s for the reply.
- API: `POST /v1/chat/completions` without and with tools; `model` reported as "Gemma-4-E4B".
- If it does not start: `prefill`/step bugs show as garbage text or an engine error in `/data/ps4ai_log` (log name is
  the default; check main.c LOG_NAME for non-27B builds).
- Known gaps: no batched prefill (slow prompts; next: mm_q4i_rows + gelu_mul_rows/rmsnorm_rows), no state copies
  (engine_state_size 0 → system prompt re-read every new chat, API re-reads the whole prompt), no voice (no TTS
  kernels), tool schemas not sorted, no `<channel>` thinking.

## Console results (first launch, base PS4 fw 13.02, "Jarlic Gemma test" PSAI00013)

Log: tokenizer 262144 tokens, 514653 merges, 8791 KiB read in place (PTKG); weights load 51 s (2.6 -> 53.6 s);
`Gemma 4: 42 layers; sliding window 512 (ring cache), full 24 at context 8192; KV sharing from layer 24 (producers
22 sliding, 23 full); head dims 256 sliding / 512 full; PLE 256`; **language model ready; GPU memory used 4189 of
4654 MiB**; T3 not loaded (kernel t3_sample missing) -> voice not available; Parakeet dictation loaded (393 MiB) ->
**4582 of 4654 MiB used**, system RAM 358 MiB free; no MTP head (spec off); API on :8080.

API tests (curl from asherai):
- `/v1/models` -> `Gemma-4-E4B`, context_length 8192.
- "What is the capital of France?" T=0 -> **"The capital of France is **Paris**."** (16+8 tokens, 0.75 s total,
  30.3 tok/s; prompt 16 tokens 0.43 s).
- "Explain in 3 short sentences why the sky is blue." -> coherent 3-sentence answer, 21+41 tokens 1.98 s (30.3 tok/s).
- stream=true: deltas stream correctly ("Here is the count from 1 to 10 in words:...").
- tools: model emitted `<|tool_call>call:get_weather{city:<|"|>Lima<|"|>}<tool_call|>`; parsed to 1 tool call,
  finish "tool_calls", 14 tokens 0.5 s — **bug found**: API arguments came out `{"city":Lima}` (unquoted) because
  token 52 `<|"|>` was dropped from the reply text (a special token: tok_piece 0 bytes). Fixed in api_run.inc
  (tokens 48/49/52 of a Gemma reply become text) — e39fb3e, pkg re-uploaded; **re-verify on console pending**
  (expect `{"city":"Lima"}` and a tool-response round trip).

Numbers: decode 30.3 tok/s; prefill token-by-token ~37 tok/s (16 tokens 0.43 s, 99 tokens 2.67 s) — batched
prefill (mm_q4i_rows + gelu_mul_rows) would cut long prompts.

Next after the tools re-check: batched prefill rows, multi-turn tool-response round trip with API, chat screen
(system prompt read each new chat: no snapshots), optional state copies (20 rings + 4 full caches).

## Batched prompt reading on the console (1b04a8c)

Load: 4199 of 4654 MiB before dictation (was 4189: +10 MiB for the pf buffers), 4593 after Parakeet; mm_tune picked
`r8` for every tuned shape (2048x2560, 2560x2048, 10240x2560, 2560x10240, 4096x2560, 2560x4096). The same answers
as token by token (capital, the sky paragraph verbatim, the weather tool round trip):
- 16-token prompt + 8 reply: 0.56 s total (prompt 0.43 s -> ~0.25 s);
- 21-token prompt: prompt 0.30 s (was 0.56), reply 30.4 tok/s;
- 141-token tool prompt: prompt **1.59 s (was 3.79 s)** — 2.4x;
- **384-token prompt: 4.33 s = 89 tok/s** (token by token would be ~10.4 s) — now compute-bound (7.5 B params x 2
  flops x 32 tokens = 478 GFLOP in ~0.33 s per batch = ~1.45 TFLOPS, ~79 % of the base PS4's 1.84 TFLOPS peak;
  ceiling ~120 tok/s). Decode stays 30.4 tok/s (memory-bandwidth bound: 4.2 GB read a token).

Note: `mm_tune` tunes q/o/gate/down only (the PLE projection 10752x2560 uses mm_q4i_rows r16; a few tens of ms on
long prompts).

## Wrap-up notes (this session)

- **PLE projection in mm_tune** (mm_tune_one refactor): the 10752 x 2560 ple_model_proj is tuned too (the log now has
  seven `mm tune` lines).
- **State snapshots — not possible as things stand**: the whole Gemma 4 state is 4 full caches (4 x 33.5 MiB = 134 MiB
  at 8K) + 20 sliding rings (20 x 1.18 MiB = 23.6 MiB) = ~158 MiB; after the model + Parakeet only ~61 MiB of the
  4654 MiB block are free. cost without them is small now: chat re-reads the 38-token system prompt each new chat
  (0.46 s -> ~0.25 s batched); API re-reads its prompt each request at ~89 tok/s.
- **E2B is not a drop-in clove**: its text config has num_key_value_heads 1 (8 q heads per kv head); the attention
  kernels (attn.h GQ_MAX 4, g4s G4S_GQ 4) take 4. E4B (2 kv heads) is the shape they fit. E2B would need a 8:1 GQA
  variant (and it is a different vocab-less? no, same 262K tokenizer/PLE 256: converter would otherwise work).
- GUI pass: Settings > Performance (model + prompt batches / TurboQuant / 8-token SWAR switches), loading screen
  credit line shows "Jarlic · Gemma-4-E4B · Parakeet · PS4 GPU". pkg rebuilt and uploaded (PSAI00013).


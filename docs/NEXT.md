# Jarlic — working notes / next steps (2026-12-30)

A fresh session's reading list. Branches: `perf-9b` = `llama-port` (both at the tip), `main` = upstream 1.23.
All tests and numbers below are from a base PS4 (fw 13.02) unless said otherwise.

## What Jarlic is

A GPLv3 fork of Garlic LLM (Leonardo Alegría) 1.23 that adds a **Llama-family path** (`PML1` index, `shaders/llama.cl`)
next to upstream's Qwen3.5-9B and Ternary Bonsai 27B, plus a few 9B speed-ups from upstream issues #62/#63.

Vocabulary: a **clove** = one model's asset folder (`kernels.bin` + `model.idx` + `tokenizer.bin`); a **bulb** = a
package/app carrying several cloves with a picker (not built yet).

## State (all in the tree, pushed)

- **Llama family** (PML1, q4i/q3i, fp16 KV): Llama 3.2 3B (`--llama`, PSAI00010), 3.2 1B (`--llama=1b`, PSAI00011),
  3.1 8B (`--llama=8b`, PSAI00012; q3i gate/up, untied head). Converter `pc/convert_llama.py`, kernels
  `pc/export_kernels_llama.py` (`shaders/llama.cl`: common.h + attn.h + prefill.h), reference `pc/llama_ref.py`.
  - **Batched prompt reading** (`engine.c prefill()`/`pf_mats()`, kernels from `prefill.h`): 3B 451 tokens in
    3.30 s vs 7.25 s token-by-token (2.2x), same replies; 8B 7.12 s (q3i gate/up -> `mm_q3i_r8`); 1B 1.23 s (366 tok/s).
    `mm_tune` picks per-shape kernels at start-up (`mm tune ...` log lines). `/data/garlic_pf.txt` = `0` turns it off.
  - **Context**: 3B 16384, 1B 32768, 8B 4096 (fp16 KV = 2*n_kv*head_dim*2*layers bytes/token: 112 KB 3B, 128 KB 8B;
    the 8B uses 4446 of 4654 MiB, so its window is memory-bound until the KV cache is quantized (int8 V or TQ)).
    How: `export_kernels_llama.py --max-seq=N` + `max_seq` field (offset 32) in `model.idx` must match.
    On console: 3B `context_length` 16384, a 6337-token needle prompt answered correctly.
  - **API** (Llama): Llama 3.x template (`api_prompt_llama`, `api_l3_*`), `Today Date` from the clock
    (`api_today_date`), Llama tool calls are JSON (`api_parse_tool_calls_llama`): a reply is a call only when it is
    nothing but JSON objects naming tools the request offered (several objects or an array; `<|python_tag|>` allowed);
    `tool_choice` required/named forces the call's opening; streamed text with tools goes out as it comes unless it
    could be a call. `test_llama_calls` in `tests/api_run_test.c`.
  - No TTS kernels in the Llama kernel set (`t3_sample` missing) - voice mode not available for Llama cloves;
    Parakeet dictation is (same `assets` as the 9B, loaded from `/data/parakeet-v3-q4i.bin`).
- **9B perf (upstream issues #62/#63)** on the 9B test app (PSAI00009, `build_chat.py --test`):
  - #63.1 + #63.2 (8-token SWAR sets start together; up to 4 sets a dispatch): prompt 444 tokens cold, temp 0:
    4.91 s vs 1.23's 4.99 s (~2 %).
  - #62.1 (API writes the question's copy to its file once at a run's first tip; tips stay at the start of the
    work memory): 5-step tool chain 12.4 s vs 1.23's 17.9 s (-31 %); question's copy written once (1.4 s), steps
    then ~1.05 s from the tip in memory.
  - #62.2 (load-ahead SWAR kernels) built and reverted: slower on console (8-token q4s `w8` 0.843 vs 0.579 ms).
  - 9B kernels need **Zig 0.13.0** (`pc/export_kernels_9b.py`; 0.14.1 spills `swar_mv8_w4_r2_o5`); the app builds
    with 0.14.1. `pc/gcn_emu.py` knows `vcc_lo/vcc_hi` as s_load operands.
  - For the API state copies the 9B needs its dictation work memory: `/data/parakeet-v3-q4i.bin` (in `/data` now,
    extracted from the 1.23 package, together with the Chatterbox TTS weights and `qwen3.5-9b-mtp.bin`).

## Tests that need no console

`tests/api_run_test.c` (9B and `-DGARLIC_27B`), `tests/swar_groups_test.c` (needs a kernels.bin argument),
`tests/swar8_emu_test.py` (+ `pc/gcn_emu.py`), `tests/q27_emu_test.py`, `tests/tern_msad_emu_test.py`.
Build the C ones with `zig cc` (Linux) - see each file's header. `pc/export_kernels_9b.py` rebuilds the 9B
`kernels.bin`/`kernels64.bin`.

## Pending decisions (the next work)

1. **Gemma 4 clove — decided: E4B** (2026-12-30). Gemma 4 12B Unified (what Gemini suggested) does not fit a base
   PS4 at 4/3-bit (11.95 B params → q4i 6387 MiB, q3i 4968 MiB; Unsloth's UD-IQ2_M is 4018 MiB but needs our own
   2.5-bit format). E4B (7.52 B text params, Apache 2.0) fits like the 9B and shares the whole architecture with
   E2B and 12B Unified. **Read `docs/gemma4/NOTES.md`**: architecture (hybrid sliding-512 / full layers with
   different head dims, p-RoPE, q/k/v norms, KV sharing, PLE tables, GeGLU, softcap), GGUF tensor map,
   budget, and what is done: `pc/gemma4_ref.py` (NumPy reference, answered "The capital of France is **Paris**."),
   `pc/budget_gemma4.py`, `pc/convert_gemma4.py` (PMG4 index + 4005 MiB weights, verified).
   **Ready to run on the console** (f2e8076): tokenizer (PTKG + Gemma mode, tests), `shaders/gemma4.cl` (27
   kernels), engine path `e->gemma4`/`gemma4_step`, chat + API templates incl. Gemma tool calls, `build_chat.py
   --gemma4` → "Jarlic Gemma test" (PSAI00013); staged on the console: `/data/pkg/Jarlic-Gemma-test.pkg`,
   `/data/gemma-4-e4b-q4i.bin`. **On the console**: chat/API/streaming/tools verified (30.4 tok/s decode; "The
   capital of France is **Paris**."; tool round trip). **Batched prompt reading done** (1b04a8c: ring WINDOW+64,
   gemma4_prefill; 384-token prompt 4.33 s = 89 tok/s, near the PS4's compute ceiling; 141-token tool prompt
   3.79 -> 1.59 s). Still open: no state copies (every request reads its whole prompt; no snap/pin), no voice, PLE
   proj not in mm_tune, chat screen to be tried by the user.

   Earlier options, for reference:
   - Qwen3.5-9B (upstream, complete: 64K ctx via TurboQuant 4-bit cache, MTP speculative decode 41-49 tok/s, tools,
     Python runner, voice in/out) - the only feature-complete clove today.
   - **Gemma 2 9B**: new engine path (alternating sliding-window-4096 / global attention, head_dim 256, GeGLU,
     attention-logit softcap 50 + final softcap 30, (1+w) RMSNorm folded at conversion, 256K SentencePiece
     tokenizer), tight memory on base PS4 (needs quantized cache + mixed precision like the 9B).
   - **Gemma 3 4B**: modern, fits easily (1024-token sliding window on 5/6 layers); same class of new-path work.
   - Llama 3.1 8B (have; 26 tok/s, 4K ctx): possible boosts = quantized KV, or 1B drafting the 3B (same tokenizer).
   - Maple (reference/upstream-forks/maple: 20B MoE ternary, ~1B active, claimed ~104 tok/s) - study in the repo.
2. **The bulb**: one app + `cloves/` manifest (name, ctx, model.idx, kernels.bin, tokenizer.bin, weights path) + a
   Settings -> Model picker; switching restarts with that clove's assets (27B stays a separate program, like the
   dual package). Cloves to start with: Qwen3.5-9B, Llama 3.2 1B/3B, Llama 3.1 8B (+ Gemma later).
3. **Brand assets** (`docs/brand/`, 119 MB, moved from `Downloads/jarlic-gui`): banners (dark/light), wordmarks,
   logos, favicons/app icons/PWA icons, initializing/loading GIFs + MP4s, light-mode UI idea sketches with labels
   (`ui-ideas/`), screen renders. Not wired into the build; candidates for README/web portal/light theme/PS4
   icon0.png. The generator's `OLD/` folder and the phone photos stay out of the repo.
4. **UI options — done** (this session): Settings › **Performance** page: the model loaded (name · context, SR_INFO)
   and three switches kept as files in `/data` (apply at the next start, toast `S_NEO_NEXT_START`): Prompt in batches
   (`garlic_pf.txt`), TurboQuant cache (`garlic_tq.txt`), 8-token SWAR (`garlic_lotes.txt`); toggling off writes "0",
   on removes the file. The main Settings menu has the Performance row (Quit's description dropped so 7 rows fit).
   Loading screen: the quiet credit line now names the model actually loaded for the Llama and Gemma apps
   (`ui_model`, set in main.c loading(): "Jarlic · Gemma-4-E4B · Parakeet · PS4 GPU"); the Qwen/27B apps keep their
   lines. New StrIds S_OPT_PERF… S_PERF_LOTES_DESC in ui.h / ui_strings.inc (11 languages).
5. GitHub header: **done** (99e1087) — `docs/jarlic/jarlic-llm-banner.png` at the top of README ("Jarlic LLM /
   Garlic LLM, unbundled. Run Llama 3.x + Qwen3.5 on the PS4's GPU." + GPLv3 fork credit line, Built with Llama).

## Git / licence notes

`NOTICE`, `CREDITS.md`, `LICENSE` kept; `LLAMA-NOTICE.md` for Meta's tokenizer files ("Built with Llama").
`llama_port/README.md` is the build recipe (OpenOrbis + Zig 0.14.1; kernels 0.13.0). Don't put LAN details in
the repo. Gemma 4 E4B is Apache 2.0 (google/gemma-4-E4B-it) — add its notice when the clove ships; the tokenizer
files come from that HF repo.

## Session wrap (evening of 2026-12-30) — state and what is left

Done & pushed: **d82b7f7** (pkg uploaded to the console: `/data/pkg/Jarlic-Gemma-test.pkg`, 105 MB):
- **Dictation crash CE-34878-0 fixed**: `parakeet.cl` + `nemotron.cl` are included in `gemma4.cl` and `llama.cl`
  (the dictation kernels were only in the 9B's kernels.bin; the ASR code looked them up in the clove's file ->
  NULL kernel -> crash at the first transcript). `asr_init` now checks the kernels and turns dictation off (log line)
  if a file lacks them. Llama clove kernels rebuilt too (assets_llama, _1b, _8b: 49 kernels). **Not yet re-tested on
  the console** (reinstall the new pkg, log in with Type (X) -> dictation).
- **Loading screen**: `assets/splash.bin` = docs/brand/loading/initialize-dark.gif played once, then
  `assets/loading.bin` = loading-dark.gif looped in `draw_loading` (640x360 at y=190; brand block only as fallback).
  `pc/export_jarlic_brand.py` builds both from docs/brand (+ `--sys` for icon0/pic1).
- **Brand**: `assets/logo.bin` (PIMG, 3 images): 64px favicon-dark (header icon + note avatar, text kept),
  168px jar icon (`icon-dark-transparent`, empty chat page + loading fallback), 440x72 "Jarlic LLM" dark wordmark
  (under the jar on the empty page and in brand_block; drawn "Jarlic" letters only if logo.bin is old).
- **Performance page descriptions**: 2-line wrapped descs in `draw_settings_page`; the three options now explain
  themselves (prompt batches, TurboQuant = Qwen3.5 only, 8-token SWAR = Qwen3.5 only, 8 tokens per weight read, off
  = 4), all 11 languages. Note: the new CJK strings may lack glyphs in the bundled fonts (export_chat reads
  ui_strings.inc for glyph sets; fonts not rebuilt).

Not done (next session):
1. **API settings + change model** (asked): plan:
   - `ApiJob` gets a kind (chat / settings GET / settings POST): `api.c` routes `GET|POST /v1/settings` to the job
     queue; `api_job` (api_run.inc) answers GET with a JSON of the current settings (model, context, theme, lang,
     asr, prompt mode, think, pf/tq/lotes toggles) and POST applies fields (theme live via theme_set+settings_save,
     prompt/think live, toggles via toggle_flip, lang needs restart) and replies the new JSON + restart_required.
   - **The bulb** (one pkg with several cloves): `build_chat.py --bulb` ("Jarlic bulb test", PSAI00015?): assets +
     `assets/cloves/<name>/{kernels.bin,model.idx,tokenizer.bin,...}` (qwen3.5-9b from assets_9b + assets
     tokenizer/mtp/rows_extra/kernels64; gemma-4-e4b; llama-3.2-3b; llama-3.2-1b; llama-3.1-8b) + `cloves.txt`
     (name<TAB>title). main.c: read manifest + `/data/garlic_clove.txt`, eng_assets = clove dir, tokenizer from the
     clove dir (put tokenizer.bin in every clove), skip model_choose; ASR/T3/S3G stay from ASSETS (engine gets
     ASSETS for asr; check voice_load dir = ASSETS). Settings > Performance model row becomes a picker (page_menu)
     writing the clove file and restarting via sceSystemServiceLoadExec("/app0/eboot.bin", NULL) (+ DUAL_API_FILE
     if the API was on, ext_try_end/ext_block_close first — same as dual_exec). api.c: api_set_cloves(list, cur):
     /v1/models lists all, a chat "model" naming another clove answers 503 model_loading and sets a switch flag the
     main loop acts on (like dual_switch_api).
2. **Llama checkpoints moved to Dell (unfinished)**: `~/garlic/models/llama/` on Dell has Llama-3.2-3B (6.1G),
   Llama-3.2-3B-Instruct (6.1G), Llama-3.1-8B-Instruct ~14G of ~15G, Llama-3.2-1B-Instruct partial. The GGUF was
   deleted there (weights already converted). On the laptop `models/` still has everything; finish the rsync
   (`rsync -a --partial <dir>/ dell:~/garlic/models/llama/<dir>/`), verify sizes, then delete locally:
   Llama-3.1-8B-Instruct, Llama-3.2-1B-Instruct, Llama-3.2-3B-Instruct, the HF files + converted outputs of
   Llama-3.2-3B (keep nothing locally: scripts' MODEL_DIR defaults are just defaults; point `--model-dir` at Dell),
   and the converted-only dirs models/llama-3.2-1b + models/llama-3.1-8b (weights are in /data on the console and
   regenerable). Frees ~37 GB on the laptop.
3. Console test after reinstall: dictation (Parakeet) in the Gemma app; loading gifs; new wordmark/favicon; the
   Performance page 2-line texts; re-test API chat + tools (kernel files changed with ASR additions).


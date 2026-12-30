# Jarlic — a non-Qwen (Llama/Mistral) model path for Garlic LLM

Branch: `llama-port` · Status: **Phase 0 done (2026-12-30)** — unmodified upstream builds on Linux,
package staged on the console and weights in `/data`.

## Provenance / licence

- Fork of [leonardo-alegria/garlic-llm](https://github.com/leonardo-alegria/garlic-llm) at
  `6b7dee7` ("Garlic LLM 1.23"), GPLv3. `LICENSE`, `CREDITS.md` and copyright notices kept as-is.
- Renamed **Jarlic** (a jarred chopped garlic) — a modified version, see `NOTICE` at the repo root.
- `upstream` remote = https://github.com/leonardo-alegria/garlic-llm (read-only reference);
  `origin` = private repo https://github.com/platonic-solid/jarlic.
- `main` mirrors upstream; work happens on `llama-port` so upstream can be merged back cheaply.

## Phase 0 — build + install pipeline (done 2026-12-30)

Build host: **Dell** (asher-tower-server, `ssh dell`, Ubuntu 26.04 x86_64, i5-3450 4c, 15 GB RAM).
The console is only reachable from **asherai** (`10.10.10.3`); the Dell cannot reach it directly
(the console only ARPs its gateway) — hop files through asherai (`ssh 10.10.10.1` from the Dell).

What it took to build the unmodified repo on Linux (all of this is needed):

1. **OpenOrbis PS4 Toolchain — release, not the GitHub tree.** The repo's `bin/` dirs are empty.
   Use the v0.5.4 release asset `toolchain-llvm-18.tar.gz` (158 MB), unpacked so that
   `toolchain/OpenOrbis/PS4Toolchain/...` exists.
2. **Zig 0.14.1** (`zig-x86_64-linux-0.14.1.tar.xz`) at `toolchain/zig/zig`.
   - 0.17.1 and 0.15.2 fail: `typedef redefinition with different types ('___wchar_t' vs 'unsigned short')`
     from zig's freebsd `stdlib.h` + `__stddef_wchar_t.h` under `-fshort-wchar`.
3. **third_party/** (gitignored, not shipped):
   - `third_party/sdefl/sdefl.h` ← https://github.com/vurtun/lib (`master`)
   - `third_party/qrcodegen/qrcodegen.{h,c}` ← https://github.com/nayuki/QR-Code-generator (`master`)
4. **OpenSSL 1.1 for `PkgTool.Core`.** It dies with `No usable version of libssl was found` on
   Ubuntu 26.04 (only OpenSSL 3 installed). Do not install system-wide: unpack
   `libssl1.1_1.1.1f-1ubuntu2.24_amd64.deb` (from `security.ubuntu.com` focal pool) somewhere and
   export `LD_LIBRARY_PATH=<dir>/usr/lib/x86_64-linux-gnu` for the build.
5. `python3 build_chat.py --test` → `build/chat/IV0000-PSAI00009_00-PS4LOCALAICHAT09.pkg`
   (47.9 MB, "Garlic LLM test 9B", title `PSAI00009`, installs **beside** the real Garlic app).
   Compile + link ≈ 17 s on the Dell.

Console notes (one-off findings, measured 2026-12-30):

- `--test` is an app-only package: no weights inside. At start the app looks in
  `/app0/models/<file>` (its own package) and then falls back to the `/data/<file>` path named by
  `chat/assets_9b/model.idx` → `/data/qwen3.5-9b-q4s.bin` and `/data/qwen3.5-9b-mtp.bin`.
- HF repo `garlic-llm/garlic-llm-ps4` ships **only .pkg files** (no loose weights). The weights were
  extracted from `Garlic-LLM-9B-1.23.pkg` with `PkgTool.Core pkg_extract` (`uroot/models/*.bin`).
- GoldHEN FTP's `SIZE` (and curl's `Content-Length` from it) truncates sizes to 32 bits:
   4,641,752,088 shows as 346,784,792. `LIST` shows the real size; verify with a `REST` tail.
- Staged on console `/data`: `qwen3.5-9b-q4s.bin` (4,641,752,088 B), `qwen3.5-9b-mtp.bin`
  (212,420,608 B); `/data/pkg/Garlic-LLM-test.pkg` (47,906,816 B).
- Install: PS4 → Settings → Debug Settings → Game → Package Installer → `Garlic-LLM-test.pkg` →
  launch **Garlic LLM test 9B** from the home screen.
  (A 12 GB `Garlic-LLM-9B-27B-1.23.pkg` is also staged in `/data/pkg` — left untouched.)

## What the code actually looks like (corrections to the original outline)

- **Shaders are compile-time specialised per model**, not a generic library: `qwen35.cl` has
  `HEAD_DIM 256`, `ROPE_DIM 64`; `qwen3.cl` (the older plain transformer) `HEAD_DIM 128`,
  `ROPE_DIM 128`; `attn.h` has `GQ_MAX 4` and calls `reqd_work_group_size(HEAD_DIM)`.
  Reusable: PM4 dispatch, `common.h` ops (`rmsnorm`, `matvec_q4/q4i/q3i`, `silu_mul`, `add`,
  `sample`, `embed`), and `attn.h` with `ATTN_NO_QK_NORM` — "for models without RMS norm on q and k (Llama)".
  Kernels are compiled by Zig's clang (`-target amdgcn-amdhsa -mcpu=bonaire`) → `kernels.bin`.
- **Model shapes are already data-driven** via the binary `model.idx` (`PMQ5`): rows/cols/offset/fmt per
  tensor (`engine_index.inc`, `models.c`), `e->n_layers`, `hidden`, `vocab`, `full_mask` from the index.
  What is *code*, not config: the layer graph. Qwen3.5 is a hybrid (Gated DeltaNet linear attention on
  most layers + full attention every 4th with sigmoid output gate + qk-norm + MTP head).
  ⇒ A Llama path is a new engine section (like `engine_t3.inc`), not a config refactor.
- **A plain Llama already runs on this GPU**: Chatterbox T3 (`chat/engine_t3.inc`, 457 lines;
  `shaders/t3.cl`; `t3.idx` `PT3I`) = 30 layers, 16 heads of 64, no GQA, SwiGLU, RMSNorm, RoPE.
  That is the template for `engine_llama.inc`.
- **Weight format** is not the starter script's (group-32 scale+nibble interleave, 256 B align):
  Garlic has q4i/q4s (tiles of 128 rows, fp16 scales/32, nibble ordering — `pc/q4.py`), q3 for
  gate/up (`pc/q3.py`), separate `q4row` embeddings read from disk; index written by
  `pc/export_chat.py` (`PMQ5`).
- **Models folder picker** (`models.h`) only accepts a folder whose `model.idx` equals the built-in
  one except the weights path (same shapes/formats/offsets/sizes) — Qwen3.5-9B fine-tunes only.
  A Llama model will not pass `model_check`; use `build_chat.py --test` (separate title) as dev target.
- **Chat template / tool parsing is baked into C** (`pc/api_proto.c`, `pc/api_run.inc`):
  Qwen3.5 `<|im_start|>/<|im_end|>`, `<tool_call><function=…></tool_call>`, `TOOL_CALL = IM_START + 13`.
  Llama 3.x needs a template branch (header ids 128006/128007/128009, `<|python_tag|>`, JSON tool calls).
- **Memory ceiling** ≈ 4990 MiB GPU (9B uses 4905). q4i ≈ 0.5625 B/param, q3i ≈ 0.4375.
  Llama 3.2 3B ≈ 1.8 GB q4 + 0.23 GB KV(4K, int8) → easy. Llama 3.1 8B all-q4 ≈ 4.52 GB + KV →
  does not fit; needs q3 gate/up (~4.05 GB), like the 9B does.

## Work ahead (order)

1. `pc/llama_ref.py` — numpy yardstick modelled on `pc/qwen3_ref.py` (dequant q4, greedy generate,
   compare against HF transformers). Target: **Llama 3.2 3B** (head_dim 128, GQA 24/8, tie_word_embeddings,
   rope_theta 500000).
2. `pc/convert_llama.py` — HF safetensors → q4i/q3 weights + `PMQ5` index (copy `pc/export_chat.py`
   writer + `pc/q4.py`).
3. `shaders/llama.cl` + export step: defines + `common.h` + `attn.h` (`ATTN_NO_QK_NORM`).
4. `chat/engine_llama.inc` — layer loop from `engine_t3.inc` with GQA; per-token decode first,
   batched prefill (`shaders/prefill.h`) later.
5. Tokenizer (`export_tokenizer` reads HF `tokenizer.json` BPE → `tokenizer.bin`) and Llama chat
   template/tool parsing in `api_proto.c`.
6. Host-side checks before console time: numpy ref; `pc/gcn_emu.py` can execute LLVM-compiled GCN
   kernels on the PC; host C tests build with `zig cc` (see header of `tests/engine_conv_test.c`).

## Files here (`llama_port/`)

Sketches from the original plan (kept for reference; **not wired** and not representative of Garlic's
real interfaces — see corrections above):

- `model_config.h` — config struct sketch
- `llama_forward.c` — forward-loop sketch (no PM4/OpenCL dispatch)
- `convert_llama_to_garlic.py` — converter sketch (Q4 layout is NOT Garlic's)

<p align="center">
  <img src="docs/jarlic/jarlic-llm-banner.png" alt="Jarlic LLM — Garlic LLM, unbundled. Run Llama 3.x + Qwen3.5 on the PS4's GPU. A GPLv3 fork of Garlic LLM by Leonardo Alegría, independently maintained by platonic-solid · Built with Llama" width="760" />
</p>

<p align="center">
  <strong>A fork of Garlic LLM that adds a Llama-family model path to the PS4 engine.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPLv3-0C4ED6?style=flat-square&labelColor=101726" alt="License: GPLv3" /></a>
  <img src="https://img.shields.io/badge/Platform-PS4%20%2F%20PS4%20Pro-0C4ED6?style=flat-square&labelColor=101726" alt="Platform: PS4 / PS4 Pro" />
  <img src="https://img.shields.io/badge/API-OpenAI--Compatible%20%3A8080-0C4ED6?style=flat-square&labelColor=101726" alt="OpenAI-Compatible API on port 8080" />
  <img src="https://img.shields.io/badge/Upstream-Garlic%20LLM-DFD4BA?style=flat-square&labelColor=101726" alt="Upstream: Garlic LLM" />
</p>


---

**Jarlic** is a modified fork of [Garlic LLM](https://github.com/leonardo-alegria/garlic-llm) (GPLv3).
Garlic LLM runs Qwen3.5-9B (and Ternary Bonsai 2.5 27B) on the PS4's GPU. Jarlic adds a path for
**Llama-family models** (first target: Llama 3.2 3B) on the same GPU substrate, so a non-Qwen
architecture can be converted, loaded and run on the console.

> **Upstream credit.** All of the hard PS4 bare-metal engineering — direct-memory ("Garlic")
> allocation, hand-written PM4 command buffers, the OpenCL C → GCN shader pipeline, the tokenizer/UI,
> voice, Python runner and the OpenAI-compatible API — is Garlic LLM by Leonardo Alegria (GPLv3).
> Jarlic keeps that engine intact and adds a model path beside it. See [`NOTICE`](NOTICE) and
> the original [`README.md`](UPSTREAM-README.md).

## Status (2026-12-30)

**Works on the console** (base PS4, fw 13.02, GoldHEN): Llama 3.2 3B Instruct (q4i, 1724 MiB) → loads in
18 s, 2183 of 4654 MiB GPU, 4096 context, ~53–57 tokens/s decode. Verified through the OpenAI-compatible API:
chat, system messages, multi-turn, **tool calls** (Llama 3.2 JSON form, non-stream and stream), tool-result
follow-up, and the console's own chat screen.

| Piece | State |
|---|---|
| Unmodified garlic-llm build on Linux (the build host) | works — recipe in [`llama_port/README.md`](llama_port/README.md) |
| `pc/llama_ref.py` — NumPy yardstick (llama3 RoPE scaling, GQA, tied head, q4) | matches the PS4 token-for-token on the chat-template prompt |
| `pc/convert_llama.py` — HF safetensors → q4i + **PML1** index | works (`--check` samples a few tensors (embed, layer 3's wqkv/wgu/wdown, final norm) against `quantize_q4`; for q3i gate/up it only checks the size) |
| `shaders/llama.cl` + `pc/export_kernels_llama.py` | 32 kernels (decode + `attn.h` + `prefill.h`: the prompt in batches; `head_dim` 64/128, `rope` 64/128, `MAX_SEQ 4096`, `ATTN_NO_QK_NORM`) |
| Engine: `PML1` index, llama3 RoPE table, 6-tensor layers in `step()` | works on console |
| `build_chat.py --llama` → "Jarlic Llama test" (`PSAI00010`) | works; `/data/llama-3.2-3b-q4i.bin` |
| Llama tokenizer (`tokenizer.bin`, digit rule `\p{N}{1,3}` for `eng.llama`) | prompt token-identical to HF `apply_chat_template` |
| Llama 3.x chat template (API + chat screen, `<|eot_id|>` / `<|eom_id|>` stops) | works |
| Tool calls: `{"name":…, "parameters":…}` reply → OpenAI `tool_calls`; tools JSON in the first user message | works |
| Prompt reading in batches (`engine.c prefill` with `prefill.h`: `mm_q4i_rows`/`mm_q3i_rows` (+`r8` …), `rmsnorm_rows`, `silu_mul_rows`; attention per token over the cache) | **works on console**: 3B 451-token prompt 3.30 s against 7.25 s token by token (2.2×), same replies; 8B 7.12 s (its q3i gate/up `28672x4096` tuned to `mm_q3i_r8`, answers right); `mm tune` picked `r8` for every shape (`/data/garlic_pf.txt` = `0` turns batches off) |

`perf-9b` branch: 9B speed ideas from upstream issues #62/#63 (captured in `docs/upstream-issues/`), measured on a
base PS4 (fw 13.02, full voice stack loaded):
- #63.1 + #63.2 (the plain 8-token SWAR sets start together, one wait, up to 4 sets a dispatch): prompt reading
  444 tokens cold, temp 0: 4.91 s against 1.23's 4.99 s (a small ~2 % gain; the issue's larger figure was not
  reached).
- #62.1 (the API writes the question's copy to its file once a run, at the first tip, and keeps the tips at the start
  of the work memory): a 5-step tool chain through the API takes 12.4 s against 1.23's 17.9 s (-31 %): 1.23 writes
  and reads back a 50 MiB tip file at every step, ours writes the question's copy once (1.4 s) and the steps then go
  on from the tip in memory (~1.05 s a step).
- #62.2 (load the activations ahead with `s_load_dwordx16`) was built and measured on the console, then reverted: it
  made the 8-token `w8` kernels 30-50 % slower (e.g. q4s 12416x4096 n=8: 0.843 ms against 0.579 ms; more registers,
  4 -> 3 waves a SIMD, the volatile products) and the prompt read 4.82 s against 4.73 s.

## How the Llama path differs from Qwen3.5

| Layer | |
|---|---|
| GPU substrate, allocator, PM4 dispatch | reused from Garlic LLM unchanged |
| Kernels | `shaders/llama.cl`: `common.h` + `attn.h` compiled for Llama's shape (`ATTN_NO_QK_NORM`), no Gated DeltaNet, no output gate, no MTP |
| Model index | new binary **`PML1`** (`pc/convert_llama.py`): same 192-byte header as `PMDL`, then 8 uint32 (rope_dim, rope_kind, flags, factor, low, high, orig_max), then 36-byte records: `embed, final_norm`, then per layer `attn_norm, mlp_norm, wqkv, wo, wgu, wdown` (+ `lm_head` if untied) |
| RoPE | llama3 frequency scaling computed in `chat/engine.c` (`rope_inv_freq`) into the same cos/sin table |
| Weights | q4i (`pc/q4.py`: tiles of 64 rows, fp16 scales / 32) for all matrices; f32 norms |
| KV cache | fp16, `[n_kv][head_dim][max_seq]` for k and `[max_seq][n_kv][head_dim]` for v (the legacy layout) |

## The cloves (models in this tree)

| Clove | Path | State on console (base PS4, 13.02) |
|---|---|---|
| Qwen3.5-9B | upstream `PMQ5` | upstream model; this branch rebuilds its kernels (`kernels.bin`, issues #62/#63) and renames the app **Jarlic** |
| Ternary Bonsai 2.5 27B | upstream `PMT5` | upstream model and kernels; the app is renamed **Jarlic** |
| **Llama 3.2 3B Instruct** | `PML1`, `chat/assets_llama/` (`--llama`) | **works**: 18 s load, 2183 of 4654 MiB, **16384 ctx**, 53–57 tok/s; chat, template, tool calls + follow-up |
| **Llama 3.2 1B Instruct** | `PML1`, `chat/assets_llama_1b/` (`--llama=1b`, PSAI00011) | **works**: 12 s load, 801 of 4654 MiB, **32768 ctx**, ~125 tok/s; chat + template; tool calls fire (1B's arguments are sloppy) |
| **Llama 3.1 8B Instruct** | `PML1`, `chat/assets_llama_8b/` (`--llama=8b`, PSAI00012) | **works**: 50 s load, 4385 of 4654 MiB, 4096 ctx (memory-bound: fp16 KV is 128 KB/token and it uses 4446 of 4654 MiB), ~26 tok/s; chat + template + tool calls (q3i gate/up, untied head) |

Adding a clove (same shape family, head_dim 64 or 128):

```bash
python pc/convert_llama.py --model-dir=models/<hf dir> --out-dir=models/<name> \
       --name llama-x.y-Nb-q4i [--max-seq=16384] --check
python pc/export_kernels_llama.py --head-dim=128 --rope-dim=128 --max-seq=4096 --out=chat/assets_llama_x   # from models/<name>/model.idx
#   (the context: MAX_SEQ compiled into the kernels must equal the index's max_seq; --max-seq / --max-seq on
#    convert_llama.py.  The 3B ships with 16384, the 1B with 32768; fp16 KV costs 2*n_kv*head_dim*2*32 bytes a token,
#    so the 8B stays at 4096 until its cache gets smaller: int8 V or a 4-bit cache like Qwen's)
cp models/<name>/model.idx chat/assets_llama_x/model.idx; cp chat/assets_llama/tokenizer.bin chat/assets_llama_x/
python build_chat.py --llama=x                 # assets_llama_x, PSAI00011
# upload: pc pkg via FTP to /data/pkg, weights to the path the index names (/data/<name>.bin)
```

## Supported models

| Model | Path | State |
|---|---|---|
| Qwen3.5-9B, Ternary Bonsai 2.5 27B | upstream (`PMQ5` / `PMT5`) | work on console (models upstream's; the 9B's kernels are rebuilt on this branch, UI renamed Jarlic) |
| Llama 3.2 3B Instruct, 1B Instruct, 3.1 8B Instruct | `PML1` (`chat/assets_llama`, `_1b`, `_8b`) | work on console — see the cloves table above |
| other Llama-family shapes | `PML1` | planned: their own `shaders/llama.cl` defines (head_dim, rope_dim, MAX_SEQ) and converted index |

Llama tokenizers are Meta's, under the Llama Community Licences — see [`LLAMA-NOTICE.md`](LLAMA-NOTICE.md).

## Layout of Jarlic's additions

```text
docs/jarlic/            this page, logo, icons, animation
docs/brand/             generated brand assets: banners, wordmarks, logos, icons, loading GIFs/videos, light UI ideas
docs/upstream-issues/   captured upstream issues #62, #63 (9B speed ideas)
reference/upstream-forks/maple/   Fanom2813's Maple engine, reference only (GPLv3)
llama_port/             plan notes + the first sketches (model_config.h, llama_forward.c, convert_llama_to_garlic.py)
pc/llama_ref.py         NumPy reference for Llama (the GPU yardstick)
pc/convert_llama.py     HF Llama -> q4i weights + PML1 index (+ --check)
pc/export_kernels_llama.py   shaders/llama.cl -> chat/assets_llama/kernels.bin
shaders/llama.cl        Llama kernel set
chat/assets_llama/      model.idx, kernels.bin, tokenizer.bin for build_chat.py --llama
chat/engine_index.inc, chat/engine.c, chat/engine.h   PML1 parsing, llama3 RoPE, llama layer layout
build_chat.py           --llama variant ("Jarlic Llama test", PSAI00010)
```

## Build

See [`llama_port/README.md`](llama_port/README.md) for the exact Linux recipe (OpenOrbis v0.5.4
release tarball, Zig 0.14.1, `third_party/sdefl` + `qrcodegen`, OpenSSL 1.1 on `LD_LIBRARY_PATH` for
`PkgTool.Core`). Then:

```bash
python pc/convert_llama.py --check              # models/Llama-3.2-3B -> models/llama-3.2-3b/ (q4i + PML1)
python pc/export_kernels_llama.py                # shaders/llama.cl -> chat/assets_llama/kernels.bin
python build_chat.py --llama                     # build/chat/IV0000-PSAI00010_00-PS4LOCALAICHAT10.pkg
```

Weights for the console go to `/data/llama-3.2-3b-q4i.bin` (the path the PML1 index names).

The 9B's kernel set (`pc/export_kernels_9b.py` → `chat/assets_9b/kernels*.bin`) is built with **Zig 0.13.0**:
0.14.1's LLVM spills `swar_mv8_w4_r2_o5` (116 bytes of scratch, which `pc/gpu.py` refuses to export); 0.13.0
reproduces the committed `kernels.bin` byte for byte. The app itself builds with 0.14.1 (see
[`llama_port/README.md`](llama_port/README.md)).

## Tests

Host-side tests (no console needed; build lines are at the top of each file):
`tests/api_run_test.c` (the API's jobs, prompt cache and Llama template/tool calls: `test_llama_calls`),
`tests/swar_groups_test.c` (the 9B's SWAR dispatch), `tests/swar8_emu_test.py` (the 8-token SWAR kernels in
`pc/gcn_emu.py`, sets per dispatch bit-identical), plus the emulator ajar tests (`tests/q27_emu_test.py`,
`tests/tern_msad_emu_test.py`). Kernel builds: `pc/export_kernels_9b.py` (Zig 0.13.0, see Build).

## Licence

GPLv3 — see [`LICENSE`](LICENSE). Jarlic is a modified version of Garlic LLM 1.23; the original
copyright notices and credits are kept (see [`CREDITS.md`](CREDITS.md)).

# Reference: Fanom2813's "Garlic Server" fork — the Maple engine (a non-Qwen model on garlic-llm)

Copied 2026-12-30 for study only (not built here). Source:
https://github.com/Fanom2813/garlic-llm, branch `garlic-server`, commit `0dbdb782c57c2e686d8e2320cbd1dc78231a48ee`.
See upstream issue #17 and `docs/SERVER.md`.

Licence: GPLv3 (same as garlic-llm / Jarlic).

Files:
- `chat/engine_maple.inc`   — the Maple engine path (new model architecture added to garlic-llm)
- `shaders/maple.cl`        — its GCN kernels
- `pc/maple/convert_maple.py` — converter (GGUF -> its weight layout)
- `pc/maple/maple_ref.py`   — numpy reference
- `pc/maple/build_kernels.py` — kernel export
- `pc/maple/gguf_maple.py`, `check_converted.py` — helpers
- `docs/SERVER.md`           — the fork's write-up

Maple Preview: deepgrove 20B MoE ternary (~1B active); reported ~104 tok/s on a base PS4.

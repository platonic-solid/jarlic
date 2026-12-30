# Llama models and tokenizer files (Meta)

Jarlic can run Llama-family models, but **it does not distribute Meta's model weights**: the converted
weights (`/data/llama-*-q4i.bin`) are made on the user's machine from checkpoints downloaded from Meta.

The files `chat/assets_llama/tokenizer.bin`, `chat/assets_llama_1b/tokenizer.bin` and
`chat/assets_llama_8b/tokenizer.bin` are the Llama 3.x tokenizers, converted to a binary table from the
tokenizer files that ship with Meta's Llama 3.2 / 3.1 models. They remain under the **Llama 3.2 Community
License Agreement** (and the **Llama 3.1 Community License Agreement** for the 8B tokenizer),
Copyright © Meta Platforms, Inc.

- "Built with Llama."
- Llama is a trademark of Meta Platforms, Inc.
- Licenses: https://www.llama.com/llama3_2/license/ and https://www.llama.com/llama3_1/license/

Anyone redistributing packages that include these tokenizer files (or converted Llama weights) must comply
with those licences: keep this notice and the attribution above, and include Meta's licence terms.

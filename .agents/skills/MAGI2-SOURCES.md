# MAGI-2 prompt-writing skill provenance

Official model weights are available at [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2).

The prompt templates come from SandAI's MAGI-2 inference repository at
revision `09d923b506cc4d77e202c4ea82b4afcf1deaf3da`, retrieved 2026-12-22.

## Files

| File in `magi2-prompt-writing/references/` | Upstream file | Relation |
| --- | --- | --- |
| `t2v.md` | `inference/prompt_enhancement/prompts/t2v.md` | Byte-identical |
| `i2v.md` | `inference/prompt_enhancement/prompts/i2v.md` | Byte-identical |
| `example-t2v.json` | `assets/sample_enhanced_t2v.json` | Byte-identical |
| `t2v.schema.json` | `T2V_RESPONSE_SCHEMA` in `inference/prompt_enhancement/pe_schemas.py` | Same schema, written as JSON |
| `i2v.schema.json` | `I2V_RESPONSE_SCHEMA` in `inference/prompt_enhancement/pe_schemas.py` | Same schema, written as JSON |

SHA-256 of the byte-identical files:

```text
7a8dd341e81f108ce5aaa9821a542c50023d0fd1a91f37ad75a8dd4f2bc7bae2  t2v.md
54b50f653edc7d4e32b4ac00af20eb640b269d09d95b35e45699676ef24e57e1  i2v.md
55993cb36b39c4e06e44a211c9c55192ab2f3915cc351933f818cb521311b193  example-t2v.json
```

The templates keep their upstream bytes, trailing whitespace included, so that
a caption written from them here is written from the text the upstream
enhancer sends to its LLM. The repository's whitespace hooks skip them, and
`tests/diffusion/models/magi2/test_magi2_prompt_skill.py` holds the checksums.

`SKILL.md`, `scripts/check_caption.py` and `agents/openai.yaml` are written
for this repository. The upstream enhancer calls an LLM over an
OpenAI-compatible API (`MAGI2_PE_API_KEY`, `MAGI2_PE_BASE_URL`,
`MAGI2_PE_MODEL`); that client is not included, because here the agent that
reads the skill writes the caption. Rendering a JSON caption to the Markdown
the model reads is part of the pipeline
(`vllm_omni/diffusion/models/magi2/base_prompt.py`).

## License

The files above are Copyright (c) 2026 SandAI, all rights reserved. At the
pinned snapshot the upstream `LICENSE` states that the MAGI-2 license is still
being finalized and that, until it is published, no right to use, copy, modify
or distribute the source is granted except under a written agreement with
SandAI. These files are therefore not covered by this repository's Apache-2.0
license. Revisit their inclusion against the published license before this
directory is distributed outside the parties to such an agreement.

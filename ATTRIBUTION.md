# Attribution /  attribution 说明

## Paradee

This package is derived from the Paradee model lineage distributed under the Apache License 2.0. See `LICENSE.paradee`.

## Teacher and training data provenance

- Teacher voice/model used in training: `hexgrad/Kokoro-82M-v1.1-zh`, voice `zf_001`. The teacher itself is not included in this package.
- Main text corpus: 24,000 simplified Chinese Wikipedia-style sentences in `data/zh_sents.json`.
- Conversational supplement: 9,995 filtered Tatoeba Mandarin sentences, normalized to simplified Chinese. The final text-side model used this supplement; a 1,200-sentence question/exclamation/request subset also appeared at low frequency in final decoder adaptation.

## Tatoeba license

Tatoeba source sentences used for the supplement are licensed **CC BY 2.0 FR**. The required per-sentence attribution metadata is in `zh_tatoeba_attribution_v3.jsonl`, including sentence id, author, source URL, original text, normalized text, license, and attribution string.

Attribution summary: "Tatoeba sentence authors" via https://tatoeba.org/, license CC BY 2.0 FR: https://creativecommons.org/licenses/by/2.0/fr/

## Evaluation assets

Evaluation prompts in `data/zh_final_fresh_test.json`, `data/zh_independent_test.json`, `data/zh_independent_test_extended.json`, and `data/zh_boundary_test.json` are local evaluation assets created for this project. They are not required for inference.

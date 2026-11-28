---
name: domain-corpus-finetuning
description: Use when training or fine-tuning an LLM on a corpus of docs.
version: 1
author: Hermes
license: MIT
metadata:
  hermes:
    tags: [training, finetuning, lora, qlora, augmentoolkit, data, mlops]
    related_skills: [local-llm-model-fit, running-llama-cpp-benchmarks, ocr-and-documents]
---

# Domain-corpus fine-tuning / training

## When to Use

The user wants a model trained on their own corpus (manuals, documents, notes) and
asks "what would it take". Answer with a tiered plan with concrete hours/days numbers,
then offer to run it — the user prefers DOING over instructions.

## Tiers (offer in this order)

1. **LoRA/QLoRA** on a small modern base (<=4B) over the corpus: hours on the
   training GPU. At corpus scales of a few M tokens this is 90% of the value —
   the model answers the corpus's content in its own words.
2. **Continued pretrain** of a 0.6–4B base on the raw corpus (+ generated Q&A):
   days. Bends actual knowledge when the corpus is 10B+ tokens.
3. **From scratch** (<=300M, nanoGPT/Lit-GPT class): weekend setup + multi-day
   run. For fun, not utility.

Compute estimate: FLOPs ~= 6 x params x tokens; assume ~30–40% MFU on Ampere+
GPUs. Quote wall-time on the actual card, not theoretical.

## Fleet split (hard)

- **Training box = the Ampere+ GPU box** (fleet: juno, Ada L40S) — the only one
  where the modern stack (bf16, Triton, FlashAttention) works; Volta/V100-class
  boxes have no bf16 and a dead Triton backend, so they are fallback-only.
- **Serving stays on the usual serving box** — merge adapter -> convert to GGUF
  -> serve through the existing stack.
- Data-gen synergy: a live serving model on the serving box can generate the
  synthetic Q&A pairs overnight (Augmentoolkit and friends point at any
  OpenAI-compatible endpoint).

## Data recipe

- Check HuggingFace for an existing scraped corpus/instruct dataset for the
  niche BEFORE scraping PDFs — popular niches (e.g. US Army field manuals) are
  already packaged with public pipelines (Augmentoolkit worked examples included;
  the verified dataset/model/config paths for the army-manuals + first-aid niche
  are in `references/army-field-manual-corpus.md`).
- Government docs (US Gov works) are public domain and legally clean; charity/
  NGO guidelines (Red Cross etc.) are copyrighted — fine for a personal model,
  flag it.
- Mix: majority raw corpus (teaches facts) + generated Q&A pairs (teach answer
  style) + a dash of general chat data so it doesn't forget how to talk.
  Sub-corpora the user cares most about get upweighted or they get shouted down.
- Small base learns a small corpus FASTER than a big base — facts land in a
  LoRA at this scale; don't reach for the biggest model.
- If the domain is procedure-grade (medical/safety), keep the raw corpus as a
  RAG fallback for citation-grade answers — fluency on what it saw is not
  the same as accuracy at the edges.

## Pipeline steps

1. Collect PDFs -> extract text (ocr-and-documents/pdf skills).
2. Augmentoolkit (or equivalent): chunk -> synthetic Q&A -> instruct dataset.
3. QLoRA/LoRA via unsloth/axolotl on the Ampere+ box, standard lr, ~3 epochs.
4. Merge -> GGUF quant -> serve on the serving box.
5. Validate against golden Q&A pairs from the most-cared-about subsections
   BEFORE declaring done.

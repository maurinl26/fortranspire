# LLM endpoints

`fortranspire` calls any **OpenAI-compatible chat endpoint** — it never
talks to a hyperscaler. The choice of endpoint is governed by your
sovereignty requirements.

## What "sovereignty" means here

The term is used in the regulatory sense, not as a marketing label. The
relevant European frameworks the choice of LLM endpoint interacts with:

- **GDPR — Regulation (EU) 2016/679** ([eur-lex.europa.eu/eli/reg/2016/679](https://eur-lex.europa.eu/eli/reg/2016/679/oj))
  — data processed by the LLM (including the source code of the
  kernel being ported) is personal data when it identifies a natural
  person, and falls under the controller / processor / cross-border
  transfer rules of articles 28 and 44–49.
- **EU AI Act — Regulation (EU) 2024/1689** ([eur-lex.europa.eu/eli/reg/2024/1689](https://eur-lex.europa.eu/eli/reg/2024/1689/oj))
  — defines transparency, traceability, and conformity-assessment
  obligations for general-purpose AI systems made available in the
  EU, including third-party LLM API consumption.
- **NIS2 Directive — Directive (EU) 2022/2555** ([eur-lex.europa.eu/eli/dir/2022/2555](https://eur-lex.europa.eu/eli/dir/2022/2555/oj))
  — extends cybersecurity-incident-reporting obligations to research
  computing, scientific software, and digital infrastructure
  operators.

A *sovereign* endpoint, in this document, means an LLM API whose
processing location, contractual data-processor status, and audit
trail demonstrably satisfy those three frameworks for an EU operator
(public-sector R&D site, EU industrial R&D centre, EuroHPC user).
Mistral La Plateforme and on-prem self-hosted endpoints meet that bar
out of the box; US-hosted hyperscaler endpoints typically do not
without supplementary contractual measures (Standard Contractual
Clauses + Transfer Impact Assessment per GDPR art. 46).

## A — Mistral La Plateforme (EU-hosted, operated by Mistral AI)

```bash
MISTRAL_ENDPOINT="https://api.mistral.ai/v1"
MISTRAL_API_KEY="<key-from-console.mistral.ai>"
MISTRAL_MODEL="mistral-large-latest"   # or codestral-latest, mistral-nemo, …
```

Create the key at <https://console.mistral.ai/> under *API Keys*. Billing
is per-token and the infrastructure stays in Europe.

## B — Self-hosted (full sovereignty)

For an internal cluster (Pangea, GENCI, a private datacenter), expose any
Mistral model via [vLLM](https://github.com/vllm-project/vllm),
[TGI](https://github.com/huggingface/text-generation-inference) or
[Ollama](https://ollama.com/) — all three serve an OpenAI-compatible API.

```bash
# vLLM example
MISTRAL_ENDPOINT="http://vllm-host:8000/v1"
MISTRAL_API_KEY="any-non-empty-string"
MISTRAL_MODEL="mistralai/Mistral-Large-Instruct-2411"
```

The agent does not care which model serves the endpoint as long as it
accepts the OpenAI `/chat/completions` schema and returns deterministic
output at `temperature=0`. Minimum self-host footprint, verified
against current vendor specs (FP8/NVFP4, excludes KV cache — see the
README's on-premise section for the client-facing framing):

| Model | Weights (FP8) | Minimum hardware |
| --- | --- | --- |
| Codestral 22B | ~22 GB | 1 GPU ≥24 GB (L4/A10/RTX 4090) |
| Mistral Large 2 (123B) | ~123–137 GB | 1× H200 141 GB, or 2× H100 80 GB |
| Mistral Large 3 (675B MoE) | multi-GPU | 2× H200-class node |
| Mistral Large 4 (1T MoE) | **1.06 TB** (610 GB NVFP4) | **8× H200/B200 node**, `--tensor-parallel-size 8`. No official vLLM release build has Large 4 support yet (as of its Oct 2026 weight release) — the vendor-published recipe uses the dedicated `vllm/vllm-openai:mistral-large-4` image, not a stable tag. |

In practice: self-hosting Codestral is a reasonable ask on a single
spare GPU. Self-hosting Mistral Large 3/4 is only realistic for a
client already operating a multi-GPU node at that scale — for everyone
else, option A (the hosted API) is the default, not a fallback.

## C — Other compatible backends

- **EU OpenAI-compatible gateways on OpenStack tenants** — any
  OpenAI-compatible endpoint hosted on an EU sovereign OpenStack
  infrastructure accepts the same configuration as Mistral La Plateforme.
- **OpenAI / Azure OpenAI** — works but defeats the sovereignty story and
  is therefore not the default. If you must, set `MISTRAL_ENDPOINT` to the
  appropriate URL and pick a chat-completions model.
- **Ollama** for laptop dev — convenient for iterating on prompts without
  network round-trips, but model quality at small parameter counts is too
  low for production pipelines.

## Quality vs. cost tradeoff

The pipeline issues four calls per kernel. Mistral-Large produces the most
reliable extractor and OpenACC outputs in our internal benchmarks; Codestral
and Mistral-Nemo are cheaper and adequate on simple kernels but more often
require a manual fix-up step on monolithic codes with deep `COMMON` /
`SAVE` patterns.

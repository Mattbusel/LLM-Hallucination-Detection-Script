# LLM Hallucination Detector: The model already told you which words it guessed.

English | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | [한국어](README.ko.md)

[![crates.io](https://img.shields.io/crates/v/llm-token-visualizer.svg)](https://crates.io/crates/llm-token-visualizer)

**Hallucinations leave fingerprints. *The model writes them down.*** The usual way to catch a hallucination is to pay for more model calls. But every model already reports how sure it was about every token, and most apps never ask. This tool reads those logprobs, highlights the words to double-check and shows what the model almost said instead. No second LLM call: 9.0 ms for a 4,000-token answer.

| **9.0 ms** | **0** | **275** | **19★ · 4 forks** |
|---|---|---|---|
| [to check a 4,000-token answer](https://github.com/Mattbusel/LLM-Hallucination-Detection-Script) | [extra model calls, unlike LLM-as-judge or resampling](https://github.com/Mattbusel/LLM-Hallucination-Detection-Script) | [crates.io downloads](https://crates.io/crates/llm-token-visualizer) | [on GitHub](https://github.com/Mattbusel/LLM-Hallucination-Detection-Script/stargazers) |

```sh
cargo install --locked llm-token-visualizer
```

[Try it in the browser](try/) · [Windows .exe](https://gitlab.com/mattbusel/LLM-Hallucination-Detection-Script/-/releases/permalink/latest/downloads/llm-token-visualizer-windows-x86_64.exe) · terminal, HTML, Markdown or JSON

**Already done.**

- **It flagged the invented names in a real Llama 3.1 answer.** Aelbert and Dordrecht lit up in the heatmap, the words the model was guessing.
- **No judge model. No resampling.** RAGAS asks an LLM to check each claim; SelfCheckGPT samples again. This reads what is already there, in 9 ms.
- **It shows what the model almost said.** The runner-up tokens appear beside every flagged word.
- **Hallucinations can fail a build.** `--fail-on-flag` turns low confidence into a CI failure.

**Where this goes.**

- **Every answer annotated.** Built so readers see which words to trust before they act on them.
- **Confidence-aware pipelines.** Where this goes: low-confidence spans routed to retrieval or review automatically.

> **Tensorust Spend Router:** A grounding check on every answer against the context you supplied, alongside per-prompt model selection that cuts spend. [See the Spend Router](https://router.tensorust.com)

Project site: https://mattbusel.github.io/LLM-Hallucination-Detection-Script/

## Quick look

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.png">
  <img alt="A real Llama 3.1 answer as a confidence heatmap, with Aelbert and Dordrecht flagged." src="docs/assets/hero-light.png" width="100%">
</picture>

## Install

```sh
cargo install --locked llm-token-visualizer
```

No Rust? [Download for Windows (.exe)](https://gitlab.com/mattbusel/LLM-Hallucination-Detection-Script/-/releases/permalink/latest/downloads/llm-token-visualizer-windows-x86_64.exe).

## Use

```sh
llm-token-visualizer --logprobs-file answer.json --threshold 0.6
```

[Reference](docs/REFERENCE.md) · [docs.rs](https://docs.rs/llm-token-visualizer) · [Site](https://hallucination-highlighter.vercel.app/) · [Releases](https://gitlab.com/mattbusel/LLM-Hallucination-Detection-Script/-/releases)

License: MIT, see [LICENSE](LICENSE).

More: [docs/DETAILS.md](docs/DETAILS.md)
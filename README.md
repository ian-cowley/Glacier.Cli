![Glacier.Cli Banner](assets/banner.jpg)

# Glacier.Cli (`glacier`)

[![NuGet CI](https://github.com/ian-cowley/Glacier.Cli/actions/workflows/publish-nuget.yml/badge.svg)](https://github.com/ian-cowley/Glacier.Cli/actions/workflows/publish-nuget.yml)
[![NuGet Version](https://img.shields.io/nuget/v/Glacier.Cli.svg)](https://www.nuget.org/packages/Glacier.Cli/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-06b6d4.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Cli` packages the Glacier AI, serving, fine-tuning, and retrieval stack into a single `glacier` command-line tool for `.NET 10+`. From one terminal binary, you can pull GGUF models from HuggingFace, chat interactively, start an OpenAI/Ollama server, run GraphRAG queries over local docs, fine-tune LoRA adapters, and audit repositories for secrets.

Command dispatch uses a static `switch` without reflection or dynamic plugin scanning (`IsAotCompatible=true`, `EnableTrimAnalyzer=true`), wiring directly into `Glacier.Inference`, `Glacier.Serve`, `Glacier.Tune`, `Glacier.Rag`, `Glacier.Agent`, and `Glacier.MemEx`. GPU execution routes to NVIDIA CUDA, DirectML, Vulkan/HIP, or AMD XDNA 2 NPU sidecars (`--npu` / `auto-npu`) with automatic AVX-512 / AVX2 / NEON fallback.

![Glacier.Cli Overview](assets/overview.jpg)

## Quick Start

Install as a `.NET 10` global tool (or use `install.ps1` / `install.sh` for standalone binaries):

```bash
dotnet tool install -g Glacier.Cli
```

```powershell
# Windows standalone installer
irm https://raw.githubusercontent.com/ian-cowley/Glacier.Cli/main/install.ps1 | iex
```

Run common workflows from the command line:

```bash
# 1. Pull a GGUF model and run single-prompt or REPL inference
glacier pull lmstudio-community/Meta-Llama-3.1-8B-Instruct-GGUF
glacier run model.gguf "Explain KV caching concisely" --kv-precision auto

# 2. Serve OpenAI (/v1/chat/completions) and Ollama (/api/chat) APIs locally
glacier serve model.gguf --host 127.0.0.1 --port 11434 --blocks 1024 --batch-size 16

# 2a. Serve 30B MoE on 12 GB VRAM with STRIXE2 2.25 bpw cold-expert pack + TQ3 KV + MoDES
# Prebuilt pack: https://huggingface.co/spuriousbugfix/Qwen3-Coder-30B-A3B-Glacier-STRIXE2-Cold
glacier serve Qwen3-Coder-30B-A3B-Q4_K_M.gguf --strixe2-dir ./Qwen3-Coder-30B-A3B-Glacier-STRIXE2-Cold --kv-precision tq3 --modes-top-p 0.85 --port 11434

# 2b. Standalone neural TTS/STT media serving (Qwen3-TTS-12Hz-1.7B, Kokoro-82M, KittenTTS, Whisper)
glacier serve --tts-model models/qwen3-tts-1.7b-base --tts-reference-wav narrator.wav --tts-device cuda --port 11435

# 3. Query local docs with GraphRAG, or run an autonomous agent
glacier rag --docs ./knowledge --model model.gguf --query "How are locks managed?"
glacier agent --model model.gguf "Inspect available GPU accelerators"

# 4. Fine-tune a LoRA adapter, merge to GGUF, and audit security hygiene
glacier tune base.gguf --data train.jsonl --epochs 3 --rank 16 --out adapter.bin
glacier merge base.gguf adapter.bin merged-model.gguf
glacier security-check .
```

## Capabilities & Highlights

| Command Group | Subcommands | Key Features |
| :--- | :--- | :--- |
| **Inference & Serving** | `run`, `serve`, `pull`, `bench` | Streaming GGUF chat (`q8_0`/`auto` KV cache), continuous batching, `SleepMemoryService` & PeerBounce, standalone TTS/STT serving (`--tts-model`, `--tts-reference-wav`, `--tts-device <auto|cuda|hip|rocm|metal|cpu>`, `--stt-model`), `Range` downloader |
| **Fine-Tuning** | `tune`, `merge`, `audit-adapter` | In-process ChatML LoRA training, `Q8_0` GGUF weight fusion (`0x41524F4C`), adapter header/EOF/norm validation |
| **RAG & Agents** | `rag`, `agent`, `bounce` | Hybrid dense + CSR GraphRAG, `MemExEngine` episodic memory, `ConsultArchitectTool`, `--clavier-model`, OS-sandboxed critic proxy |
| **Diagnostics & Hygiene** | `devices`, `config`, `inspect`, `security-check`, `verify-ecosystem` | GPU/SIMD probing, GGUF tensor bounds/NaN audits, Native AOT secret scanning, MSBuild package hygiene |

## Go Deeper

- [Getting Started Tutorial](docs/tutorials/01_getting_started.md) — Install `glacier`, probe hardware, and serve your first model
- [Command Reference Manual](docs/manual.md) — Exact flags and defaults for all 15 `glacier` subcommands
- [Architecture](docs/architecture.md) — Command dispatch, Native AOT wiring, and dual Project/NuGet resolution
- [Benchmarks](docs/benchmarks.md) — Measured CLI subcommand timings and underlying subsystem throughput
- [Changelog](CHANGELOG.md) — Release history (`v1.5.0` – `v1.6.10`)

## Part of the Glacier Ecosystem

`Glacier.Cli` is the terminal entry point for the **[Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem)**, unifying its libraries behind one CLI:

- [Glacier.Inference](https://github.com/ian-cowley/Glacier.Inference) — GGUF, MoE, and PagedAttention inference runtime
- [Glacier.Serve](https://github.com/ian-cowley/Glacier.Serve) — Continuous-batching OpenAI/Ollama HTTP server & PeerBounce
- [Glacier.Rag](https://github.com/ian-cowley/Glacier.Rag) — In-process dense + CSR GraphRAG engine
- [Glacier.Agent](https://github.com/ian-cowley/Glacier.Agent) — Autonomous tool loops, MCP transport, and OS sandboxing
- [Glacier.Tune](https://github.com/ian-cowley/Glacier.Tune) — In-process LoRA fine-tuning and GGUF weight merging

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · Developed with Antigravity (Google DeepMind) and Claude · [MIT License](LICENSE)

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)

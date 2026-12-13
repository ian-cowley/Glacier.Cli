# Tutorial 01: Getting Started with Glacier.Cli

Install the `glacier` global CLI tool on `.NET 10` and inspect hardware capabilities, download a GGUF model, run local inference, and audit a workspace for exposed secrets.

## What You Build

You install `glacier`, verify local CPU SIMD and GPU accelerators, run a single prompt against a GGUF model, and start a local OpenAI/Ollama HTTP server.

## Step 1: Install the CLI

Install the published `.NET 10` global tool, or run directly from source inside a repository checkout:

```bash
dotnet tool install -g Glacier.Cli
```

Or build from source:

```bash
dotnet run --project src/Glacier.Cli/Glacier.Cli.csproj -c Release -- --help
```

## Step 2: Check Hardware and Security Hygiene

Run `devices` to inspect available CUDA, DirectML, Vulkan, NPU, and AVX-512/AVX2 paths, then scan a directory for accidental credentials:

```bash
glacier devices
glacier security-check .
```

## Step 3: Pull and Run a Local GGUF Model

Download a quantized GGUF model (set `HF_TOKEN` if pulling gated repositories), inspect its tensor layout, and send a test prompt:

```bash
glacier pull lmstudio-community/Meta-Llama-3.1-8B-Instruct-GGUF --out ./models
glacier inspect ./models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf --audit
glacier run ./models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf "Summarize what PagedAttention changes." --kv-precision auto
```

## Step 4: Serve OpenAI and Ollama Endpoints

Start the continuous-batching server on localhost:

```bash
glacier serve ./models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf --host 127.0.0.1 --port 11434 --blocks 1024 --batch-size 16
```

Once listening, OpenAI clients can call `POST http://127.0.0.1:11434/v1/chat/completions` and Ollama clients can call `POST http://127.0.0.1:11434/api/chat`.

## Next Steps

- Read the [Command Reference Manual](../manual.md) for all 15 subcommands (`tune`, `merge`, `rag`, `agent`, `bounce`, `bench`, `audit-adapter`, `verify-ecosystem`).
- Read [Architecture](../architecture.md) to see how `Glacier.Cli` wires `Glacier.Inference`, `Glacier.Serve`, `Glacier.Rag`, and `Glacier.Agent` under Native AOT.

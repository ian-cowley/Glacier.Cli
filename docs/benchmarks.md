# Glacier.Cli Empirical Benchmarks

All measurements below come from physical Release x64 runs (`.NET 10.0.16`) on an AMD Ryzen AI 9 HX 370 (12 cores / 24 threads, Zen 5 AVX-512, 31 GB RAM, Windows 11) with NVIDIA GeForce RTX 4060 Laptop GPU and AMD Radeon 890M Graphics.

## Reference Workstation & Build

```powershell
dotnet build src/Glacier.Cli/Glacier.Cli.csproj -c Release
```

## Subcommand Process Startup & Execution

Measured cold/warm process invocations of the compiled `glacier.exe` binary via PowerShell `Measure-Command`:

| Subcommand | Scope | Wall-Clock Time | Notes |
| :--- | :--- | ---: | :--- |
| `glacier --help` | Static switch dispatch + usage output | `60.6 ms` | Zero-reflection command switch |
| `glacier security-check Glacier.Clavier` | Native AOT secret/credential scan (`Glacier.Clavier` tree) | `152.7 ms` | Exit `0`, standalone C# scanner |
| `glacier verify-ecosystem . --standalone-only --root .` | MSBuild cross-repo reference & package hygiene audit | `295.4 ms` | Scans workspace `.csproj` files |
| `glacier devices` | Full CUDA, DirectML, Vulkan, NPU & CPU SIMD probe | `472.8 ms` | Enumerates physical GPUs and SIMD ISAs |

## Underlying Subsystem Throughput

`Glacier.Cli` dispatches directly into compiled Glacier libraries without IPC or Python bridges:

- **Inference (`glacier bench` / `glacier run`):** Powered by `Glacier.Inference` (`PagedAttentionKernel` at `116.94 us/step` on 1,024-ctx GQA AVX-512; `55.51–60.54 tok/s` `Qwen3-4B` decode on RTX 4060).
- **Serving (`glacier serve`):** Powered by `Glacier.Serve` (`HttpSimdParser.TryParseRequestLine` at `15.1 ns/op`, `RadixTreeRouter.TryMatch` at `143.5 ns/op`).
- **GraphRAG (`glacier rag`):** Powered by `Glacier.Rag` (`59.27 us` retrieval over 2,000 docs, `9,618 docs/s` indexing).
- **Agent Loop (`glacier agent`):** Powered by `Glacier.Agent` (`SimdRadixTrieTokenizer.Encode` at `276M tokens/s`) and `Glacier.MemEx` (`0.413 ms/query` over 120 traces).

## Reproduce Locally

```powershell
# Measure local GGUF prefill and decode throughput
glacier bench path/to/model.gguf --tokens 25 --ctx 2048 --kv-precision auto

# Measure Native AOT security scan on any repository
glacier security-check .
```

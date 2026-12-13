# Glacier.Cli Architecture (`v1.6.7`)

`Glacier.Cli` compiles the Glacier C# AI library stack into a single trimmed, Native AOT-compatible global tool binary (`glacier`).

---

## Command Dispatch & Library Integration

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'background': '#0f1014',
  'primaryColor': '#181a20',
  'primaryTextColor': '#e5e7eb',
  'primaryBorderColor': '#06b6d4',
  'lineColor': '#8b93a3',
  'secondaryColor': '#131419',
  'tertiaryColor': '#1e2028',
  'fontFamily': 'Inter, Segoe UI, sans-serif'
}}}%%
flowchart TB
    Entry["Program.Main -> command switch"] --> Run["run / bench / devices / inspect / config (Glacier.Inference 1.12.0)"]
    Entry --> Tune["tune / merge / audit-adapter (Glacier.Tune 1.7.3)"]
    Entry --> Serve["serve / bounce (Glacier.Serve 1.9.5 + MemEx + Agent Sandbox)"]
    Entry --> Rag["rag (Glacier.Rag 1.4.6 + Vector + Graph)"]
    Entry --> Agent["agent (Glacier.Agent 1.7.1 + Clavier + MemEx 1.3.1)"]
    Entry --> Audit["security-check / verify-ecosystem (Standalone C# Auditors)"]
    Entry --> Pull["pull (HTTP Range Client + GGUF Magic Guard)"]
```

---

## Design Characteristics

- **Direct Dispatch (`Program.cs`):** Parses subcommands via a static `switch` expression without reflection or dynamic plugin scanning, preserving fast startup and trim cleanliness (`IsAotCompatible=true`, `EnableTrimAnalyzer=true`).
- **KV-Cache Quantization & Continuous Batching (`Glacier.Inference 1.12.0` / `Glacier.Serve 1.9.5`):** `RunCommandHandler`, `ServeCommandHandler`, and `DiagnosticsCommandHandlers.RunBenchAsync` parse `--kv-precision` (`auto`, `fp32`, `fp16`, `fp8`, `q8_0`, `q4_0`) via `CliOptionHelpers.ParseKvPrecision` and wire `KvCachePrecision` into `InferenceSession` and `ContinuousBatchEngine`. `ServeCommandHandler` pairs PagedAttention serving with `SleepMemoryService` (`/api/sleep/*`, `/v1/sleep/*`) and optional `PeerBounceService`.
- **Episodic Memory & Agent Escalation (`Glacier.MemEx 1.3.1` / `Glacier.Agent 1.7.1`):** `AgentCommandHandler` attaches `MemExEngine` (using NPU semantic embeddings when an NPU sidecar is active or `FastHashEmbeddingModel` 384d locally) and optional `ClavierSession` conformal routing to `AgentExecutionEngine`, alongside `Glacier.MemEx.Gateway` transparent memory/idle-sleep proxying and `Glacier.Agent`'s `ConsultArchitectTool` (`consult_architect`) escalation primitive.
- **Dual Project/NuGet Graph & Version Floors:** References local sibling Glacier repositories via `ProjectReference` during monorepo development while falling back to pinned `PackageReference` versions in `Directory.Packages.props` when `UseLocalProjectReferences=false`. Both `glacier verify-ecosystem` and `M5bCliWiringTests.PackageAlignment_ResolvesExpectedVersions` enforce package hygiene and minimum version floors (`Glacier.Agent >= 1.7.1`, `Glacier.Inference >= 1.12.0`, `Glacier.MemEx >= 1.3.1`, `Glacier.Serve >= 1.9.5`).
- **Zero-Secret Hygiene & Adapter Verification:** Bundles standalone C# auditors (`SecurityCheckCommandHandler`, `AdapterAuditCommandHandler`, `VerifyEcosystemCommandHandler`) so releases and checkpoints validate without external Python runtimes.

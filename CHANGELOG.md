# Changelog

All notable changes to `Glacier.Cli` are documented here.

## v1.6.10 (2026-12-10)

- **Dependency Alignment:** Aligned `Glacier.Agent` (`1.9.0`) and `Glacier.Serve` (`1.9.9`) dependencies.

## v1.6.9 (2026-12-09)

- **Dependency Alignment:** Aligned `Glacier.Inference` (`1.13.1`), `Glacier.Rag` (`1.5.1`), `Glacier.MemEx` (`1.6.1`), `Glacier.Tune` (`1.8.1`), and `Glacier.Serve` (`1.9.8`) dependencies.

## v1.6.7

- **Dependency Alignment:** Aligned `Glacier.Agent` (`1.7.1`), `Glacier.Inference` (`1.12.0`), `Glacier.MemEx` (`1.3.1`), `Glacier.Rag` (`1.4.6`), `Glacier.Serve` (`1.9.5`), and `Glacier.Tune` (`1.7.3`) dependencies; updated `M5bCliWiringTests` version floor assertions.

## v1.6.6

- **Dependency Alignment:** Updated `Glacier.Agent` (`1.7.0`), `Glacier.Serve` (`1.9.4`), `Glacier.Tensor` (`1.2.0`), and `Glacier.Tune` (`1.7.2`).

## v1.6.5

- **Dependency Alignment:** Updated `Glacier.Agent` (`1.6.0`), `Glacier.Clavier` (`1.2.2`), `Glacier.Gpu` (`1.3.0`), `Glacier.Graph` (`1.3.0`), `Glacier.Inference` (`1.11.0`), `Glacier.MemEx` (`1.3.0`), `Glacier.Polaris` (`1.2.7`), `Glacier.Rag` (`1.4.5`), `Glacier.Serve` (`1.9.3`), `Glacier.Tensor` (`1.1.4`), `Glacier.Tune` (`1.7.1`), and `Glacier.Vector` (`1.4.0`).

## v1.6.3

- Added MSBuild indirect guard property support, optional `USE_LOCAL_*` defines, and `--standalone-only` filtering to `glacier verify-ecosystem`.

## v1.5.0

- Added native AOT `glacier security-check` CLI handler (`SecurityCheckCommandHandler`) scanning `.github` workflows, UTF-16 streams, connection strings, and credential patterns.
- Aligned all Tier 0–3 Glacier dependencies (`Glacier.Serve 1.9.0`, `Glacier.Tune 1.7.0`, `Glacier.Agent 1.5.3`, `Glacier.MemEx 1.2.3`, `Glacier.Inference 1.10.1`, `Glacier.Rag 1.4.3`, `Glacier.Clavier 1.2.1`).
- Hardened `glacier pull` (`HF_TOKEN` auth, `.part` HTTP `Range` resume, GGUF magic verification), reused `InferenceSession` in `glacier rag` REPL, and added `--host` binding to `glacier serve`.

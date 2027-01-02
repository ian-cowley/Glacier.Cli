# Changelog

All notable changes to `Glacier.Cli` are documented here.

## v1.6.35 (2027-01-01)

- Aligned `Glacier.Media 1.14.0` and `Glacier.Serve 1.19.5` (`PR #82`): zero-wired-leak M6 `ImgEncMs` cache (`38.0x`), runtime `.safetensors` LoRA hot-swap, multi-chunk long-clip generation + stereo crossfade, and P0 half-GEMM/cross-attention overflow fixes.

## v1.6.34 (2026-12-31)

- Aligned `Glacier.Inference 1.19.7`, `Glacier.Media 1.13.0`, and `Glacier.Serve 1.19.4` (`PR #80`): Moonshot 2A+2B LTX-2 speedups across RTX 3060, Apple M6 Metal 4 MPP, and Radeon 890M HIP.

## v1.6.33 (2026-12-30)

- Aligned `Glacier.Media 1.12.0` and `Glacier.Serve 1.19.3` (`PR #78`): native HD `1024x640` LTX-2 `2x` spatial latent upscaler + overlapping temporal VAE tiling, opt-in FBCache & SageAttention2++, Apple M6 real-weight 19B.

## v1.6.32 (2026-12-30)

- Aligned `Glacier.Inference 1.19.6`, `Glacier.Media 1.11.0`, and `Glacier.Serve 1.19.2` (`PR #76`): `3.64x` LTX-2 E2E speedup, Implicit-GEMM Conv3D, 5-arch HIP COV5, hybrid DiT VRAM residency, Metal 4 NoCopy UMA + FA2.

## v1.6.31 (2026-12-30)

- Aligned `Glacier.Inference 1.19.5`, `Glacier.Media 1.10.0`, and `Glacier.Serve 1.19.1` (`PR #74`): 2-slot CUDA Graphs, triple-overlap DMA, GPU-resident VAE/Gemma 3, Metal 4 async batch + FP16 `64x64` `simdgroup_matrix`.

## v1.6.30 (2026-12-30)

- Mapped `--media-device metal` to `MediaDevicePreference.Metal`; aligned `Glacier.Inference 1.19.4`, `Glacier.Media 1.9.0`, and `Glacier.Serve 1.19.0` (`PR #72`).

## v1.6.29 (2026-12-30)

- Added `q4_k`/`q4k` to `--video-quant` (now default) with auto-discovery of `.ltx2q4k`/`.gemma3q4k` slab caches; aligned `Glacier.Inference 1.19.3`, `Glacier.Media 1.8.0`, and `Glacier.Serve 1.18.0` (`PR #70`).

## v1.6.28 (2026-12-30)

- Exposed native FLUX image (`--image-model`, `--image-vae`, `--image-clip`, `--image-t5`) and LTX-2/Wan video (`--video-model`, `--video-vae`, `--video-t5`, `--video-lora`, `--video-quant`, `--media-device`) serving flags in `glacier serve`; wired Pillars 23–26 (`PR #66`, `PR #68`); aligned `Glacier.Media 1.5.0` and `Glacier.Serve 1.17.0`.

## v1.6.27 (2026-12-27)

- **NVIDIA CUDA Propagation Wave CLI Flags & Runtime Alignment:** Exposed `--modes-top-p <0..1>` (normalized within-Top-K MoDES expert skipping), `--moe-spec-budget <N>` (opt-in MoE-Spec verify-only distinct expert budget), and `--mtp-shortlist-rows <N>` (FR-Spec frequency-ranked draft vocabulary shortlist) in `glacier serve`; documented the prebuilt HuggingFace `Qwen3-Coder-30B-A3B-Glacier-STRIXE2-Cold` pack in `README.md`; aligned `Glacier.Inference 1.18.3` (Paged Single-Token Zero-Sync Decode CUDA Graphs for dense & full-GPU MoE such as `gpt-oss-20b-MXFP4`, zero-barrier warp-register & projection-debiased 3-bit `TQ3` single-CTA + Stream-K decode, embedded `frspec.gemma4_top32k.bin`) and `Glacier.Serve 1.15.2` (per-slot `UploadBlockTable` dirty-tracking cache + `/health`/`/metrics` telemetry).

## v1.6.26 (2026-12-26)

- **Live `STRIXE2 + FlatQuant` & `P-EAGLE` CUDA Fixes:** Aligned `Glacier.Inference 1.18.2` (auto-loading per-layer `flatquant_factors.safetensors` + fail-fast guard in `--strixe2-dir`, fixed `LaunchMoeFfnBatch` `STRIXE2` `HTQ2` prefill dispatch, GPU hidden-state capture + shared `GpuContext`) and `Glacier.Serve 1.15.1` (`--eagle3-sidecar` VRAM pre-reservation preserving `512 MiB` WDDM slab headroom, live GPU hidden-state capture firing `P-EAGLE` rounds on CUDA, and `/health` + `/metrics` `eagle3_rounds` telemetry).

## v1.6.25 (2026-12-26)

- **Phase A3 + B1-CUDA Serving CLI Flags:** Exposed `--clasp` / `--no-clasp` / `--clasp-keep-ratio`, `--prefill-precision <auto|fp16|sage2>`, `--kv-tier <vram|ram-quest>`, `--eagle3-sidecar <path.gguf>`, and `--strixe2-dir <dir>` in `glacier serve` (and updated `--kv-precision` help to list `tq3`); aligned `Glacier.Inference 1.18.0` and `Glacier.Serve 1.15.0`.

## v1.6.24 (2026-12-26)

- **Dependency Alignment (`PR #52`):** Aligned `Glacier.Inference` (`1.17.7`) and `Glacier.Serve` (`1.14.6`), bringing True 3-bit TurboQuant KV (`--kv-precision tq3`, `4.57x–5.22x` VRAM reduction vs FP16), LeanAttention Stream-K paged decode, D3D12 Gemma 4 compact SWA ring KV, CUDA/HIP `SageAttention2++` SmoothK INT8 `dp4a` prefill, GPU `P-EAGLE`/`EAGLE-3` draft head, `FlatQuant` Kronecker + `STRIXE2` SoA HTQ2 cold-expert GEMV, and `Quest` + `MFlashKV` 2-layer async lookahead.

## v1.6.23 (2026-12-26)

- **Dependency Alignment (`PR #50`):** Aligned `Glacier.Inference` (`1.17.5`) and `Glacier.Serve` (`1.14.4`), bringing Fate cross-layer MoE gate prefetch (`/health` & `/metrics` recall telemetry), CLaSp training-free layer-skip self-speculation, 4-lane `Q8_1` `dp4a` MXFP4/`Q8_0` CUDA kernels, and async copy-stream `ExpertSlabCache`.

## v1.6.22 (2026-12-26)

- **Dependency Alignment (`PR #48`):** Aligned `Glacier.Inference` (`1.17.3`) and `Glacier.Serve` (`1.14.3`), bringing Track A zero-sync multi-expert CUDA MoE fusion, Track B-CUDA dynamic LFU+LRU `CudaExpertSlabCache`, Wave32/Wave64 HIP-clean MXFP4/router kernels, and sticky GPU device-lost fail-fast HTTP `503` / SSE error handling.

## v1.6.21 (2026-12-26)

- **Dependency Alignment (`PR #46`):** Aligned `Glacier.Inference` (`1.17.2`) and `Glacier.Serve` (`1.14.2`), bringing SM80+ Tensor Core FlashAttention-2 Paged Prefill plus KV-first allocation and `maxConcurrentSequences`-sized compact SWA ring pools fitting 24/24 `gpt-oss-20b-MXFP4` layers in 12 GB VRAM.

## v1.6.20 (2026-12-26)

- **Dependency Alignment (`PR #44`):** Aligned `Glacier.Inference` (`1.17.1`) and `Glacier.Serve` (`1.14.1`) for compact SWA-128 ring-buffer KV pools, fused MXFP4 CUDA kernels, fast 2-barrier `Q8` CPU Tiered MoE + AVX2 `VecDotMXFP4`, OpenAI Harmony chat template & channel reasoning parser, and DeepSeek implicit leading `</think>` extraction.

## v1.6.19 (2026-12-26)

- **CUDA Fallback Diagnostics & MoE Alignment (`PR #42`):** Aligned `Glacier.Inference` (`1.17.0`) and `Glacier.Serve` (`1.14.0`) for native CUDA Tiered MoE, YaRN RoPE, and OpenAI `gpt-oss` MXFP4, and surfaced `CudaPagedTransformerRunner.LastFallbackReason` warnings on `stderr` when `glacier serve` falls back from CUDA.

## v1.6.18 (2026-12-26)

- **Long-Context `glacier serve` Scaling (`PR #40`):** Scaled `ContinuousBatchEngine` `maxSeqLen` cleanly from `--blocks` / `-c` (`--max-seq-len`), logged resolved `MaxSeqLen` on startup, and aligned `Glacier.Serve 1.13.4`.

## v1.6.17 (2026-12-26)

- **Bounce `--escalate-on-fail` Flag (`PR #38`):** Exposed `--escalate-on-fail` / `--no-escalate-on-fail` in `glacier bounce` and aligned `Glacier.Serve 1.13.3`.

## v1.6.16 (2026-12-26)

- **Bounce Verifier Alignment (`PR #36`):** Aligned `Glacier.Serve 1.13.2` (task classification precedence, `UnifiedDiff`/`Regex` verifiers, reasoning/timings passthrough) and updated active bounce verifier summary.

## v1.6.15 (2026-12-25)

- **Verify-First Bounce Mode (`PR #34`):** Added `--verify-first` (`--lazy-critic`) zero-upfront-critic mode to `glacier bounce` and aligned `Glacier.Serve 1.13.1` and `Glacier.Tune 1.12.0` (pure-C# Gemma 4 Dense training).

## v1.6.14 (2026-12-25)

- **Bounce Runtime/Compiler Verifier Flags (`PR #32`):** Exposed `--critic-timeout`, `--runtime-tests`/`--no-runtime-tests`, `--python-runtime-timeout`, and `--dxc` plus active-verifier startup banner in `glacier bounce`; aligned `Glacier.Serve 1.13.0`.

## v1.6.13 (2026-12-25)

- **Pure-C# DPO Training & Adapter Chaining (`PR #30`):** Exposed `--dpo`, `--beta`, `--label-smoothing`, `--sft-anchor-weight`, `--ref-logprobs-cache`, `--init-adapter` chaining with rank/alpha auto-inheritance, live SFT/DPO step telemetry, and `--merge-quant`/`--quant` target quantization in `glacier tune`/`merge`; aligned `Glacier.Inference 1.16.3` and `Glacier.Tune 1.11.0` (native LFM3 support).

## v1.6.12 (2026-12-24)

- **Standalone Qwen3-TTS Serving (`PR #28`):** Added `--tts-model`, `--tts-reference-wav`, and `--tts-device` (`auto|cuda|hip|rocm|metal|cpu`) with active Talker/Decoder backend logging; aligned `Glacier.Inference 1.16.2`, `Glacier.Media 1.4.0`, `Glacier.Serve 1.12.2`, `Glacier.Clavier 1.3.0`, `Glacier.Gpu 2.1.0`, and `Glacier.Vector 2.1.0`.
- **Hygiene (`PR #26`):** Replaced private LAN IPs in test fixtures with RFC-5737 addresses.

## v1.6.11 (2026-12-20)

- **Agent NDJSON Streaming & Input Hardening (`PR #21`, `PR #23`):** Added `--json-events` NDJSON streaming (`AgentEventsJsonContext`, strict LF line endings, `DataJson` 64K cap, broken-pipe safety), bounded `--prompt-file`/`--stdin` UTF-8 caps, strict incomplete/failure run reporting, Bearer plain-HTTP endpoint guards, and hardened Wave 3 installers and `glacier pull` range/token/sidecar checks.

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

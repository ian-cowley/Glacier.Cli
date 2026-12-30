namespace Glacier.Cli.Commands;

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Inference.Engine;
using Glacier.Inference.Memory;
using Glacier.Inference.Sampling;
using Glacier.Media;
using Glacier.Media.Audio;
using Glacier.Media.Audio.Kitten;
using Glacier.Media.Audio.Qwen3Tts;
using Glacier.Media.Audio.Whisper;
using Glacier.Media.Image.Gguf;
using Glacier.Media.Video;
using Glacier.Media.Video.Ltx2;
using Glacier.Serve.Daemons;
using Glacier.Serve.Inference.Batching;
using Glacier.Serve.Inference.Bounce;
using Glacier.Serve.Inference.Http;
using Glacier.Serve.Inference.PagedAttention;
using Glacier.Serve.Server;

public static class ServeCommandHandler
{
    public sealed record ServeCliOptions(
        string? ModelPath,
        string Host,
        int Port,
        int TotalBlocks,
        int MaxBatch,
        string? ModelName,
        int SleepIdleSeconds = 300,
        int SleepMinDreams = 1,
        string? SleepCheckpointPath = null,
        KvCachePrecision KvPrecision = KvCachePrecision.Auto,
        IReadOnlyList<LoraAdapterOption>? LoraAdapters = null,
        int SleepBudget = 400,
        bool EnablePeerBounce = true,
        string? BouncePrimaryEndpoint = null,
        string? BounceCriticEndpoint = null,
        string? BounceHarnessPath = null,
        int BounceMaxRepairs = 2,
        bool CompilerBounceEnabled = true,
        int MaxThinkTokens = ReasoningBudgetPolicy.AutoBudgetSentinel,
        string? TtsModelPath = null,
        string? TtsVoicesPath = null,
        string? TtsConfigPath = null,
        string? SttModelPath = null,
        string? TtsReferenceWavPath = null,
        MediaDevicePreference TtsDevice = MediaDevicePreference.Auto,
        int? MaxSeqLen = null,
        bool EnableClasp = false,
        double ClaspKeepLayerRatio = 0.5,
        PrefillAttentionPrecision PrefillPrecision = PrefillAttentionPrecision.Auto,
        KvTierMode KvTierMode = KvTierMode.VramOnly,
        string? Eagle3SidecarPath = null,
        string? Strixe2ColdDir = null,
        float ModesTopP = 0f,
        int MoeSpecBudget = 0,
        int MtpShortlistRows = 0,
        int LoraBankSize = 0,
        string? ImageModelPath = null,
        string? ImageVaePath = null,
        string? ImageClipPath = null,
        string? ImageT5Path = null,
        string? VideoModelPath = null,
        string? VideoVaePath = null,
        string? VideoT5Path = null,
        string? VideoLoraPath = null,
        Ltx2WeightPrecision VideoQuant = Ltx2WeightPrecision.Q4_0,
        MediaDevicePreference MediaDevice = MediaDevicePreference.Auto);

    public static ServeCliOptions ParseOptions(string[] args)
    {
        string? modelPath = null;
        int port = 11434;
        string host = "127.0.0.1";
        int totalBlocks = 1024;
        bool explicitBlocks = false;
        int? maxSeqLen = null;
        int maxBatch = 16;
        string? modelName = null;
        int sleepIdleSeconds = 300;
        int sleepMinDreams = 1;
        string? sleepCheckpointPath = null;
        KvCachePrecision kvPrecision = KvCachePrecision.Auto;
        var loraAdapters = new List<LoraAdapterOption>();
        int sleepBudget = 400;
        bool enablePeerBounce = true;
        string? bouncePrimaryEndpoint = null;
        string? bounceCriticEndpoint = null;
        string? bounceHarnessPath = null;
        int bounceMaxRepairs = 2;
        bool compilerBounceEnabled = true;
        int maxThinkTokens = ReasoningBudgetPolicy.AutoBudgetSentinel;
        string? ttsModelPath = null;
        string? ttsVoicesPath = null;
        string? ttsConfigPath = null;
        string? sttModelPath = null;
        string? ttsReferenceWavPath = null;
        MediaDevicePreference ttsDevice = MediaDevicePreference.Auto;
        bool enableClasp = false;
        double claspKeepLayerRatio = 0.5;
        PrefillAttentionPrecision prefillPrecision = PrefillAttentionPrecision.Auto;
        KvTierMode kvTierMode = KvTierMode.VramOnly;
        string? eagle3SidecarPath = null;
        string? strixe2ColdDir = null;
        float modesTopP = 0f;
        int moeSpecBudget = 0;
        int mtpShortlistRows = 0;
        int loraBankSize = 0;
        string? imageModelPath = null;
        string? imageVaePath = null;
        string? imageClipPath = null;
        string? imageT5Path = null;
        string? videoModelPath = null;
        string? videoVaePath = null;
        string? videoT5Path = null;
        string? videoLoraPath = null;
        Ltx2WeightPrecision videoQuant = Ltx2WeightPrecision.Q4_K;
        MediaDevicePreference mediaDevice = MediaDevicePreference.Auto;

        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            if (arg is "-m" or "--model")
            {
                modelPath = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg is "-p" or "--port")
            {
                string val = CliOptionHelpers.RequireValue(args, ref i, arg);
                if (!int.TryParse(val, out port) || port < 1 || port > 65535)
                    throw new ArgumentException($"Invalid --port '{val}'. Expected 1..65535.");
            }
            else if (arg is "--host")
            {
                host = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg is "--blocks" or "--kv-blocks")
            {
                string val = CliOptionHelpers.RequireValue(args, ref i, arg);
                if (!int.TryParse(val, out totalBlocks) || totalBlocks <= 0)
                    throw new ArgumentException($"Invalid {arg} '{val}'. Expected a positive integer.");
                explicitBlocks = true;
            }
            else if (arg is "-c" or "--ctx-size" or "--max-seq-len")
            {
                string val = CliOptionHelpers.RequireValue(args, ref i, arg);
                if (!int.TryParse(val, out int parsedCtx) || parsedCtx < 16)
                    throw new ArgumentException($"Invalid {arg} '{val}'. Expected an integer >= 16.");
                maxSeqLen = parsedCtx;
            }
            else if (arg.StartsWith("--max-seq-len=", StringComparison.Ordinal))
            {
                string val = arg["--max-seq-len=".Length..];
                if (!int.TryParse(val, out int parsedCtx) || parsedCtx < 16)
                    throw new ArgumentException($"Invalid --max-seq-len '{val}'. Expected an integer >= 16.");
                maxSeqLen = parsedCtx;
            }
            else if (arg is "-b" or "--batch-size")
            {
                string val = CliOptionHelpers.RequireValue(args, ref i, arg);
                if (!int.TryParse(val, out maxBatch) || maxBatch <= 0)
                    throw new ArgumentException($"Invalid {arg} '{val}'. Expected a positive integer.");
            }
            else if (arg is "--name" or "--model-name")
            {
                modelName = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg is "--kv-precision")
            {
                kvPrecision = CliOptionHelpers.ParseKvPrecision(CliOptionHelpers.RequireValue(args, ref i, arg));
            }
            else if (arg.StartsWith("--kv-precision=", StringComparison.Ordinal))
            {
                kvPrecision = CliOptionHelpers.ParseKvPrecision(arg["--kv-precision=".Length..]);
            }
            else if (arg is "--prefill-precision")
            {
                prefillPrecision = CliOptionHelpers.ParsePrefillPrecision(CliOptionHelpers.RequireValue(args, ref i, arg));
            }
            else if (arg.StartsWith("--prefill-precision=", StringComparison.Ordinal))
            {
                prefillPrecision = CliOptionHelpers.ParsePrefillPrecision(arg["--prefill-precision=".Length..]);
            }
            else if (arg is "--kv-tier")
            {
                kvTierMode = CliOptionHelpers.ParseKvTierMode(CliOptionHelpers.RequireValue(args, ref i, arg));
            }
            else if (arg.StartsWith("--kv-tier=", StringComparison.Ordinal))
            {
                kvTierMode = CliOptionHelpers.ParseKvTierMode(arg["--kv-tier=".Length..]);
            }
            else if (arg is "--clasp")
            {
                enableClasp = true;
            }
            else if (arg is "--no-clasp")
            {
                enableClasp = false;
            }
            else if (arg is "--clasp-keep-ratio")
            {
                string val = CliOptionHelpers.RequireValue(args, ref i, arg);
                if (!double.TryParse(val, System.Globalization.CultureInfo.InvariantCulture, out claspKeepLayerRatio) || claspKeepLayerRatio < 0.1 || claspKeepLayerRatio > 1.0)
                    throw new ArgumentException($"Invalid --clasp-keep-ratio '{val}'. Expected a float in [0.1, 1.0].");
                enableClasp = true;
            }
            else if (arg.StartsWith("--clasp-keep-ratio=", StringComparison.Ordinal))
            {
                string val = arg["--clasp-keep-ratio=".Length..];
                if (!double.TryParse(val, System.Globalization.CultureInfo.InvariantCulture, out claspKeepLayerRatio) || claspKeepLayerRatio < 0.1 || claspKeepLayerRatio > 1.0)
                    throw new ArgumentException($"Invalid --clasp-keep-ratio '{val}'. Expected a float in [0.1, 1.0].");
                enableClasp = true;
            }
            else if (arg is "--eagle3-sidecar" or "--peagle-sidecar")
            {
                eagle3SidecarPath = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg.StartsWith("--eagle3-sidecar=", StringComparison.Ordinal))
            {
                eagle3SidecarPath = arg["--eagle3-sidecar=".Length..];
            }
            else if (arg.StartsWith("--peagle-sidecar=", StringComparison.Ordinal))
            {
                eagle3SidecarPath = arg["--peagle-sidecar=".Length..];
            }
            else if (arg is "--strixe2-dir")
            {
                strixe2ColdDir = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg.StartsWith("--strixe2-dir=", StringComparison.Ordinal))
            {
                strixe2ColdDir = arg["--strixe2-dir=".Length..];
            }
            else if (arg is "--modes-top-p")
            {
                string val = CliOptionHelpers.RequireValue(args, ref i, arg);
                if (!float.TryParse(val, System.Globalization.CultureInfo.InvariantCulture, out modesTopP) || !float.IsFinite(modesTopP) || modesTopP < 0f || modesTopP > 1f)
                    throw new ArgumentException($"Invalid --modes-top-p '{val}'. Expected a float in [0.0, 1.0] (0 or 1 disables skipping).");
            }
            else if (arg.StartsWith("--modes-top-p=", StringComparison.Ordinal))
            {
                string val = arg["--modes-top-p=".Length..];
                if (!float.TryParse(val, System.Globalization.CultureInfo.InvariantCulture, out modesTopP) || !float.IsFinite(modesTopP) || modesTopP < 0f || modesTopP > 1f)
                    throw new ArgumentException($"Invalid --modes-top-p '{val}'. Expected a float in [0.0, 1.0] (0 or 1 disables skipping).");
            }
            else if (arg is "--moe-spec-budget")
            {
                string val = CliOptionHelpers.RequireValue(args, ref i, arg);
                if (!int.TryParse(val, out moeSpecBudget) || moeSpecBudget < 0)
                    throw new ArgumentException($"Invalid --moe-spec-budget '{val}'. Expected 0 (disabled) or a positive integer.");
            }
            else if (arg.StartsWith("--moe-spec-budget=", StringComparison.Ordinal))
            {
                string val = arg["--moe-spec-budget=".Length..];
                if (!int.TryParse(val, out moeSpecBudget) || moeSpecBudget < 0)
                    throw new ArgumentException($"Invalid --moe-spec-budget '{val}'. Expected 0 (disabled) or a positive integer.");
            }
            else if (arg is "--mtp-shortlist-rows")
            {
                string val = CliOptionHelpers.RequireValue(args, ref i, arg);
                if (!int.TryParse(val, out mtpShortlistRows) || mtpShortlistRows < 0)
                    throw new ArgumentException($"Invalid --mtp-shortlist-rows '{val}'. Expected 0 (disabled) or a positive integer.");
            }
            else if (arg.StartsWith("--mtp-shortlist-rows=", StringComparison.Ordinal))
            {
                string val = arg["--mtp-shortlist-rows=".Length..];
                if (!int.TryParse(val, out mtpShortlistRows) || mtpShortlistRows < 0)
                    throw new ArgumentException($"Invalid --mtp-shortlist-rows '{val}'. Expected 0 (disabled) or a positive integer.");
            }
            else if (arg is "--lora-bank-size")
            {
                string val = CliOptionHelpers.RequireValue(args, ref i, arg);
                if (!int.TryParse(val, out loraBankSize) || loraBankSize <= 0)
                    throw new ArgumentException($"Invalid --lora-bank-size '{val}'. Expected a positive integer.");
            }
            else if (arg.StartsWith("--lora-bank-size=", StringComparison.Ordinal))
            {
                string val = arg["--lora-bank-size=".Length..];
                if (!int.TryParse(val, out loraBankSize) || loraBankSize <= 0)
                    throw new ArgumentException($"Invalid --lora-bank-size '{val}'. Expected a positive integer.");
            }
            else if (arg is "--lora")
            {
                loraAdapters.Add(CliOptionHelpers.ParseLoraSpec(CliOptionHelpers.RequireValue(args, ref i, arg)));
            }
            else if (arg.StartsWith("--lora=", StringComparison.Ordinal))
            {
                loraAdapters.Add(CliOptionHelpers.ParseLoraSpec(arg["--lora=".Length..]));
            }
            else if (arg is "--sleep-memory")
            {
                if (sleepIdleSeconds <= 0)
                    sleepIdleSeconds = 300;
            }
            else if (arg is "--no-sleep-memory")
            {
                sleepIdleSeconds = 0;
            }
            else if (arg is "--sleep-budget")
            {
                string val = CliOptionHelpers.RequireValue(args, ref i, arg);
                if (!int.TryParse(val, out sleepBudget) || sleepBudget <= 0)
                    throw new ArgumentException($"Invalid --sleep-budget '{val}'. Expected a positive integer.");
                if (sleepIdleSeconds <= 0)
                    sleepIdleSeconds = 300;
            }
            else if (arg.StartsWith("--sleep-budget=", StringComparison.Ordinal))
            {
                string val = arg["--sleep-budget=".Length..];
                if (!int.TryParse(val, out sleepBudget) || sleepBudget <= 0)
                    throw new ArgumentException($"Invalid --sleep-budget '{val}'. Expected a positive integer.");
                if (sleepIdleSeconds <= 0)
                    sleepIdleSeconds = 300;
            }
            else if (arg is "--sleep-idle-seconds")
            {
                string val = CliOptionHelpers.RequireValue(args, ref i, arg);
                if (!int.TryParse(val, out sleepIdleSeconds) || sleepIdleSeconds < 0)
                    throw new ArgumentException($"Invalid --sleep-idle-seconds '{val}'. Expected 0 or a positive integer.");
            }
            else if (arg is "--sleep-min-dreams")
            {
                string val = CliOptionHelpers.RequireValue(args, ref i, arg);
                if (!int.TryParse(val, out sleepMinDreams) || sleepMinDreams <= 0)
                    throw new ArgumentException($"Invalid --sleep-min-dreams '{val}'. Expected a positive integer.");
            }
            else if (arg.StartsWith("--sleep-min-dreams=", StringComparison.Ordinal))
            {
                string val = arg["--sleep-min-dreams=".Length..];
                if (!int.TryParse(val, out sleepMinDreams) || sleepMinDreams <= 0)
                    throw new ArgumentException($"Invalid --sleep-min-dreams '{val}'. Expected a positive integer.");
            }
            else if (arg is "--sleep-checkpoint")
            {
                sleepCheckpointPath = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg.StartsWith("--sleep-checkpoint=", StringComparison.Ordinal))
            {
                sleepCheckpointPath = arg["--sleep-checkpoint=".Length..];
            }
            else if (arg is "--bounce")
            {
                enablePeerBounce = true;
            }
            else if (arg is "--no-bounce")
            {
                enablePeerBounce = false;
            }
            else if (arg is "--bounce-primary")
            {
                bouncePrimaryEndpoint = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg is "--critic" or "--peer-critic")
            {
                bounceCriticEndpoint = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg is "--bounce-harness" or "--harness")
            {
                bounceHarnessPath = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg is "--bounce-max-repairs" or "--max-repairs")
            {
                string val = CliOptionHelpers.RequireValue(args, ref i, arg);
                if (!int.TryParse(val, out bounceMaxRepairs) || bounceMaxRepairs < 0)
                    throw new ArgumentException($"Invalid {arg} '{val}'. Expected a non-negative integer.");
            }
            else if (arg is "--compiler-bounce")
            {
                compilerBounceEnabled = true;
            }
            else if (arg is "--no-compiler-bounce")
            {
                compilerBounceEnabled = false;
            }
            else if (arg is "--max-think-tokens")
            {
                string val = CliOptionHelpers.RequireValue(args, ref i, arg);
                if (!TryParseCliThinkBudget(val, out maxThinkTokens))
                    throw new ArgumentException("Invalid --max-think-tokens. Expected 'auto', 'off', '-1', '0', or a positive integer.");
            }
            else if (arg.StartsWith("--max-think-tokens=", StringComparison.Ordinal))
            {
                string val = arg["--max-think-tokens=".Length..];
                if (!TryParseCliThinkBudget(val, out maxThinkTokens))
                    throw new ArgumentException("Invalid --max-think-tokens. Expected 'auto', 'off', '-1', '0', or a positive integer.");
            }
            else if (arg is "--tts-model")
            {
                ttsModelPath = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg.StartsWith("--tts-model=", StringComparison.Ordinal))
            {
                ttsModelPath = arg["--tts-model=".Length..];
            }
            else if (arg is "--tts-voices")
            {
                ttsVoicesPath = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg.StartsWith("--tts-voices=", StringComparison.Ordinal))
            {
                ttsVoicesPath = arg["--tts-voices=".Length..];
            }
            else if (arg is "--tts-config")
            {
                ttsConfigPath = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg.StartsWith("--tts-config=", StringComparison.Ordinal))
            {
                ttsConfigPath = arg["--tts-config=".Length..];
            }
            else if (arg is "--tts-reference-wav")
            {
                ttsReferenceWavPath = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg.StartsWith("--tts-reference-wav=", StringComparison.Ordinal))
            {
                ttsReferenceWavPath = arg["--tts-reference-wav=".Length..];
            }
            else if (arg is "--tts-device")
            {
                ttsDevice = ParseMediaDevicePreference(CliOptionHelpers.RequireValue(args, ref i, arg));
            }
            else if (arg.StartsWith("--tts-device=", StringComparison.Ordinal))
            {
                ttsDevice = ParseMediaDevicePreference(arg["--tts-device=".Length..]);
            }
            else if (arg is "--stt-model")
            {
                sttModelPath = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg.StartsWith("--stt-model=", StringComparison.Ordinal))
            {
                sttModelPath = arg["--stt-model=".Length..];
            }
            else if (arg is "--image-model")
            {
                imageModelPath = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg.StartsWith("--image-model=", StringComparison.Ordinal))
            {
                imageModelPath = arg["--image-model=".Length..];
            }
            else if (arg is "--image-vae")
            {
                imageVaePath = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg.StartsWith("--image-vae=", StringComparison.Ordinal))
            {
                imageVaePath = arg["--image-vae=".Length..];
            }
            else if (arg is "--image-clip")
            {
                imageClipPath = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg.StartsWith("--image-clip=", StringComparison.Ordinal))
            {
                imageClipPath = arg["--image-clip=".Length..];
            }
            else if (arg is "--image-t5")
            {
                imageT5Path = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg.StartsWith("--image-t5=", StringComparison.Ordinal))
            {
                imageT5Path = arg["--image-t5=".Length..];
            }
            else if (arg is "--video-model")
            {
                videoModelPath = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg.StartsWith("--video-model=", StringComparison.Ordinal))
            {
                videoModelPath = arg["--video-model=".Length..];
            }
            else if (arg is "--video-vae")
            {
                videoVaePath = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg.StartsWith("--video-vae=", StringComparison.Ordinal))
            {
                videoVaePath = arg["--video-vae=".Length..];
            }
            else if (arg is "--video-t5")
            {
                videoT5Path = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg.StartsWith("--video-t5=", StringComparison.Ordinal))
            {
                videoT5Path = arg["--video-t5=".Length..];
            }
            else if (arg is "--video-lora")
            {
                videoLoraPath = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg.StartsWith("--video-lora=", StringComparison.Ordinal))
            {
                videoLoraPath = arg["--video-lora=".Length..];
            }
            else if (arg is "--video-quant")
            {
                videoQuant = ParseLtx2WeightPrecision(CliOptionHelpers.RequireValue(args, ref i, arg));
            }
            else if (arg.StartsWith("--video-quant=", StringComparison.Ordinal))
            {
                videoQuant = ParseLtx2WeightPrecision(arg["--video-quant=".Length..]);
            }
            else if (arg is "--media-device")
            {
                mediaDevice = ParseMediaDevicePreference(CliOptionHelpers.RequireValue(args, ref i, arg));
            }
            else if (arg.StartsWith("--media-device=", StringComparison.Ordinal))
            {
                mediaDevice = ParseMediaDevicePreference(arg["--media-device=".Length..]);
            }
            else if (modelPath == null && !arg.StartsWith('-'))
            {
                modelPath = arg;
            }
            else
            {
                throw new ArgumentException($"Unknown option '{arg}'.");
            }
        }

        if (!explicitBlocks && maxSeqLen.HasValue)
        {
            int requiredBlocks = (maxSeqLen.Value + PagedBlockPool.DefaultBlockSize - 1) / PagedBlockPool.DefaultBlockSize;
            if (requiredBlocks > totalBlocks)
                totalBlocks = requiredBlocks;
        }

        return new ServeCliOptions(
            modelPath,
            host,
            port,
            totalBlocks,
            maxBatch,
            modelName,
            sleepIdleSeconds,
            sleepMinDreams,
            sleepCheckpointPath,
            kvPrecision,
            loraAdapters.Count > 0 ? loraAdapters : null,
            sleepBudget,
            enablePeerBounce,
            bouncePrimaryEndpoint,
            bounceCriticEndpoint,
            bounceHarnessPath,
            bounceMaxRepairs,
            compilerBounceEnabled,
            maxThinkTokens,
            ttsModelPath,
            ttsVoicesPath,
            ttsConfigPath,
            sttModelPath,
            ttsReferenceWavPath,
            ttsDevice,
            maxSeqLen,
            enableClasp,
            claspKeepLayerRatio,
            prefillPrecision,
            kvTierMode,
            eagle3SidecarPath,
            strixe2ColdDir,
            modesTopP,
            moeSpecBudget,
            mtpShortlistRows,
            loraBankSize,
            imageModelPath,
            imageVaePath,
            imageClipPath,
            imageT5Path,
            videoModelPath,
            videoVaePath,
            videoT5Path,
            videoLoraPath,
            videoQuant,
            mediaDevice);
    }

    internal static Ltx2WeightPrecision ParseLtx2WeightPrecision(string raw)
    {
        if (string.IsNullOrWhiteSpace(raw))
            throw new ArgumentException("Invalid --video-quant value: expected 'bf16', 'q8_0', 'q4_k', or 'q4_0'.");
        return raw.Trim().ToLowerInvariant() switch
        {
            "bf16" => Ltx2WeightPrecision.Bf16,
            "q8" or "q8_0" => Ltx2WeightPrecision.Q8_0,
            "q4_k" or "q4k" => Ltx2WeightPrecision.Q4_K,
            "q4" or "q4_0" => Ltx2WeightPrecision.Q4_0,
            _ => throw new ArgumentException($"Invalid --video-quant '{raw}'. Expected 'bf16', 'q8_0', 'q4_k', or 'q4_0'.")
        };
    }

    internal static MediaDevicePreference ParseMediaDevicePreference(string raw)
    {
        if (string.IsNullOrWhiteSpace(raw))
            throw new ArgumentException("Invalid --tts-device value: expected 'auto', 'cuda', 'hip', 'rocm', 'metal', or 'cpu'.");
        return raw.Trim().ToLowerInvariant() switch
        {
            "auto" => MediaDevicePreference.Auto,
            "metal" or "apple" => MediaDevicePreference.Metal,
            "cuda" or "nvidia" => MediaDevicePreference.Cuda,
            "hip" or "rocm" or "amd" => MediaDevicePreference.Hip,
            "cpu" => MediaDevicePreference.Cpu,
            _ => throw new ArgumentException($"Invalid --tts-device '{raw}'. Expected 'auto', 'cuda', 'hip', 'rocm', 'metal', or 'cpu'.")
        };
    }

    private static bool TryParseCliThinkBudget(string? raw, out int parsed)
    {
        if (string.IsNullOrWhiteSpace(raw))
        {
            parsed = 0;
            return false;
        }
        if (int.TryParse(raw.Trim(), out int intVal) && intVal == ReasoningBudgetPolicy.AutoBudgetSentinel)
        {
            parsed = ReasoningBudgetPolicy.AutoBudgetSentinel;
            return true;
        }
        return ReasoningBudgetPolicy.TryParseSetting(raw, out parsed);
    }

    public static SleepMemoryService CreateSleepMemoryService(ServeCliOptions opts)
    {
        ArgumentNullException.ThrowIfNull(opts);
        return new SleepMemoryService(
            tokenBudget: opts.SleepBudget,
            idleThreshold: TimeSpan.FromSeconds(opts.SleepIdleSeconds),
            pollingInterval: TimeSpan.FromSeconds(1),
            minDreamsToTriggerSleep: opts.SleepMinDreams);
    }

    public static void RegisterEndpoints(
        GlacierServeApp app,
        ContinuousBatchEngine engine,
        string modelName,
        SleepMemoryService? sleepMemory = null,
        PeerBounceService? bounceService = null)
    {
        ArgumentNullException.ThrowIfNull(app);
        ArgumentNullException.ThrowIfNull(engine);

        app.MapInference(engine, modelName, sleepMemory);
        if (bounceService != null)
        {
            app.MapPeerBounce(bounceService, mapOpenAiAndHealthRoutes: false, modelAlias: modelName);
        }
    }

    public static ISpeechSynthesizer? LoadSpeechSynthesizer(ServeCliOptions opts, out string ttsModelId)
    {
        ArgumentNullException.ThrowIfNull(opts);
        ttsModelId = "kokoro-82m";
        if (string.IsNullOrWhiteSpace(opts.TtsModelPath))
            return null;

        string spec = opts.TtsModelPath.Trim();
        if (string.Equals(spec, "auto", StringComparison.OrdinalIgnoreCase))
        {
            string cwd = Directory.GetCurrentDirectory();
            string baseDir = AppContext.BaseDirectory;
            string[] autoDirs =
            [
                Path.Combine(cwd, "Glacier.Video", "models", "qwen3-tts-1.7b-base"),
                Path.Combine(cwd, "models", "qwen3-tts-1.7b-base"),
                Path.Combine(cwd, "Glacier.Video", "models", "qwen3-tts-1.7b"),
                Path.Combine(cwd, "models", "qwen3-tts-1.7b"),
                Path.Combine(baseDir, "models", "qwen3-tts-1.7b"),
                Path.Combine(cwd, "Glacier.Video", "models", "kokoro-82m"),
                Path.Combine(cwd, "models", "kokoro-82m"),
                Path.Combine(baseDir, "models", "kokoro-82m"),
                Path.Combine(cwd, "Glacier.Inference", "models", "kitten"),
                Path.Combine(cwd, "models", "kitten"),
                Path.Combine(baseDir, "models", "kitten")
            ];
            foreach (string dir in autoDirs)
            {
                if (TryLoadTtsFromDirectory(dir, opts.TtsVoicesPath, opts.TtsConfigPath, out ISpeechSynthesizer? synth, out ttsModelId, opts.TtsReferenceWavPath, opts.TtsDevice))
                    return synth;
            }
            throw new FileNotFoundException(
                "Could not auto-discover Qwen3-TTS, Kokoro-82M, or KittenTTS weights under Glacier.Video/models/qwen3-tts-1.7b-base, " +
                "Glacier.Video/models/qwen3-tts-1.7b, Glacier.Video/models/kokoro-82m, models/, or Glacier.Inference/models/kitten.");
        }

        if (Directory.Exists(spec))
        {
            if (TryLoadTtsFromDirectory(spec, opts.TtsVoicesPath, opts.TtsConfigPath, out ISpeechSynthesizer? synth, out ttsModelId, opts.TtsReferenceWavPath, opts.TtsDevice))
                return synth;
            throw new FileNotFoundException($"No supported TTS SafeTensors model/voices pair found in '{spec}'.");
        }

        if (!File.Exists(spec))
            throw new FileNotFoundException($"TTS model file not found: '{spec}'.", spec);

        string modelDir = Path.GetDirectoryName(Path.GetFullPath(spec)) ?? Directory.GetCurrentDirectory();
        string? voicesPath = opts.TtsVoicesPath;
        if (string.IsNullOrWhiteSpace(voicesPath))
        {
            string[] voiceCandidates =
            [
                Path.Combine(modelDir, "kokoro-voices.safetensors"),
                Path.Combine(modelDir, "voices.safetensors"),
                Path.Combine(modelDir, "kitten-voices.safetensors")
            ];
            voicesPath = voiceCandidates.FirstOrDefault(File.Exists);
        }
        if (string.IsNullOrWhiteSpace(voicesPath) || !File.Exists(voicesPath))
            throw new FileNotFoundException($"TTS voices SafeTensors file not found for model '{spec}'. Pass --tts-voices <path>.");

        string? configPath = opts.TtsConfigPath;
        if (string.IsNullOrWhiteSpace(configPath))
        {
            string cfgCand = Path.Combine(modelDir, "config.json");
            if (File.Exists(cfgCand)) configPath = cfgCand;
        }

        bool isKokoro = Path.GetFileName(spec).Contains("kokoro", StringComparison.OrdinalIgnoreCase);
        ttsModelId = isKokoro ? "kokoro-82m" : "kitten-nano";
        if (isKokoro)
        {
            return new KokoroTtsEngine(spec, voicesPath, configPath);
        }
        return new KittenTtsEngine(spec, voicesPath, configPath);
    }

    internal static bool TryLoadTtsFromDirectory(
        string dir,
        string? voicesOverride,
        string? configOverride,
        out ISpeechSynthesizer? synthesizer,
        out string modelId,
        string? referenceWavPath = null,
        MediaDevicePreference devicePreference = MediaDevicePreference.Auto)
    {
        synthesizer = null;
        modelId = "kokoro-82m";
        if (!Directory.Exists(dir))
            return false;

        if (Qwen3TtsConfig.IsQwen3TtsDirectory(dir))
        {
            var qwenEngine = new Qwen3TtsEngine(dir, devicePreference: devicePreference, defaultReferenceWavPath: referenceWavPath);
            Console.WriteLine($"[TTS] Loaded {qwenEngine.ModelId} (pref={devicePreference}, Talker={qwenEngine.ActiveBackend}, Decoder={qwenEngine.DecoderBackend})");
            synthesizer = qwenEngine;
            modelId = qwenEngine.ModelId;
            return true;
        }

        string kokoroModel = Path.Combine(dir, "kokoro-v1.0.safetensors");
        string kokoroVoices = !string.IsNullOrWhiteSpace(voicesOverride)
            ? voicesOverride
            : (File.Exists(Path.Combine(dir, "kokoro-voices.safetensors"))
                ? Path.Combine(dir, "kokoro-voices.safetensors")
                : Path.Combine(dir, "voices.safetensors"));
        string? cfg = !string.IsNullOrWhiteSpace(configOverride)
            ? configOverride
            : (File.Exists(Path.Combine(dir, "config.json")) ? Path.Combine(dir, "config.json") : null);

        if (File.Exists(kokoroModel) && File.Exists(kokoroVoices))
        {
            synthesizer = new KokoroTtsEngine(kokoroModel, kokoroVoices, cfg);
            modelId = "kokoro-82m";
            return true;
        }

        string kittenModel = Path.Combine(dir, "kitten-nano.safetensors");
        string kittenVoices = !string.IsNullOrWhiteSpace(voicesOverride)
            ? voicesOverride
            : Path.Combine(dir, "kitten-voices.safetensors");
        if (File.Exists(kittenModel) && File.Exists(kittenVoices))
        {
            synthesizer = new KittenTtsEngine(kittenModel, kittenVoices, cfg);
            modelId = "kitten-nano";
            return true;
        }

        return false;
    }

    public static OpenAiMediaService? CreateMediaService(ServeCliOptions opts)
    {
        ArgumentNullException.ThrowIfNull(opts);
        ISpeechSynthesizer? synth = LoadSpeechSynthesizer(opts, out string ttsModelId);
        ISpeechRecognizer? recognizer = null;
        if (!string.IsNullOrWhiteSpace(opts.SttModelPath))
        {
            if (!File.Exists(opts.SttModelPath))
                throw new FileNotFoundException($"STT Whisper model file not found: '{opts.SttModelPath}'.", opts.SttModelPath);
#pragma warning disable GLACIER_EXP001
            recognizer = WhisperEngine.OpenLocal(opts.SttModelPath);
#pragma warning restore GLACIER_EXP001
        }

        DiffusionGgufPipeline? imagePipeline = null;
        string imageModelId = "flux-schnell";
        if (!string.IsNullOrWhiteSpace(opts.ImageModelPath))
        {
            if (!File.Exists(opts.ImageModelPath))
                throw new FileNotFoundException($"Image model GGUF not found: '{opts.ImageModelPath}'.", opts.ImageModelPath);
            var imgModel = DiffusionGgufModel.Open(opts.ImageModelPath);
            imagePipeline = new DiffusionGgufPipeline(
                imgModel,
                vaeSafetensorsPath: opts.ImageVaePath,
                clipSafetensorsPath: opts.ImageClipPath,
                t5GgufPath: opts.ImageT5Path);
            imageModelId = Path.GetFileNameWithoutExtension(opts.ImageModelPath).ToLowerInvariant();
        }

        Ltx2GenerationPipeline? ltx2Pipeline = null;
        VideoGenerationPipeline? wanPipeline = null;
        string videoModelId = "wan-2.1";
        if (!string.IsNullOrWhiteSpace(opts.VideoModelPath))
        {
            string vidSpec = opts.VideoModelPath.Trim();
            if (Directory.Exists(vidSpec) && Directory.Exists(Path.Combine(vidSpec, "transformer")))
            {
                string defaultSlabExt = opts.VideoQuant switch
                {
                    Ltx2WeightPrecision.Q4_K => "ltx2q4k",
                    Ltx2WeightPrecision.Q8_0 => "ltx2q8",
                    _ => "ltx2q4"
                };
                string slabPath = Path.Combine(vidSpec, $"ltx2_19b_distilled.{defaultSlabExt}");
                string gemmaPath = Path.Combine(vidSpec, "gemma3_12b_text.gemma3q4k");
                ltx2Pipeline = Ltx2GenerationPipeline.LoadFromDirectory(
                    vidSpec,
                    precision: opts.VideoQuant,
                    distilledLoraPath: opts.VideoLoraPath,
                    devicePreference: opts.MediaDevice,
                    slabCachePath: File.Exists(slabPath) ? slabPath : null,
                    loadRealTextAndDecoders: true,
                    gemmaCachePath: File.Exists(gemmaPath) ? gemmaPath : null);
                videoModelId = "ltx-2";
            }
            else if (File.Exists(vidSpec))
            {
                wanPipeline = new VideoGenerationPipeline(
                    modelPath: vidSpec,
                    t5Path: opts.VideoT5Path,
                    vaePath: opts.VideoVaePath);
                videoModelId = Path.GetFileNameWithoutExtension(vidSpec).ToLowerInvariant();
            }
            else
            {
                throw new FileNotFoundException($"Video model path not found (expected LTX-2 directory or Wan GGUF file): '{vidSpec}'.", vidSpec);
            }
        }

        if (synth == null && recognizer == null && imagePipeline == null && ltx2Pipeline == null && wanPipeline == null)
            return null;

        return new OpenAiMediaService(new OpenAiMediaServiceOptions
        {
            SpeechSynthesizer = synth,
            OwnsSynthesizer = true,
            TtsModelId = ttsModelId,
            SpeechRecognizer = recognizer,
            OwnsRecognizer = true,
            SttModelId = "whisper-1",
            ImagePipeline = imagePipeline,
            OwnsImagePipeline = true,
            ImageModelId = imageModelId,
            VideoPipeline = wanPipeline,
            OwnsVideoPipeline = true,
            Ltx2VideoPipeline = ltx2Pipeline,
            OwnsLtx2VideoPipeline = true,
            VideoModelId = videoModelId,
            PreferredDevice = opts.MediaDevice
        });
    }

    public static async Task<int> ExecuteAsync(string[] args)
    {
        if (args.Length == 0)
        {
            PrintHelp();
            return 1;
        }

        ServeCliOptions opts;
        try
        {
            opts = ParseOptions(args);
        }
        catch (Exception ex) when (ex is ArgumentException or FormatException)
        {
            Console.ForegroundColor = ConsoleColor.Red;
            Console.Error.WriteLine($"Error: {ex.Message}");
            Console.ResetColor();
            return 1;
        }

        string? modelPath = opts.ModelPath;
        string host = opts.Host;
        int port = opts.Port;
        int totalBlocks = opts.TotalBlocks;
        int maxBatch = opts.MaxBatch;

        bool mediaOnly = string.IsNullOrEmpty(modelPath) &&
            (!string.IsNullOrWhiteSpace(opts.TtsModelPath) ||
             !string.IsNullOrWhiteSpace(opts.SttModelPath) ||
             !string.IsNullOrWhiteSpace(opts.ImageModelPath) ||
             !string.IsNullOrWhiteSpace(opts.VideoModelPath));

        if (string.IsNullOrEmpty(modelPath) && !mediaOnly)
        {
            Console.ForegroundColor = ConsoleColor.Red;
            Console.WriteLine("Error: Missing model path. Usage: glacier serve <model.gguf> [options] or glacier serve --tts-model <dir|auto> [options]");
            Console.ResetColor();
            return 1;
        }

        if (mediaOnly)
        {
            using OpenAiMediaService? mediaOnlySvc = CreateMediaService(opts);
            if (mediaOnlySvc == null)
            {
                Console.Error.WriteLine("Error: No media engine loaded.");
                return 1;
            }

            using var mediaApp = GlacierServeApp.CreateBuilder()
                .UseHost(host)
                .UsePort(port)
                .Build();

            mediaApp.MapOpenAiMediaEndpoints(mediaOnlySvc);
            mediaApp.MapGet("/health", async ctx =>
            {
                ctx.Response.ContentType = "application/json; charset=utf-8";
                await ctx.Response.WriteBytesAsync(
                    "{\"status\":\"ok\",\"mode\":\"media\"}"u8.ToArray(),
                    ctx.RequestAborted).ConfigureAwait(false);
            });

            using var mediaCts = new CancellationTokenSource();
            Console.CancelKeyPress += (s, e) =>
            {
                e.Cancel = true;
                Console.WriteLine("\nShutting down Glacier.Serve media server...");
                mediaCts.Cancel();
            };

            await mediaApp.StartAsync(mediaCts.Token);
            var caps = mediaOnlySvc.GetCapabilities();
            Console.ForegroundColor = ConsoleColor.Green;
            Console.WriteLine($"[Ready] Glacier.Serve media server listening on http://{host}:{port} (TTS={caps.Engines.TtsModel ?? "none"}, STT={caps.Engines.SttLoaded}, Image={caps.Engines.ImageModel ?? "none"}, Video={caps.Engines.VideoModel ?? "none"})");
            Console.ResetColor();
            Console.WriteLine($"  • POST  http://{host}:{port}/v1/audio/speech");
            Console.WriteLine($"  • POST  http://{host}:{port}/v1/audio/transcriptions");
            if (caps.Engines.ImageLoaded)
                Console.WriteLine($"  • POST  http://{host}:{port}/v1/images/generations");
            if (caps.Engines.VideoLoaded)
                Console.WriteLine($"  • POST  http://{host}:{port}/v1/videos/generations");
            Console.WriteLine($"  • GET   http://{host}:{port}/v1/media/capabilities");
            Console.WriteLine($"  • GET   http://{host}:{port}/health");
            try
            {
                await Task.Delay(Timeout.Infinite, mediaCts.Token);
            }
            catch (TaskCanceledException)
            {
            }
            Console.WriteLine("Media server stopped cleanly.");
            return 0;
        }

        string resolvedModelPath = modelPath!;

        var loras = opts.LoraAdapters ?? [];
        var seenNames = new HashSet<string>(StringComparer.Ordinal);
        foreach (var lora in loras)
        {
            if (!seenNames.Add(lora.Name))
            {
                Console.ForegroundColor = ConsoleColor.Red;
                Console.Error.WriteLine($"Error: Duplicate --lora adapter name '{lora.Name}'. Use '<name>=<path>' to assign distinct names.");
                Console.ResetColor();
                return 1;
            }

            string resolvedLoraPath = CliOptionHelpers.ResolveLoraFilePath(lora.Path);
            if (!File.Exists(resolvedLoraPath))
            {
                Console.ForegroundColor = ConsoleColor.Red;
                Console.Error.WriteLine($"Error: LoRA adapter file not found: '{resolvedLoraPath}'.");
                Console.ResetColor();
                return 1;
            }
        }

        if (!File.Exists(resolvedModelPath))
        {
            Console.ForegroundColor = ConsoleColor.Red;
            Console.WriteLine($"Error: Model file not found: {resolvedModelPath}");
            Console.ResetColor();
            return 1;
        }

        string modelName = opts.ModelName ?? Path.GetFileNameWithoutExtension(resolvedModelPath).ToLowerInvariant();

        Console.ForegroundColor = ConsoleColor.Cyan;
        Console.WriteLine("╔═══════════════════════════════════════════════════════════════════════════════╗");
        Console.WriteLine("║            GLACIER.SERVE - PagedAttention Continuous Batching Server          ║");
        Console.WriteLine("║                 Drop-In Replacement for Ollama & OpenAI APIs                  ║");
        Console.WriteLine("╚═══════════════════════════════════════════════════════════════════════════════╝");
        Console.ResetColor();

        Console.WriteLine($"  ✓ Model:              {modelPath}");
        Console.WriteLine($"  ✓ Model Alias:        {modelName}");
        Console.WriteLine($"  ✓ PagedAttention:     {totalBlocks:N0} blocks ({totalBlocks * 16:N0} max tokens capacity)");
        Console.WriteLine($"  ✓ Continuous Batch:   Max {maxBatch} parallel concurrent sequences");
        Console.WriteLine($"  ✓ KV Precision:       {opts.KvPrecision.ToDisplayName()}");
        if (loras.Count > 0)
            Console.WriteLine($"  ✓ LoRA Adapters:      {string.Join(", ", loras.Select(l => l.Name))}");
        Console.WriteLine($"  ✓ Listening Address:  http://{host}:{port}\n");

        Console.ForegroundColor = ConsoleColor.Yellow;
        Console.WriteLine("Active Endpoints:");
        Console.ResetColor();
        Console.WriteLine($"  • POST  http://{host}:{port}/v1/chat/completions (OpenAI SSE streaming)");
        Console.WriteLine($"  • POST  http://{host}:{port}/v1/completions      (OpenAI text completions)");
        Console.WriteLine($"  • POST  http://{host}:{port}/api/chat            (Ollama NDJSON streaming)");
        Console.WriteLine($"  • POST  http://{host}:{port}/api/generate        (Ollama raw completion)");
        Console.WriteLine($"  • GET   http://{host}:{port}/v1/models           (OpenAI models & LoRA adapters)");
        Console.WriteLine($"  • GET   http://{host}:{port}/api/tags            (Ollama tags)");
        Console.WriteLine($"  • GET   http://{host}:{port}/health              (Health JSON)");
        Console.WriteLine($"  • GET   http://{host}:{port}/metrics             (Prometheus metrics)");
        if (opts.SleepIdleSeconds > 0)
        {
            Console.WriteLine($"  • GET   http://{host}:{port}/api/sleep/status    (HOPE+MemEx Sleep Memory status)");
            Console.WriteLine($"  • POST  http://{host}:{port}/api/sleep/trigger   (Trigger Sleep consolidation)");
            Console.WriteLine($"  • GET   http://{host}:{port}/v1/sleep/status     (Sleep Memory daemon state)");
            Console.WriteLine($"  • POST  http://{host}:{port}/v1/sleep/trigger    (Trigger Sleep daemon)");
        }
        if (opts.EnablePeerBounce)
        {
            Console.WriteLine($"  • GET   http://{host}:{port}/api/bounce/status   (PeerBounce verifier telemetry)");
            Console.WriteLine($"  • POST  http://{host}:{port}/api/bounce/chat/completions (Sandboxed PeerBounce route)");
        }
        Console.WriteLine();

        await using var sleepMemory = opts.SleepIdleSeconds > 0
            ? CreateSleepMemoryService(opts)
            : null;

        int effectiveMaxSeqLen = opts.MaxSeqLen ?? Math.Max(4096, totalBlocks * PagedBlockPool.DefaultBlockSize);
        if (effectiveMaxSeqLen > totalBlocks * PagedBlockPool.DefaultBlockSize)
            totalBlocks = (effectiveMaxSeqLen + PagedBlockPool.DefaultBlockSize - 1) / PagedBlockPool.DefaultBlockSize;

        using var engine = new ContinuousBatchEngine(
            resolvedModelPath,
            totalKvBlocks: totalBlocks,
            maxBatchSize: maxBatch,
            maxSeqLen: effectiveMaxSeqLen,
            seed: null,
            defaultReasoningLoopMinPeriod: 1,
            useGpu: true,
            prefillChunkSize: ContinuousBatchEngine.DefaultPrefillChunkSize,
            defaultMaxReasoningTokens: opts.MaxThinkTokens,
            kvCachePrecision: opts.KvPrecision,
            enableSpeculativeDecoding: true,
            maxDraftTokens: 4,
            speculativeBatchThreshold: 4,
            mtpSidecarPath: null,
            maxWaitingQueueSize: 0,
            enableClasp: opts.EnableClasp,
            claspKeepLayerRatio: opts.ClaspKeepLayerRatio,
            prefillPrecision: opts.PrefillPrecision,
            kvTierMode: opts.KvTierMode,
            eagle3SidecarPath: opts.Eagle3SidecarPath,
            strixe2ColdDir: opts.Strixe2ColdDir,
            modesTopP: opts.ModesTopP,
            moeSpecBudget: opts.MoeSpecBudget,
            mtpShortlistRows: opts.MtpShortlistRows);

        if (!engine.ActiveBackend.Contains("CUDA", StringComparison.OrdinalIgnoreCase) &&
            !string.IsNullOrWhiteSpace(CudaPagedTransformerRunner.LastFallbackReason))
        {
            Console.ForegroundColor = ConsoleColor.Yellow;
            Console.Error.WriteLine($"[Warn] CUDA PagedAttention unavailable ({CudaPagedTransformerRunner.LastFallbackReason}); using {engine.ActiveBackend}.");
            Console.ResetColor();
        }

        if (opts.LoraBankSize > 0)
        {
            engine.ConfigureLoraAdapterBank(opts.LoraBankSize);
        }

        foreach (var lora in loras)
        {
            engine.LoadLoraAdapter(lora.Name, lora.Path);
        }

        if (sleepMemory != null)
        {
            if (!string.IsNullOrWhiteSpace(opts.SleepCheckpointPath))
            {
                string ckptPath = opts.SleepCheckpointPath!;
                sleepMemory.Daemon.ConsolidationCompleted += _ => sleepMemory.ExpansionBank.Save(ckptPath);
            }
            engine.AttachSleepMemory(sleepMemory, attachDaemonAndExpansion: true);
            Console.WriteLine($"  ✓ Sleep Memory:       Enabled (budget={opts.SleepBudget}, idle={opts.SleepIdleSeconds}s{(string.IsNullOrWhiteSpace(opts.SleepCheckpointPath) ? "" : $", checkpoint={opts.SleepCheckpointPath}")})\n");
        }

        using var bounceHttp = opts.EnablePeerBounce ? new HttpClient { Timeout = TimeSpan.FromSeconds(600) } : null;
        PeerBounceService? bounceService = null;
        if (opts.EnablePeerBounce)
        {
            string loopbackHost = host is "0.0.0.0" or "::" or "*" ? "127.0.0.1" : host;
            string primaryEndpoint = string.IsNullOrWhiteSpace(opts.BouncePrimaryEndpoint)
                ? $"http://{loopbackHost}:{port}"
                : opts.BouncePrimaryEndpoint!;
            string? bounceHarnessPath = string.IsNullOrWhiteSpace(opts.BounceHarnessPath)
                ? SandboxedProcessBounceVerifier.ResolveDefaultHarnessPath()
                : opts.BounceHarnessPath;
            var verifier = new SandboxedProcessBounceVerifier(bounceHarnessPath);
            bounceService = new PeerBounceService(
                bounceHttp!,
                verifier,
                primaryEndpoint,
                opts.BounceCriticEndpoint,
                compilerBounceEnabled: opts.CompilerBounceEnabled,
                maxRepairs: opts.BounceMaxRepairs);
        }

        using var app = GlacierServeApp.CreateBuilder()
            .UseHost(host)
            .UsePort(port)
            .Build();

        using var mediaService = CreateMediaService(opts);
        RegisterEndpoints(app, engine, modelName, sleepMemory, bounceService);
        if (mediaService != null)
        {
            app.MapOpenAiMediaEndpoints(mediaService);
            Console.WriteLine($"  • POST  http://{host}:{port}/v1/audio/speech (Glacier.Media Neural TTS)");
            Console.WriteLine($"  • GET   http://{host}:{port}/v1/media/capabilities");
        }

        using var cts = new CancellationTokenSource();
        Console.CancelKeyPress += (s, e) =>
        {
            e.Cancel = true;
            Console.WriteLine("\nShutting down Glacier.Serve...");
            cts.Cancel();
        };

        await app.StartAsync(cts.Token);

        Console.ForegroundColor = ConsoleColor.Green;
        Console.WriteLine($"[Ready] Glacier.Serve listening on http://{host}:{port} (Backend={engine.ActiveBackend}, KV={engine.KvPrecision.ToDisplayName()}, MaxSeqLen={engine.MaxSeqLen:N0}) (Press Ctrl+C to terminate)");
        Console.ResetColor();

        try
        {
            await Task.Delay(Timeout.Infinite, cts.Token);
        }
        catch (TaskCanceledException)
        {
        }

        Console.WriteLine("Server stopped cleanly.");
        return 0;
    }

    public static void PrintHelp()
    {
        Console.ForegroundColor = ConsoleColor.Cyan;
        Console.WriteLine("glacier serve - High-concurrency PagedAttention HTTP inference server");
        Console.ResetColor();
        Console.WriteLine();
        Console.WriteLine("Usage:");
        Console.WriteLine("  glacier serve <model.gguf> [options]");
        Console.WriteLine();
        Console.WriteLine("Options:");
        Console.WriteLine("  -p, --port <int>                     Port to listen on (default: 11434)");
        Console.WriteLine("  --host <string>                      Host address (default: 127.0.0.1)");
        Console.WriteLine("  --blocks <int>                       PagedAttention KV blocks (default: 1024)");
        Console.WriteLine("  -c, --max-seq-len <int>              Max sequence context length in tokens (default: blocks * 16)");
        Console.WriteLine("  -b, --batch-size <int>               Max concurrent sequences (default: 16)");
        Console.WriteLine("  --name <string>                      Model tag alias (default: filename without extension)");
        Console.WriteLine("  --kv-precision <auto|fp16|fp8|q8_0|q4_0|tq3|fp32> KV-cache precision (default: auto)");
        Console.WriteLine("  --prefill-precision <auto|fp16|sage2> Prefill attention precision (sage2 = SageAttention2++ INT8 dp4a)");
        Console.WriteLine("  --kv-tier <vram|ram-quest|horizon>   KV tiering mode (ram-quest = Quest+MFlashKV; horizon = HorizonKV 3-bit NVMe paging)");
        Console.WriteLine("  --lora-bank-size <int>               Bounded LRU hot-swap LoRA adapter bank capacity (default: 8)");
        Console.WriteLine("  --clasp / --no-clasp                 Enable training-free CLaSp layer-skip self-speculation");
        Console.WriteLine("  --clasp-keep-ratio <0.1..1.0>        Active layer ratio for CLaSp drafting (default: 0.5)");
        Console.WriteLine("  --eagle3-sidecar <path.gguf>         Optional P-EAGLE / EAGLE-3 draft head GGUF sidecar");
        Console.WriteLine("  --strixe2-dir <dir>                  Optional STRIXE2 2.25 bpw HTQ2 cold-expert directory");
        Console.WriteLine("  --modes-top-p <0..1>                 Optional MoDES normalized within-Top-K expert skipping threshold (0=off)");
        Console.WriteLine("  --moe-spec-budget <int>              Optional MoE-Spec verify-only distinct expert budget per layer (0=off)");
        Console.WriteLine("  --mtp-shortlist-rows <int>           Optional FR-Spec MTP draft vocabulary shortlist rows (e.g. 16384/32768)");
        Console.WriteLine("  --lora <[name=]path>                 Hot-load 0x41524F4C LoRA adapter (repeatable)");
        Console.WriteLine("  --max-think-tokens <auto|off|0|N>    Default reasoning <think> token budget (default: auto)");
        Console.WriteLine("  --sleep-memory / --no-sleep-memory   Enable/disable HOPE+MemEx sleep consolidation (default: on)");
        Console.WriteLine("  --sleep-budget <tokens>              Sleep memory context budget in tokens (default: 400)");
        Console.WriteLine("  --sleep-idle-seconds <int>           Idle seconds before Sleep consolidation (default: 300, 0=off)");
        Console.WriteLine("  --sleep-min-dreams <int>             Minimum dreams before auto-sleep triggers (default: 1)");
        Console.WriteLine("  --sleep-checkpoint <path>            Persist Sleep MoE expert weights on consolidation");
        Console.WriteLine("  --bounce / --no-bounce               Enable/disable co-hosted PeerBounce routes (default: on)");
        Console.WriteLine("  --bounce-primary <url>               Override PeerBounce primary endpoint (default: loopback)");
        Console.WriteLine("  --critic, --peer-critic <url>        Optional PeerBounce critic endpoint");
        Console.WriteLine("  --bounce-harness, --harness <path>   Optional EvaluationHarness executable for PeerBounce");
        Console.WriteLine("  --bounce-max-repairs <int>           Max PeerBounce repair passes (0-3, default: 2)");
        Console.WriteLine("  --compiler-bounce / --no-compiler-bounce Enable/disable sandboxed compiler verifier");
        Console.WriteLine("  --tts-model <dir|file|auto>          Enable POST /v1/audio/speech (Qwen3-TTS-12Hz-1.7B, Kokoro-82M, or KittenTTS; standalone supported)");
        Console.WriteLine("  --tts-voices <path>                  Override voices SafeTensors file for --tts-model");
        Console.WriteLine("  --tts-config <path>                  Override config.json file for --tts-model");
        Console.WriteLine("  --tts-reference-wav <path>           Default 3-15s reference WAV for Qwen3-TTS-Base zero-shot voice cloning");
        Console.WriteLine("  --tts-device <auto|cuda|hip|rocm|metal|cpu> Preferred device for Qwen3-TTS synthesis (default: auto)");
        Console.WriteLine("  --stt-model <path>                   Enable POST /v1/audio/transcriptions (Whisper GGUF/SafeTensors)");
        Console.WriteLine("  --image-model <path.gguf>            Enable POST /v1/images/generations (FLUX GGUF; standalone supported)");
        Console.WriteLine("  --image-vae <path.safetensors>       Optional FLUX VAE SafeTensors path for --image-model");
        Console.WriteLine("  --image-clip <path.safetensors>      Optional CLIP-L SafeTensors path for --image-model");
        Console.WriteLine("  --image-t5 <path.gguf>               Optional T5-XXL GGUF path for --image-model");
        Console.WriteLine("  --video-model <dir|path.gguf>        Enable POST /v1/videos/generations (LTX-2 dir or Wan 2.1 GGUF; standalone supported)");
        Console.WriteLine("  --video-vae <path>                   Optional Wan VAE SafeTensors path");
        Console.WriteLine("  --video-t5 <path.gguf>               Optional Wan T5-XXL GGUF path");
        Console.WriteLine("  --video-lora <path.safetensors>      Optional distilled LoRA fused during LTX-2 load");
        Console.WriteLine("  --video-quant <bf16|q8_0|q4_0>       LTX-2 weight slab precision (default: q4_0)");
        Console.WriteLine("  --media-device <auto|cuda|hip|rocm|cpu> Preferred device for native image/video serving (default: auto)");
    }
}

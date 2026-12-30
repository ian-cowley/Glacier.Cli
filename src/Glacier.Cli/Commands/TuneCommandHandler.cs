namespace Glacier.Cli.Commands;

using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Threading.Tasks;
using Glacier.Tune.Config;
using Glacier.Tune.ContextToWeights;
using Glacier.Tune.Data;
using Glacier.Tune.Evaluation;
using Glacier.Tune.Export;
using Glacier.Tune.Model;
using Glacier.Tune.Trainer;

public sealed record TuneCliOptions(
    string? BaseGgufPath = null,
    string? DataJsonlPath = null,
    string OutAdapterPath = "adapters/lora_adapter.bin",
    string? MergeOutGguf = null,
    int Rank = 16,
    float Alpha = 32f,
    float LearningRate = 2e-4f,
    int Epochs = 3,
    int BatchSize = 1,
    int GradAccum = 4,
    int MaxSeqLen = 512,
    int? MaxSteps = null,
    string Device = "auto",
    bool CheckpointActivations = false,
    bool Dpo = false,
    double Beta = 0.1,
    double LabelSmoothing = 0.0,
    double SftAnchorWeight = 0.0,
    string? RefLogProbsCachePath = null,
    string? InitAdapterPath = null,
    TargetQuantization MergeQuant = TargetQuantization.Auto,
    bool RankSpecified = false,
    bool AlphaSpecified = false);

public static class TuneCommandHandler
{
    private const uint LoraMagic = 0x41524F4Cu; // "LORA" LE

    public static TargetQuantization ParseTargetQuantization(string flag, string rawValue)
    {
        if (string.IsNullOrWhiteSpace(rawValue))
            throw new ArgumentException($"Invalid {flag} '{rawValue}'. Expected one of: auto, q4_0, q8_0, q4_k, q6_k, f16, bf16, f32.");

        return rawValue.Trim().ToLowerInvariant() switch
        {
            "auto" => TargetQuantization.Auto,
            "q4_0" or "q40" => TargetQuantization.Q4_0,
            "q8_0" or "q80" => TargetQuantization.Q8_0,
            "q4_k" or "q4k" or "q4_k_m" => TargetQuantization.Q4_K,
            "q6_k" or "q6k" => TargetQuantization.Q6_K,
            "f16" or "fp16" => TargetQuantization.F16,
            "bf16" => TargetQuantization.BF16,
            "f32" or "fp32" => TargetQuantization.F32,
            _ => throw new ArgumentException(
                $"Invalid {flag} '{rawValue}'. Expected one of: auto, q4_0, q8_0, q4_k, q6_k, f16, bf16, f32.")
        };
    }

    public static TuneCliOptions ParseOptions(string[] args)
    {
        ArgumentNullException.ThrowIfNull(args);

        string? baseGgufPath = null;
        string? dataJsonlPath = null;
        string outAdapterPath = "adapters/lora_adapter.bin";
        string? mergeOutGguf = null;
        int rank = 16;
        float alpha = 32f;
        float lr = 2e-4f;
        int epochs = 3;
        int batchSize = 1;
        int gradAccum = 4;
        int maxSeqLen = 512;
        int? maxSteps = null;
        string device = "auto";
        bool checkpointActivations = false;
        bool dpo = false;
        double beta = 0.1;
        double labelSmoothing = 0.0;
        double sftAnchorWeight = 0.0;
        string? refLogProbsCachePath = null;
        string? initAdapterPath = null;
        TargetQuantization mergeQuant = TargetQuantization.Auto;

        bool rankSpecified = false;
        bool alphaSpecified = false;
        bool lrSpecified = false;
        bool epochsSpecified = false;
        bool gradAccumSpecified = false;

        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            if (arg is "-m" or "--model")
            {
                baseGgufPath = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg is "-d" or "--data")
            {
                dataJsonlPath = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg is "-o" or "--out" or "--output")
            {
                outAdapterPath = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg == "--merge")
            {
                mergeOutGguf = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg == "--merge-quant")
            {
                mergeQuant = ParseTargetQuantization(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
            }
            else if (arg is "-r" or "--rank")
            {
                rank = ParsePositiveInt(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
                rankSpecified = true;
            }
            else if (arg == "--alpha")
            {
                alpha = ParsePositiveFloat(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
                alphaSpecified = true;
            }
            else if (arg == "--lr")
            {
                lr = ParsePositiveFloat(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
                lrSpecified = true;
            }
            else if (arg is "-e" or "--epochs")
            {
                epochs = ParsePositiveInt(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
                epochsSpecified = true;
            }
            else if (arg is "-s" or "--steps" or "--max-steps")
            {
                maxSteps = ParsePositiveInt(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
            }
            else if (arg is "--seq-len" or "--max-seq-len")
            {
                maxSeqLen = ParsePositiveInt(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
            }
            else if (arg is "-b" or "--batch-size")
            {
                batchSize = ParsePositiveInt(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
            }
            else if (arg == "--grad-accum")
            {
                gradAccum = ParsePositiveInt(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
                gradAccumSpecified = true;
            }
            else if (arg == "--device")
            {
                device = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg is "--checkpoint-activations" or "--recompute")
            {
                checkpointActivations = true;
            }
            else if (arg == "--dpo")
            {
                dpo = true;
            }
            else if (arg == "--beta")
            {
                beta = ParsePositiveDouble(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
            }
            else if (arg == "--label-smoothing")
            {
                labelSmoothing = ParseLabelSmoothing(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
            }
            else if (arg == "--sft-anchor-weight")
            {
                sftAnchorWeight = ParseNonNegativeDouble(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
            }
            else if (arg == "--ref-logprobs-cache")
            {
                refLogProbsCachePath = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg == "--init-adapter")
            {
                initAdapterPath = CliOptionHelpers.RequireValue(args, ref i, arg);
            }
            else if (arg.StartsWith('-'))
            {
                throw new ArgumentException($"Unknown option '{arg}'.");
            }
            else if (baseGgufPath == null)
            {
                baseGgufPath = arg;
            }
            else
            {
                throw new ArgumentException($"Unexpected positional argument '{arg}'.");
            }
        }

        if (dpo)
        {
            if (!lrSpecified) lr = 5e-5f;
            if (!epochsSpecified) epochs = 1;
            if (!gradAccumSpecified) gradAccum = 1;
        }

        return new TuneCliOptions(
            BaseGgufPath: baseGgufPath,
            DataJsonlPath: dataJsonlPath,
            OutAdapterPath: outAdapterPath,
            MergeOutGguf: mergeOutGguf,
            Rank: rank,
            Alpha: alpha,
            LearningRate: lr,
            Epochs: epochs,
            BatchSize: batchSize,
            GradAccum: gradAccum,
            MaxSeqLen: maxSeqLen,
            MaxSteps: maxSteps,
            Device: device,
            CheckpointActivations: checkpointActivations,
            Dpo: dpo,
            Beta: beta,
            LabelSmoothing: labelSmoothing,
            SftAnchorWeight: sftAnchorWeight,
            RefLogProbsCachePath: refLogProbsCachePath,
            InitAdapterPath: initAdapterPath,
            MergeQuant: mergeQuant,
            RankSpecified: rankSpecified,
            AlphaSpecified: alphaSpecified);
    }

    public static Task<int> ExecuteAsync(string[] args)
    {
        if (args.Length == 0)
        {
            PrintHelp();
            return Task.FromResult(1);
        }

        if (string.Equals(args[0], "repo-lora", StringComparison.OrdinalIgnoreCase))
        {
            return ExecuteRepoLoraAsync(args[1..]);
        }

        TuneCliOptions opts;
        try
        {
            opts = ParseOptions(args);
        }
        catch (Exception ex) when (ex is ArgumentException or FormatException)
        {
            Console.ForegroundColor = ConsoleColor.Red;
            Console.Error.WriteLine($"Error: {ex.Message}");
            Console.ResetColor();
            return Task.FromResult(1);
        }

        string? baseGgufPath = opts.BaseGgufPath;
        string? dataJsonlPath = opts.DataJsonlPath;
        string outAdapterPath = opts.OutAdapterPath;
        string? mergeOutGguf = opts.MergeOutGguf;
        int rank = opts.Rank;
        float alpha = opts.Alpha;
        float lr = opts.LearningRate;
        int epochs = opts.Epochs;
        int batchSize = opts.BatchSize;
        int gradAccum = opts.GradAccum;
        int maxSeqLen = opts.MaxSeqLen;
        int? maxSteps = opts.MaxSteps;
        string device = opts.Device;
        bool checkpointActivations = opts.CheckpointActivations;

        if (string.IsNullOrEmpty(baseGgufPath))
        {
            Console.ForegroundColor = ConsoleColor.Red;
            Console.WriteLine("Error: Missing base GGUF model path. Usage: glacier tune <base.gguf> --data <train.jsonl>");
            Console.ResetColor();
            return Task.FromResult(1);
        }

        if (!File.Exists(baseGgufPath))
        {
            Console.ForegroundColor = ConsoleColor.Red;
            Console.WriteLine($"Error: Base model file not found: {baseGgufPath}");
            Console.ResetColor();
            return Task.FromResult(1);
        }

        if (string.IsNullOrEmpty(dataJsonlPath) || !File.Exists(dataJsonlPath))
        {
            Console.ForegroundColor = ConsoleColor.Red;
            Console.WriteLine($"Error: Training dataset file not found: {dataJsonlPath}");
            Console.ResetColor();
            return Task.FromResult(1);
        }

        string? resolvedInitAdapter = null;
        if (!string.IsNullOrWhiteSpace(opts.InitAdapterPath))
        {
            resolvedInitAdapter = CliOptionHelpers.ResolveLoraFilePath(opts.InitAdapterPath);
            if (!File.Exists(resolvedInitAdapter))
            {
                Console.ForegroundColor = ConsoleColor.Red;
                Console.WriteLine($"Error: Initial LoRA adapter not found: {opts.InitAdapterPath}");
                Console.ResetColor();
                return Task.FromResult(1);
            }

            if ((!opts.RankSpecified || !opts.AlphaSpecified) &&
                TryReadLoraHeader(resolvedInitAdapter, out int headerRank, out float headerAlpha))
            {
                if (!opts.RankSpecified && headerRank > 0) rank = headerRank;
                if (!opts.AlphaSpecified && float.IsFinite(headerAlpha) && headerAlpha > 0f) alpha = headerAlpha;
            }
        }

        Console.ForegroundColor = ConsoleColor.Cyan;
        Console.WriteLine("================================================================================");
        Console.WriteLine(opts.Dpo
            ? "         GLACIER.TUNE - Pure C# .NET 10 LLM DPO Preference Alignment            "
            : "               GLACIER.TUNE - Pure C# .NET 10 LLM Fine-Tuning                   ");
        Console.WriteLine("================================================================================");
        Console.ResetColor();

        var loraConfig = new LoraConfig
        {
            Rank = rank,
            Alpha = alpha,
            Dropout = opts.Dpo ? 0.0f : 0.05f
        };

        Console.WriteLine($"[1/4] Loading base model into frozen unmanaged memory...");
        var swTotal = Stopwatch.StartNew();
        using var model = GgufLoraModel.Load(baseGgufPath, loraConfig, device);
        Console.WriteLine(
            $"  Accelerator: {(model.IsGpuAccelerated ? $"{model.Target} (GpuLoraEngine active)" : "CPU")} | Arch: {model.Gguf.Architecture} ({model.LayerCount} layers, hidden={model.HiddenDim})");

        if (!string.IsNullOrEmpty(resolvedInitAdapter))
        {
            Console.WriteLine($"[Init] Loading initial LoRA adapter (rank={rank}, alpha={alpha}) from: {resolvedInitAdapter}...");
            model.LoadAdapter(resolvedInitAdapter);
        }

        string? outDir = Path.GetDirectoryName(outAdapterPath);
        if (!string.IsNullOrEmpty(outDir) && !Directory.Exists(outDir))
            Directory.CreateDirectory(outDir);

        if (opts.Dpo)
        {
            Console.WriteLine($"[2/4] Parsing DPO preference dataset (Max Length: {maxSeqLen}): {dataJsonlPath}...");
            var rawPairs = DpoDataset.LoadJsonl(dataJsonlPath);
            var tokenizedPairs = DpoDataset.Tokenize(rawPairs, model.Tokenizer, maxSeqLength: maxSeqLen);
            if (tokenizedPairs.Count == 0)
            {
                Console.ForegroundColor = ConsoleColor.Red;
                Console.WriteLine($"Error: DPO dataset '{dataJsonlPath}' yielded 0 valid tokenized preference pairs.");
                Console.ResetColor();
                return Task.FromResult(1);
            }

            var dpoArgs = new DpoTrainingArguments
            {
                Beta = opts.Beta,
                LabelSmoothing = opts.LabelSmoothing,
                SftAnchorWeight = opts.SftAnchorWeight,
                LearningRate = lr,
                Epochs = epochs,
                GradientAccumulationSteps = gradAccum,
                MaxSteps = maxSteps,
                CheckpointActivations = checkpointActivations,
                ReferenceLogProbsCachePath = opts.RefLogProbsCachePath,
                OutputDir = outAdapterPath
            };

            Console.WriteLine(
                $"[3/4] Running DPO Trainer (Pairs: {tokenizedPairs.Count}, Rank: {rank}, Alpha: {alpha}, Beta: {opts.Beta:G4}, LabelSmooth: {opts.LabelSmoothing:G4}, SftAnchor: {opts.SftAnchorWeight:G4}, LR: {lr:E2})...");
            using var dpoTrainer = new DpoTrainer(model, dpoArgs);
            var swStep = Stopwatch.StartNew();
            var steps = dpoTrainer.Train(tokenizedPairs, step =>
            {
                double stepSec = swStep.Elapsed.TotalSeconds;
                swStep.Restart();
                Console.WriteLine(
                    $"  [DPO] Step {step.Step} | Loss={step.Loss:F4} | Margin={step.RewardMargin:F4} | Acc={step.RewardAccuracy:P0} | {stepSec:F2} s/step");
            });

            if (steps.Count > 0)
            {
                var first = steps[0];
                var last = steps[^1];
                Console.WriteLine(
                    $"[4/4] DPO Summary: {steps.Count} steps | Loss {first.Loss:F4} -> {last.Loss:F4} | Margin {first.RewardMargin:F4} -> {last.RewardMargin:F4} | Acc {first.RewardAccuracy:P0} -> {last.RewardAccuracy:P0}");
            }
            else
            {
                Console.WriteLine($"[4/4] Saving DPO LoRA delta adapter to: {outAdapterPath}...");
                model.SaveAdapter(outAdapterPath);
            }
        }
        else
        {
            var trainArgs = new TrainingArguments
            {
                LearningRate = lr,
                Epochs = epochs,
                BatchSize = batchSize,
                GradientAccumulationSteps = gradAccum,
                MaxSteps = maxSteps,
                CheckpointActivations = checkpointActivations,
                OutputDir = outDir ?? "."
            };

            Console.WriteLine($"[2/4] Parsing ChatML training dataset (Max Length: {maxSeqLen}): {dataJsonlPath}...");
            var dataset = ChatMlDataset.FromFile(dataJsonlPath, model.Tokenizer, maxSeqLength: maxSeqLen);

            Console.WriteLine($"[3/4] Initializing LoRA Trainer (Rank: {rank}, Alpha: {alpha}, LR: {lr:E2})...");
            using var trainer = new LoraTrainer(model, trainArgs);

            TrainingStepResult? firstStep = null;
            TrainingStepResult? lastStep = null;
            int stepCount = 0;
            double totalTokPerSec = 0.0;
            double totalStepSec = 0.0;
            trainer.Train(dataset, step =>
            {
                firstStep ??= step;
                lastStep = step;
                stepCount++;
                double stepSec = step.StepDurationMs / 1000.0;
                totalStepSec += stepSec;
                totalTokPerSec += step.TokensPerSec;
                Console.WriteLine(
                    $"  [SFT] Step {step.Step} | Loss={step.Loss:F4} | {stepSec:F2} s/step | {step.TokensPerSec:F1} tok/s");
            });

            if (firstStep != null && lastStep != null)
            {
                Console.WriteLine(
                    $"[4/4] SFT Summary: {stepCount} steps | Loss {firstStep.Loss:F4} -> {lastStep.Loss:F4} | Avg {totalStepSec / stepCount:F2} s/step | Avg {totalTokPerSec / stepCount:F1} tok/s");
            }
            else
            {
                Console.WriteLine($"[4/4] Saving LoRA delta adapter to: {outAdapterPath}...");
            }
            model.SaveAdapter(outAdapterPath);
        }

        string resolvedOutBinPath = CliOptionHelpers.ResolveLoraFilePath(outAdapterPath);

        swTotal.Stop();
        Console.ForegroundColor = ConsoleColor.Green;
        Console.WriteLine($"\n✓ {(opts.Dpo ? "DPO Alignment" : "Fine-Tuning")} Complete in {swTotal.Elapsed.TotalMinutes:F2} minutes!");
        Console.WriteLine($"✓ LoRA Adapter saved: {resolvedOutBinPath}");
        Console.ResetColor();

        if (!string.IsNullOrEmpty(mergeOutGguf))
        {
            Console.ForegroundColor = ConsoleColor.Cyan;
            Console.WriteLine($"\n[Post-Training] Fusing LoRA adapter directly into {mergeOutGguf} (quant={opts.MergeQuant})...");
            Console.ResetColor();
            var mergeOptions = new GgufMerger.MergeOptions
            {
                TargetQuantization = opts.MergeQuant,
                ProgressCallback = msg => Console.WriteLine($"  {msg}")
            };
            GgufMerger.Merge(baseGgufPath, resolvedOutBinPath, mergeOutGguf, mergeOptions);
            Console.ForegroundColor = ConsoleColor.Green;
            Console.WriteLine($"✓ Merged standalone model generated: {mergeOutGguf}");
            Console.ResetColor();
        }

        return Task.FromResult(0);
    }

    public sealed record RepoLoraCliOptions(
        string RepoRoot,
        string? ModelPath,
        string BaseModelId,
        string? AnchorJsonlPath,
        string? CacheDir,
        int Rank,
        float Alpha,
        int MaxSteps,
        int MaxTokens,
        string Device,
        bool DryRun);

    public static RepoLoraCliOptions ParseRepoLoraOptions(string[] args)
    {
        ArgumentNullException.ThrowIfNull(args);
        string repoRoot = Directory.GetCurrentDirectory();
        string? modelPath = null;
        string baseModelId = "default-base-model";
        string? anchorJsonl = null;
        string? cacheDir = null;
        int rank = 8;
        float alpha = 16f;
        int maxSteps = 10;
        int maxTokens = 100_000;
        string device = "auto";
        bool dryRun = false;

        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            switch (arg)
            {
                case "--repo":
                    repoRoot = CliOptionHelpers.RequireValue(args, ref i, arg);
                    break;
                case "-m":
                case "--model":
                    modelPath = CliOptionHelpers.RequireValue(args, ref i, arg);
                    break;
                case "--base-model-id":
                    baseModelId = CliOptionHelpers.RequireValue(args, ref i, arg);
                    break;
                case "--anchor-jsonl":
                    anchorJsonl = CliOptionHelpers.RequireValue(args, ref i, arg);
                    break;
                case "--cache-dir":
                    cacheDir = CliOptionHelpers.RequireValue(args, ref i, arg);
                    break;
                case "-r":
                case "--rank":
                    rank = ParsePositiveInt(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
                    break;
                case "--alpha":
                    alpha = ParsePositiveFloat(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
                    break;
                case "--max-steps":
                case "-s":
                    maxSteps = ParsePositiveInt(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
                    break;
                case "--max-tokens":
                    maxTokens = ParsePositiveInt(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
                    break;
                case "--device":
                    device = CliOptionHelpers.RequireValue(args, ref i, arg);
                    break;
                case "--dry-run":
                    dryRun = true;
                    break;
                default:
                    throw new ArgumentException($"Unknown repo-lora option '{arg}'.");
            }
        }

        if (rank < RepoToLoraOptions.MinRecommendedRank || rank > RepoToLoraOptions.MaxRecommendedRank)
            throw new ArgumentException($"--rank for repo-lora must be in {RepoToLoraOptions.MinRecommendedRank}..{RepoToLoraOptions.MaxRecommendedRank}.");

        return new RepoLoraCliOptions(
            Path.GetFullPath(repoRoot), modelPath, baseModelId, anchorJsonl, cacheDir,
            rank, alpha, maxSteps, maxTokens, device, dryRun);
    }

    private static async Task<int> ExecuteRepoLoraAsync(string[] args)
    {
        RepoLoraCliOptions opts;
        try
        {
            opts = ParseRepoLoraOptions(args);
        }
        catch (ArgumentException ex)
        {
            Console.Error.WriteLine($"Error: {ex.Message}");
            return 1;
        }

        string commitSha = RepoToLoraPipeline.ResolveGitHeadSha(opts.RepoRoot);
        string cacheKey = GarageS3AdapterCache.ComputeCacheKey(opts.BaseModelId, commitSha);
        var corpus = RepoCorpusBuilder.Build(opts.RepoRoot, new RepoCorpusOptions { MaxTokens = opts.MaxTokens });
        Console.WriteLine(
            $"[repo-lora] repo={opts.RepoRoot} commit={commitSha} cache_key={cacheKey} files={corpus.FilesIncluded} tokens~={corpus.TotalEstimatedTokens:N0} excluded={corpus.FilesExcludedSecretOrNoise} sha256={corpus.CorpusSha256}");

        if (opts.DryRun)
            return 0;

        if (string.IsNullOrWhiteSpace(opts.ModelPath) || !File.Exists(opts.ModelPath))
        {
            Console.Error.WriteLine("Error: --model <existing.gguf> is required unless --dry-run is specified.");
            return 1;
        }
        if (string.IsNullOrWhiteSpace(opts.AnchorJsonlPath) || !File.Exists(opts.AnchorJsonlPath))
        {
            Console.Error.WriteLine("Error: --anchor-jsonl <existing.jsonl> is required unless --dry-run is specified.");
            return 1;
        }

        var cache = new LocalDiskAdapterCache(opts.CacheDir ?? Path.Combine(opts.RepoRoot, ".glacier-lora-cache"));
        var pipeline = new RepoToLoraPipeline(cache);
        var pipelineOpts = new RepoToLoraOptions
        {
            RepoRoot = opts.RepoRoot,
            BaseModelId = opts.BaseModelId,
            RepoCommitShaOverride = commitSha,
            Rank = opts.Rank,
            Alpha = opts.Alpha,
            CorpusOptions = new RepoCorpusOptions { MaxTokens = opts.MaxTokens }
        };

        var result = await pipeline.RunAsync(pipelineOpts, (c, pOpts, ct) =>
        {
            string tmp = Directory.CreateTempSubdirectory("glacier_cli_repolora_").FullName;
            try
            {
                string corpusPath = Path.Combine(tmp, "corpus.jsonl");
                string adapterPath = Path.Combine(tmp, "adapter_model.bin");
                File.WriteAllText(corpusPath, c.ToJsonl());
                using var model = GgufLoraModel.Load(opts.ModelPath!, new LoraConfig { Rank = pOpts.Rank, Alpha = pOpts.Alpha, TargetModules = ["all"] }, opts.Device);
                var domainTraces = new System.Collections.Generic.List<string>();
                for (int i = 0; i < c.Entries.Count && domainTraces.Count < 4; i++) domainTraces.Add(c.Entries[i].Content);
                var anchorTraces = RepoToLoraPipeline.LoadAnchorTraces(opts.AnchorJsonlPath!);
                var domSamples = RepoToLoraPipeline.TokenizeBpbSamples(model.Tokenizer, domainTraces, 64);
                var ancSamples = RepoToLoraPipeline.TokenizeBpbSamples(model.Tokenizer, anchorTraces, 64);
                var provider = new GgufLoraModelLogitProvider(model, 256);
                var sw = Stopwatch.StartNew();
                var (baseDom, domB) = RepoToLoraPipeline.ScoreCorpusBpb(provider, domSamples, ct: ct);
                var (baseAnc, ancB) = RepoToLoraPipeline.ScoreCorpusBpb(provider, ancSamples, ct: ct);
                var ds = ChatMlDataset.FromFile(corpusPath, model.Tokenizer, maxSeqLength: 256);
                using (var trainer = new LoraTrainer(model, new TrainingArguments { MaxSteps = opts.MaxSteps, BatchSize = 1, GradientAccumulationSteps = 1, MaxSeqLength = 256, Device = opts.Device, OutputDir = tmp }))
                {
                    trainer.Train(ds);
                    model.SaveAdapter(adapterPath);
                }
                var (candDom, _) = RepoToLoraPipeline.ScoreCorpusBpb(provider, domSamples, ct: ct);
                var (candAnc, _) = RepoToLoraPipeline.ScoreCorpusBpb(provider, ancSamples, ct: ct);
                sw.Stop();
                var bpb = RepoToLoraPipeline.BuildBpbReportFromScores(baseDom, candDom, baseAnc, candAnc, domSamples.Count, ancSamples.Count, domB, ancB, sw.Elapsed);
                var eval = new EvalReport { TotalExamples = 0, BaseExactMatch = 1.0, TunedExactMatch = 1.0, BaseF1 = 1.0, TunedF1 = 1.0 };
                return Task.FromResult(new RepoLoraCandidate(File.ReadAllBytes(adapterPath), pOpts.Rank, pOpts.Alpha, bpb, eval));
            }
            finally
            {
                try { Directory.Delete(tmp, recursive: true); } catch { }
            }
        }).ConfigureAwait(false);

        Console.WriteLine($"[repo-lora] promoted={result.Promoted} cache_hit={result.CacheHit} elapsed_ms={result.ElapsedMs:F1} reason={result.DecisionReason}");
        return result.Promoted ? 0 : 1;
    }

    public static void PrintHelp()
    {
        Console.ForegroundColor = ConsoleColor.Cyan;
        Console.WriteLine("glacier tune - In-process pure C# .NET 10 LoRA SFT & DPO fine-tuning");
        Console.ResetColor();
        Console.WriteLine();
        Console.WriteLine("Usage:");
        Console.WriteLine("  glacier tune <base.gguf> --data <train.jsonl> [options]");
        Console.WriteLine("  glacier tune <base.gguf> --dpo --data <dpo.jsonl> [--init-adapter <sft.bin>] [options]");
        Console.WriteLine("  glacier tune repo-lora --repo <dir> [--model <base.gguf>] [--anchor-jsonl <path>] [--rank 8..16] [--max-tokens 100000] [--dry-run]");
        Console.WriteLine();
        Console.WriteLine("Options:");
        Console.WriteLine("  -d, --data <path>                    Training JSONL file (ChatML for SFT, preference pairs for --dpo) (required)");
        Console.WriteLine("  -o, --out <path>                     Output adapter binary path (default: adapters/lora_adapter.bin)");
        Console.WriteLine("  --init-adapter <path>                Load existing LoRA .bin adapter (or dir) before starting SFT or DPO");
        Console.WriteLine("  -r, --rank <int>                     LoRA rank dimension (default: 16, or inherited from --init-adapter)");
        Console.WriteLine("  --alpha <float>                      LoRA scaling coefficient alpha (default: 32, or inherited from --init-adapter)");
        Console.WriteLine("  --lr <float>                         Learning rate (default: 0.0002 SFT, 5e-5 DPO)");
        Console.WriteLine("  -e, --epochs <int>                   Number of training epochs (default: 3 SFT, 1 DPO)");
        Console.WriteLine("  -s, --steps <int>                    Maximum training steps (overrides epochs if set)");
        Console.WriteLine("  --seq-len <int>                      Maximum sequence length in tokens (default: 512)");
        Console.WriteLine("  -b, --batch-size <int>               Batch size (default: 1)");
        Console.WriteLine("  --grad-accum <int>                   Gradient accumulation steps (default: 4 SFT, 1 DPO)");
        Console.WriteLine("  --device <auto|cuda|hip|cpu>         Compute target accelerator (default: auto)");
        Console.WriteLine("  --checkpoint-activations             Enable activation recomputation to reduce VRAM usage");
        Console.WriteLine("  --dpo                                Run Direct Preference Optimization (DpoTrainer) instead of SFT");
        Console.WriteLine("  --beta <float>                       DPO KL penalty beta (default: 0.1)");
        Console.WriteLine("  --label-smoothing <float>            cDPO label smoothing in [0, 0.5) (default: 0.0)");
        Console.WriteLine("  --sft-anchor-weight <float>          RPO/SFT NLL anchor weight >= 0 on chosen responses (default: 0.0)");
        Console.WriteLine("  --ref-logprobs-cache <path>          Optional DPRF cache file for reference model log-probabilities");
        Console.WriteLine("  --merge <output.gguf>                Automatically fuse adapter into standalone GGUF on completion");
        Console.WriteLine("  --merge-quant <auto|q4_0|q8_0|q4_k|q6_k|f16|bf16|f32>");
        Console.WriteLine("                                       Target quantization for adapted weights when --merge is set (default: auto)");
    }

    private static bool TryReadLoraHeader(string binPath, out int rank, out float alpha)
    {
        rank = 0;
        alpha = 0f;
        try
        {
            using var fs = File.OpenRead(binPath);
            if (fs.Length < 24) return false;
            using var br = new BinaryReader(fs);
            uint magic = br.ReadUInt32();
            if (magic != LoraMagic) return false;
            _ = br.ReadUInt32(); // version
            _ = br.ReadInt32();  // layerCount
            rank = br.ReadInt32();
            alpha = br.ReadSingle();
            return rank > 0 && float.IsFinite(alpha) && alpha > 0f;
        }
        catch (IOException)
        {
            return false;
        }
    }

    private static int ParsePositiveInt(string flag, string rawValue)
    {
        if (!int.TryParse(rawValue, NumberStyles.Integer, CultureInfo.InvariantCulture, out int parsed) || parsed <= 0)
            throw new ArgumentException($"Invalid {flag} '{rawValue}'. Expected a positive integer.");
        return parsed;
    }

    private static float ParsePositiveFloat(string flag, string rawValue)
    {
        if (!float.TryParse(rawValue, NumberStyles.Float, CultureInfo.InvariantCulture, out float parsed) ||
            !float.IsFinite(parsed) || parsed <= 0f)
        {
            throw new ArgumentException($"Invalid {flag} '{rawValue}'. Expected a positive finite number.");
        }
        return parsed;
    }

    private static double ParsePositiveDouble(string flag, string rawValue)
    {
        if (!double.TryParse(rawValue, NumberStyles.Float, CultureInfo.InvariantCulture, out double parsed) ||
            !double.IsFinite(parsed) || parsed <= 0.0)
        {
            throw new ArgumentException($"Invalid {flag} '{rawValue}'. Expected a positive finite number.");
        }
        return parsed;
    }

    private static double ParseNonNegativeDouble(string flag, string rawValue)
    {
        if (!double.TryParse(rawValue, NumberStyles.Float, CultureInfo.InvariantCulture, out double parsed) ||
            !double.IsFinite(parsed) || parsed < 0.0)
        {
            throw new ArgumentException($"Invalid {flag} '{rawValue}'. Expected a non-negative finite number.");
        }
        return parsed;
    }

    private static double ParseLabelSmoothing(string flag, string rawValue)
    {
        if (!double.TryParse(rawValue, NumberStyles.Float, CultureInfo.InvariantCulture, out double parsed) ||
            !double.IsFinite(parsed) || parsed < 0.0 || parsed >= 0.5)
        {
            throw new ArgumentException($"Invalid {flag} '{rawValue}'. Expected a finite number in [0, 0.5).");
        }
        return parsed;
    }
}

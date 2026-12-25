namespace Glacier.Cli.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Threading.Tasks;
using Glacier.Cli.Commands;
using Glacier.Inference.Gguf;
using Glacier.Tune.Export;
using Xunit;

[Collection("ConsoleTests")]
public class TuneDpoCliTests
{
    [Fact]
    public void TuneParseOptions_DpoDefaultsAndAllFlags_ParsedCorrectly()
    {
        var defaults = TuneCommandHandler.ParseOptions([
            "model.gguf",
            "--dpo",
            "--data", "dpo.jsonl"
        ]);

        Assert.True(defaults.Dpo);
        Assert.Equal("model.gguf", defaults.BaseGgufPath);
        Assert.Equal("dpo.jsonl", defaults.DataJsonlPath);
        Assert.Equal(0.1, defaults.Beta, precision: 6);
        Assert.Equal(0.0, defaults.LabelSmoothing, precision: 6);
        Assert.Equal(0.0, defaults.SftAnchorWeight, precision: 6);
        Assert.Equal(5e-5f, defaults.LearningRate);
        Assert.Equal(1, defaults.Epochs);
        Assert.Equal(1, defaults.GradAccum);
        Assert.Null(defaults.RefLogProbsCachePath);
        Assert.Null(defaults.InitAdapterPath);
        Assert.Equal(TargetQuantization.Auto, defaults.MergeQuant);
        Assert.False(defaults.RankSpecified);
        Assert.False(defaults.AlphaSpecified);

        var full = TuneCommandHandler.ParseOptions([
            "-m", "lfm3.gguf",
            "--dpo",
            "-d", "dpo.jsonl",
            "-o", "out/dpo.bin",
            "--init-adapter", "out/sft.bin",
            "-r", "8",
            "--alpha", "16",
            "--lr", "0.0001",
            "-e", "2",
            "--grad-accum", "4",
            "--steps", "20",
            "--seq-len", "1024",
            "--beta", "0.25",
            "--label-smoothing", "0.05",
            "--sft-anchor-weight", "0.15",
            "--ref-logprobs-cache", "cache/ref.dprf",
            "--merge", "out/merged.gguf",
            "--merge-quant", "q4_0",
            "--checkpoint-activations",
            "--device", "cpu"
        ]);

        Assert.True(full.Dpo);
        Assert.Equal("lfm3.gguf", full.BaseGgufPath);
        Assert.Equal("dpo.jsonl", full.DataJsonlPath);
        Assert.Equal("out/dpo.bin", full.OutAdapterPath);
        Assert.Equal("out/sft.bin", full.InitAdapterPath);
        Assert.Equal(8, full.Rank);
        Assert.Equal(16f, full.Alpha);
        Assert.True(full.RankSpecified);
        Assert.True(full.AlphaSpecified);
        Assert.Equal(1e-4f, full.LearningRate);
        Assert.Equal(2, full.Epochs);
        Assert.Equal(4, full.GradAccum);
        Assert.Equal(20, full.MaxSteps);
        Assert.Equal(1024, full.MaxSeqLen);
        Assert.Equal(0.25, full.Beta, precision: 6);
        Assert.Equal(0.05, full.LabelSmoothing, precision: 6);
        Assert.Equal(0.15, full.SftAnchorWeight, precision: 6);
        Assert.Equal("cache/ref.dprf", full.RefLogProbsCachePath);
        Assert.Equal("out/merged.gguf", full.MergeOutGguf);
        Assert.Equal(TargetQuantization.Q4_0, full.MergeQuant);
        Assert.True(full.CheckpointActivations);
        Assert.Equal("cpu", full.Device);
    }

    [Theory]
    [InlineData("--beta", "0")]
    [InlineData("--beta", "-0.1")]
    [InlineData("--beta", "NaN")]
    [InlineData("--label-smoothing", "-0.01")]
    [InlineData("--label-smoothing", "0.5")]
    [InlineData("--label-smoothing", "0.9")]
    [InlineData("--sft-anchor-weight", "-0.05")]
    [InlineData("--sft-anchor-weight", "Infinity")]
    [InlineData("--merge-quant", "q2_k")]
    public void TuneParseOptions_InvalidDpoOrQuantValues_ThrowsArgumentException(string flag, string badVal)
    {
        Assert.Throws<ArgumentException>(() => TuneCommandHandler.ParseOptions([
            "model.gguf", "--dpo", "--data", "dpo.jsonl", flag, badVal
        ]));
    }

    [Theory]
    [InlineData("auto", TargetQuantization.Auto)]
    [InlineData("q4_0", TargetQuantization.Q4_0)]
    [InlineData("Q8_0", TargetQuantization.Q8_0)]
    [InlineData("q4_k", TargetQuantization.Q4_K)]
    [InlineData("q6_k", TargetQuantization.Q6_K)]
    [InlineData("f16", TargetQuantization.F16)]
    [InlineData("bf16", TargetQuantization.BF16)]
    [InlineData("f32", TargetQuantization.F32)]
    public void MergeParseOptions_QuantFlag_ParsesAllSupportedTypes(string rawQuant, TargetQuantization expected)
    {
        var opts = MergeCommandHandler.ParseOptions(["base.gguf", "adapter.bin", "out.gguf", "--quant", rawQuant]);
        Assert.Equal(expected, opts.Quantization);
        Assert.Equal("base.gguf", opts.BaseGguf);
        Assert.Equal("adapter.bin", opts.AdapterBin);
        Assert.Equal("out.gguf", opts.OutputGguf);
    }

    [Fact]
    public void PrintHelp_TuneAndMerge_DocumentDpoInitAdapterAndMergeQuantFlags()
    {
        var sw = new StringWriter();
        var origOut = Console.Out;
        Console.SetOut(sw);
        try
        {
            TuneCommandHandler.PrintHelp();
            string tuneHelp = sw.ToString();
            Assert.Contains("--dpo", tuneHelp);
            Assert.Contains("--beta", tuneHelp);
            Assert.Contains("--label-smoothing", tuneHelp);
            Assert.Contains("--sft-anchor-weight", tuneHelp);
            Assert.Contains("--ref-logprobs-cache", tuneHelp);
            Assert.Contains("--init-adapter", tuneHelp);
            Assert.Contains("--merge-quant", tuneHelp);

            sw.GetStringBuilder().Clear();
            MergeCommandHandler.PrintHelp();
            string mergeHelp = sw.ToString();
            Assert.Contains("--quant", mergeHelp);
            Assert.Contains("q4_0", mergeHelp);
            Assert.Contains("q8_0", mergeHelp);
        }
        finally
        {
            Console.SetOut(origOut);
        }
    }

    [Fact]
    public async Task TuneExecute_MissingInitAdapter_FailsFastWithExitCodeOne()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"glacier_cli_init_missing_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        string fakeModel = Path.Combine(tempDir, "model.gguf");
        string fakeData = Path.Combine(tempDir, "dpo.jsonl");
        await File.WriteAllBytesAsync(fakeModel, "GGUF"u8.ToArray());
        await File.WriteAllTextAsync(fakeData, "{\"prompt\":\"hi\",\"chosen\":\"ok\",\"rejected\":\"no\"}\n");

        var sw = new StringWriter();
        var origOut = Console.Out;
        Console.SetOut(sw);
        try
        {
            int code = await TuneCommandHandler.ExecuteAsync([
                fakeModel,
                "--dpo",
                "--data", fakeData,
                "--init-adapter", Path.Combine(tempDir, "does_not_exist.bin")
            ]);

            Assert.Equal(1, code);
            Assert.Contains("Initial LoRA adapter not found", sw.ToString());
        }
        finally
        {
            Console.SetOut(origOut);
            if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
        }
    }

    [Fact]
    public async Task TuneAndMerge_SyntheticE2E_SftThenInitAdapterDpoThenMergeQ80AndQ40()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"glacier_cli_e2e_dpo_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);

        string baseGguf = Path.Combine(tempDir, "tiny_qwen2.gguf");
        string sftJsonl = Path.Combine(tempDir, "sft.jsonl");
        string dpoJsonl = Path.Combine(tempDir, "dpo.jsonl");
        string sftAdapter = Path.Combine(tempDir, "sft_adapter.bin");
        string dpoAdapter = Path.Combine(tempDir, "dpo_adapter.bin");
        string refCache = Path.Combine(tempDir, "ref_logprobs.dprf");
        string mergedQ80 = Path.Combine(tempDir, "merged_q8_0.gguf");
        string mergedQ40 = Path.Combine(tempDir, "merged_q4_0.gguf");

        BuildSyntheticTinyQwenGguf(baseGguf, layerCount: 2, hiddenDim: 64, ffnDim: 128, nHeadsQ: 2, nHeadsKv: 1);
        var baseAudit = GgufAuditCommandHandler.AuditFile(baseGguf);
        Assert.True(baseAudit.Passed, $"Base synthetic GGUF audit failed: {string.Join("; ", baseAudit.Failures)}");

        await File.WriteAllLinesAsync(sftJsonl,
        [
            "{\"messages\":[{\"role\":\"user\",\"content\":\"add 2 2\"},{\"role\":\"assistant\",\"content\":\"four\"}]}",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"sky color\"},{\"role\":\"assistant\",\"content\":\"blue\"}]}"
        ]);
        await File.WriteAllLinesAsync(dpoJsonl,
        [
            "{\"prompt_messages\":[{\"role\":\"user\",\"content\":\"add 2 2\"}],\"chosen\":\"four\",\"rejected\":\"five\"}",
            "{\"prompt\":\"sky color\",\"chosen\":\"blue\",\"rejected\":\"green\"}"
        ]);

        var sw = new StringWriter();
        var origOut = Console.Out;
        Console.SetOut(TextWriter.Synchronized(sw));
        try
        {
            // Step 1: Pure C# SFT (rank=4, alpha=8)
            int sftExit = await TuneCommandHandler.ExecuteAsync([
                baseGguf,
                "--data", sftJsonl,
                "--out", sftAdapter,
                "--rank", "4",
                "--alpha", "8",
                "--lr", "0.005",
                "--steps", "2",
                "--grad-accum", "1",
                "--seq-len", "64",
                "--device", "cpu"
            ]);
            Assert.Equal(0, sftExit);
            Assert.True(File.Exists(sftAdapter), "SFT adapter should be created");

            // Step 2: Pure C# DPO chained from SFT adapter (auto-inherits rank=4, alpha=8) + DPRF cache + Q8_0 merge
            int dpoExit = await TuneCommandHandler.ExecuteAsync([
                baseGguf,
                "--dpo",
                "--data", dpoJsonl,
                "--init-adapter", sftAdapter,
                "--out", dpoAdapter,
                "--beta", "0.2",
                "--label-smoothing", "0.05",
                "--sft-anchor-weight", "0.1",
                "--ref-logprobs-cache", refCache,
                "--lr", "0.005",
                "--steps", "2",
                "--grad-accum", "1",
                "--seq-len", "64",
                "--merge", mergedQ80,
                "--merge-quant", "q8_0",
                "--device", "cpu"
            ]);
            Assert.Equal(0, dpoExit);
            Assert.True(File.Exists(dpoAdapter), "DPO adapter should be created");
            Assert.True(File.Exists(refCache), "DPRF reference log-probs cache should be created");
            Assert.True(File.Exists(mergedQ80), "Merged Q8_0 GGUF should be created");

            // Audit DPO adapter integrity (no NaNs, rank=4, alpha=8)
            var audit = AdapterAuditCommandHandler.AuditFile(
                dpoAdapter,
                new AdapterAuditOptions(ExpectedLayers: 2, ExpectedRank: 4, ExpectedAlpha: 8f, MinLoraBNonZeroRatio: 0.0));
            Assert.True(audit.Passed, $"Adapter audit failed: {string.Join("; ", audit.Failures)}");

            // Verify merged Q8_0 GGUF opens cleanly and adapted projections were quantized to Q8_0
            using (var gQ8 = new GgufFile(mergedQ80))
            {
                Assert.Equal("qwen2", gQ8.Architecture);
                Assert.True(gQ8.Tensors.TryGetValue("blk.0.attn_q.weight", out var qInfo));
                Assert.Equal(GgufType.Q8_0, qInfo!.Type);
            }

            // Step 3: Standalone glacier merge --quant q4_0
            int mergeExit = MergeCommandHandler.Execute([
                baseGguf, dpoAdapter, mergedQ40, "--quant", "q4_0", "--threads", "2"
            ]);
            Assert.Equal(0, mergeExit);
            Assert.True(File.Exists(mergedQ40), "Merged Q4_0 GGUF should be created");

            using (var gQ4 = new GgufFile(mergedQ40))
            {
                Assert.Equal("qwen2", gQ4.Architecture);
                Assert.True(gQ4.Tensors.TryGetValue("blk.0.attn_q.weight", out var qInfo));
                Assert.Equal(GgufType.Q4_0, qInfo!.Type);
            }
        }
        finally
        {
            Console.SetOut(origOut);
            if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true);
        }
    }

    private static void BuildSyntheticTinyQwenGguf(
        string path,
        int layerCount,
        int hiddenDim,
        int ffnDim,
        int nHeadsQ,
        int nHeadsKv)
    {
        // Build small printable-ASCII + ChatML token table so ChatMlDataset & DpoDataset tokenize real text
        var vocabList = new List<string> { "<unk>", "<|im_start|>", "<|im_end|>", "\n" };
        for (int c = 32; c <= 126; c++)
        {
            vocabList.Add(((char)c).ToString());
        }
        while (vocabList.Count < 128)
        {
            vocabList.Add($"[pad_{vocabList.Count}]");
        }
        int vocabSize = vocabList.Count;
        int headDim = hiddenDim / nHeadsQ;
        int kvDim = nHeadsKv * headDim;

        var tensors = new List<(string Name, ulong[] Dims, GgufType Type, ulong ByteSize)>
        {
            ("token_embd.weight", [(ulong)hiddenDim, (ulong)vocabSize], GgufType.F32, (ulong)(hiddenDim * vocabSize * 4)),
            ("output.weight", [(ulong)hiddenDim, (ulong)vocabSize], GgufType.F32, (ulong)(hiddenDim * vocabSize * 4)),
            ("output_norm.weight", [(ulong)hiddenDim], GgufType.F32, (ulong)(hiddenDim * 4))
        };

        for (int l = 0; l < layerCount; l++)
        {
            tensors.Add(($"blk.{l}.attn_norm.weight", [(ulong)hiddenDim], GgufType.F32, (ulong)(hiddenDim * 4)));
            tensors.Add(($"blk.{l}.attn_q.weight", [(ulong)hiddenDim, (ulong)hiddenDim], GgufType.F32, (ulong)(hiddenDim * hiddenDim * 4)));
            tensors.Add(($"blk.{l}.attn_k.weight", [(ulong)hiddenDim, (ulong)kvDim], GgufType.F32, (ulong)(hiddenDim * kvDim * 4)));
            tensors.Add(($"blk.{l}.attn_v.weight", [(ulong)hiddenDim, (ulong)kvDim], GgufType.F32, (ulong)(hiddenDim * kvDim * 4)));
            tensors.Add(($"blk.{l}.attn_output.weight", [(ulong)hiddenDim, (ulong)hiddenDim], GgufType.F32, (ulong)(hiddenDim * hiddenDim * 4)));
            tensors.Add(($"blk.{l}.ffn_norm.weight", [(ulong)hiddenDim], GgufType.F32, (ulong)(hiddenDim * 4)));
            tensors.Add(($"blk.{l}.ffn_gate.weight", [(ulong)hiddenDim, (ulong)ffnDim], GgufType.F32, (ulong)(hiddenDim * ffnDim * 4)));
            tensors.Add(($"blk.{l}.ffn_up.weight", [(ulong)hiddenDim, (ulong)ffnDim], GgufType.F32, (ulong)(hiddenDim * ffnDim * 4)));
            tensors.Add(($"blk.{l}.ffn_down.weight", [(ulong)ffnDim, (ulong)hiddenDim], GgufType.F32, (ulong)(ffnDim * hiddenDim * 4)));
        }

        using var fs = File.Create(path);
        using var bw = new BinaryWriter(fs, Encoding.UTF8);

        bw.Write(0x46554747u); // GGUF
        bw.Write(3u);          // version 3
        bw.Write((ulong)tensors.Count);

        var metadata = new List<Action>();
        void AddStr(string k, string v) => metadata.Add(() => { WriteGgufStr(bw, k); bw.Write(8u); WriteGgufStr(bw, v); });
        void AddU32(string k, uint v) => metadata.Add(() => { WriteGgufStr(bw, k); bw.Write(4u); bw.Write(v); });
        void AddF32(string k, float v) => metadata.Add(() => { WriteGgufStr(bw, k); bw.Write(6u); bw.Write(v); });
        void AddStrArr(string k, List<string> items) => metadata.Add(() =>
        {
            WriteGgufStr(bw, k);
            bw.Write(9u);
            bw.Write(8u);
            bw.Write((ulong)items.Count);
            foreach (var s in items) WriteGgufStr(bw, s);
        });

        AddStr("general.architecture", "qwen2");
        AddU32("qwen2.block_count", (uint)layerCount);
        AddU32("qwen2.context_length", 512);
        AddU32("qwen2.embedding_length", (uint)hiddenDim);
        AddU32("qwen2.feed_forward_length", (uint)ffnDim);
        AddU32("qwen2.attention.head_count", (uint)nHeadsQ);
        AddU32("qwen2.attention.head_count_kv", (uint)nHeadsKv);
        AddF32("qwen2.attention.layer_norm_rms_epsilon", 1e-5f);
        AddF32("qwen2.rope.freq_base", 10000.0f);
        AddU32("tokenizer.ggml.bos_token_id", 1);
        AddU32("tokenizer.ggml.eos_token_id", 2);
        AddStrArr("tokenizer.ggml.tokens", vocabList);

        bw.Write((ulong)metadata.Count);
        foreach (var writeKv in metadata) writeKv();

        ulong offset = 0;
        foreach (var (name, dims, type, byteSize) in tensors)
        {
            WriteGgufStr(bw, name);
            bw.Write((uint)dims.Length);
            foreach (ulong d in dims) bw.Write(d);
            bw.Write((uint)type);
            bw.Write(offset);
            ulong rem = byteSize % 32UL;
            offset += rem == 0 ? byteSize : byteSize + (32UL - rem);
        }

        bw.Flush();
        long pos = fs.Position;
        long pad = (32 - (pos % 32)) % 32;
        for (long i = 0; i < pad; i++) bw.Write((byte)0);

        var rng = new Random(1337);
        foreach (var (name, _, _, byteSize) in tensors)
        {
            int count = (int)(byteSize / 4UL);
            bool isNorm = name.Contains("norm", StringComparison.Ordinal);
            for (int i = 0; i < count; i++)
            {
                float val = isNorm ? 1.0f : (float)((rng.NextDouble() * 2.0 - 1.0) * 0.05);
                bw.Write(val);
            }
            ulong rem = byteSize % 32UL;
            if (rem != 0)
            {
                for (ulong i = 0; i < 32UL - rem; i++) bw.Write((byte)0);
            }
        }
    }

    private static void WriteGgufStr(BinaryWriter bw, string s)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(s);
        bw.Write((ulong)bytes.Length);
        bw.Write(bytes);
    }
}

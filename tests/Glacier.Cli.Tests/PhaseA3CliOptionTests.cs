using System;
using Glacier.Cli.Commands;
using Glacier.Inference.Memory;
using Xunit;

namespace Glacier.Cli.Tests;

public sealed class PhaseA3CliOptionTests
{
    [Fact]
    public void ServeCommandHandler_Parses_PhaseA3_Flags_Cleanly()
    {
        var opts = ServeCommandHandler.ParseOptions(
        [
            "model.gguf",
            "--kv-precision", "tq3",
            "--prefill-precision", "sage2",
            "--kv-tier", "ram-quest",
            "--clasp",
            "--clasp-keep-ratio", "0.6",
            "--eagle3-sidecar", "peagle.gguf",
            "--strixe2-dir", "strixe2_cold"
        ]);

        Assert.Equal("model.gguf", opts.ModelPath);
        Assert.Equal(KvCachePrecision.TurboQuant3, opts.KvPrecision);
        Assert.Equal(PrefillAttentionPrecision.Sage2, opts.PrefillPrecision);
        Assert.Equal(KvTierMode.RamQuest, opts.KvTierMode);
        Assert.True(opts.EnableClasp);
        Assert.Equal(0.6, opts.ClaspKeepLayerRatio, precision: 6);
        Assert.Equal("peagle.gguf", opts.Eagle3SidecarPath);
        Assert.Equal("strixe2_cold", opts.Strixe2ColdDir);
    }

    [Fact]
    public void ServeCommandHandler_Rejects_Invalid_PhaseA3_Flags()
    {
        Assert.Throws<ArgumentException>(() => ServeCommandHandler.ParseOptions(["model.gguf", "--prefill-precision", "bf16"]));
        Assert.Throws<ArgumentException>(() => ServeCommandHandler.ParseOptions(["model.gguf", "--kv-tier", "bogus-tier"]));
        Assert.Equal(KvTierMode.HorizonNvme, ServeCommandHandler.ParseOptions(["model.gguf", "--kv-tier", "nvme"]).KvTierMode);
        Assert.Throws<ArgumentException>(() => ServeCommandHandler.ParseOptions(["model.gguf", "--clasp-keep-ratio", "0.05"]));
    }

    [Fact]
    public void ServeCommandHandler_Parses_And_Validates_PhaseC2_Flags()
    {
        var optsSpace = ServeCommandHandler.ParseOptions(
        [
            "model.gguf",
            "--modes-top-p", "0.85",
            "--moe-spec-budget", "16",
            "--mtp-shortlist-rows", "16384"
        ]);
        Assert.Equal(0.85f, optsSpace.ModesTopP, precision: 5);
        Assert.Equal(16, optsSpace.MoeSpecBudget);
        Assert.Equal(16384, optsSpace.MtpShortlistRows);

        var optsEq = ServeCommandHandler.ParseOptions(
        [
            "model.gguf",
            "--modes-top-p=0.90",
            "--moe-spec-budget=24",
            "--mtp-shortlist-rows=32768"
        ]);
        Assert.Equal(0.90f, optsEq.ModesTopP, precision: 5);
        Assert.Equal(24, optsEq.MoeSpecBudget);
        Assert.Equal(32768, optsEq.MtpShortlistRows);

        Assert.Throws<ArgumentException>(() => ServeCommandHandler.ParseOptions(["model.gguf", "--modes-top-p", "1.5"]));
        Assert.Throws<ArgumentException>(() => ServeCommandHandler.ParseOptions(["model.gguf", "--modes-top-p", "-0.1"]));
        Assert.Throws<ArgumentException>(() => ServeCommandHandler.ParseOptions(["model.gguf", "--moe-spec-budget", "-1"]));
        Assert.Throws<ArgumentException>(() => ServeCommandHandler.ParseOptions(["model.gguf", "--mtp-shortlist-rows", "-4"]));
    }
}

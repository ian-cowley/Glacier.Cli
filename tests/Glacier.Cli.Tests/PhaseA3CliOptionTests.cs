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
        Assert.Throws<ArgumentException>(() => ServeCommandHandler.ParseOptions(["model.gguf", "--kv-tier", "nvme"]));
        Assert.Throws<ArgumentException>(() => ServeCommandHandler.ParseOptions(["model.gguf", "--clasp-keep-ratio", "0.05"]));
    }
}

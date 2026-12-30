namespace Glacier.Cli.Tests;

using System;
using System.IO;
using Glacier.Cli.Commands;
using Glacier.Media;
using Glacier.Media.Audio.Qwen3Tts;
using Glacier.Media.Video.Ltx2;
using Xunit;

public sealed class ServeMediaCliTests
{
    [Fact]
    public void ParseOptions_SupportsMediaOnlyTtsAndSttFlags()
    {
        var opts = ServeCommandHandler.ParseOptions(
        [
            "--tts-model", "Glacier.Video/models/kokoro-82m",
            "--tts-voices", "voices.safetensors",
            "--tts-config", "config.json",
            "--tts-reference-wav", "ref.wav",
            "--tts-device", "hip",
            "--stt-model", "ggml-base-q8_0.gguf",
            "--port", "11435"
        ]);

        Assert.Null(opts.ModelPath);
        Assert.Equal("Glacier.Video/models/kokoro-82m", opts.TtsModelPath);
        Assert.Equal("voices.safetensors", opts.TtsVoicesPath);
        Assert.Equal("config.json", opts.TtsConfigPath);
        Assert.Equal("ref.wav", opts.TtsReferenceWavPath);
        Assert.Equal(MediaDevicePreference.Hip, opts.TtsDevice);
        Assert.Equal("ggml-base-q8_0.gguf", opts.SttModelPath);
        Assert.Equal(11435, opts.Port);
    }

    [Fact]
    public void ParseOptions_SupportsEqualsFormMediaFlags()
    {
        var opts = ServeCommandHandler.ParseOptions(
        [
            "--tts-model=auto",
            "--tts-voices=custom.safetensors",
            "--tts-config=custom.json",
            "--tts-reference-wav=narrator.wav",
            "--tts-device=rocm",
            "--stt-model=whisper.gguf"
        ]);

        Assert.Equal("auto", opts.TtsModelPath);
        Assert.Equal("custom.safetensors", opts.TtsVoicesPath);
        Assert.Equal("custom.json", opts.TtsConfigPath);
        Assert.Equal("narrator.wav", opts.TtsReferenceWavPath);
        Assert.Equal(MediaDevicePreference.Hip, opts.TtsDevice);
        Assert.Equal("whisper.gguf", opts.SttModelPath);
    }

    [Theory]
    [InlineData("auto", MediaDevicePreference.Auto)]
    [InlineData("metal", MediaDevicePreference.Metal)]
    [InlineData("cuda", MediaDevicePreference.Cuda)]
    [InlineData("nvidia", MediaDevicePreference.Cuda)]
    [InlineData("hip", MediaDevicePreference.Hip)]
    [InlineData("rocm", MediaDevicePreference.Hip)]
    [InlineData("cpu", MediaDevicePreference.Cpu)]
    public void ParseMediaDevicePreference_ParsesValidValues(string raw, MediaDevicePreference expected)
    {
        Assert.Equal(expected, ServeCommandHandler.ParseMediaDevicePreference(raw));
    }

    [Fact]
    public void ParseMediaDevicePreference_ThrowsOnInvalidValue()
    {
        Assert.Throws<ArgumentException>(() => ServeCommandHandler.ParseMediaDevicePreference("tpu-9000"));
    }

    [Fact]
    public void Qwen3TtsDirectoryDetection_RequiresModelTypeAndBothSafetensors()
    {
        string tmp = Path.Combine(Path.GetTempPath(), $"qwen3_detect_{Guid.NewGuid():N}");
        Directory.CreateDirectory(Path.Combine(tmp, "speech_tokenizer"));
        try
        {
            Assert.False(Qwen3TtsConfig.IsQwen3TtsDirectory(tmp));
            File.WriteAllText(Path.Combine(tmp, "config.json"), """{"model_type":"qwen3_tts","tts_model_size":"1b7"}""");
            File.WriteAllBytes(Path.Combine(tmp, "model.safetensors"), [0]);
            Assert.False(Qwen3TtsConfig.IsQwen3TtsDirectory(tmp));
            File.WriteAllBytes(Path.Combine(tmp, "speech_tokenizer", "model.safetensors"), [0]);
            Assert.True(Qwen3TtsConfig.IsQwen3TtsDirectory(tmp));
        }
        finally
        {
            if (Directory.Exists(tmp))
                Directory.Delete(tmp, recursive: true);
        }
    }

    [Fact]
    public void ParseOptions_MaxSeqLen_AutoSizesBlocksWhenBlocksNotExplicit()
    {
        var opts = ServeCommandHandler.ParseOptions(["model.gguf", "-c", "36864", "--kv-precision", "q8_0"]);
        Assert.Equal(36864, opts.MaxSeqLen);
        Assert.Equal(2304, opts.TotalBlocks);

        var optsExplicit = ServeCommandHandler.ParseOptions(["model.gguf", "--blocks", "2304"]);
        Assert.Null(optsExplicit.MaxSeqLen);
        Assert.Equal(2304, optsExplicit.TotalBlocks);
    }

    [Fact]
    public void ParseOptions_SupportsNativeImageAndVideoMediaFlags()
    {
        var opts = ServeCommandHandler.ParseOptions(
        [
            "--image-model", "flux-schnell.gguf",
            "--image-vae", "ae.safetensors",
            "--image-clip", "clip_l.safetensors",
            "--image-t5", "t5xxl.gguf",
            "--video-model", "models/ltx-2",
            "--video-lora=distilled.safetensors",
            "--video-quant", "q8_0",
            "--media-device", "cuda",
            "--port", "11440"
        ]);

        Assert.Null(opts.ModelPath);
        Assert.Equal("flux-schnell.gguf", opts.ImageModelPath);
        Assert.Equal("ae.safetensors", opts.ImageVaePath);
        Assert.Equal("clip_l.safetensors", opts.ImageClipPath);
        Assert.Equal("t5xxl.gguf", opts.ImageT5Path);
        Assert.Equal("models/ltx-2", opts.VideoModelPath);
        Assert.Equal("distilled.safetensors", opts.VideoLoraPath);
        Assert.Equal(Ltx2WeightPrecision.Q8_0, opts.VideoQuant);
        Assert.Equal(MediaDevicePreference.Cuda, opts.MediaDevice);
        Assert.Equal(11440, opts.Port);
    }

    [Theory]
    [InlineData("bf16", Ltx2WeightPrecision.Bf16)]
    [InlineData("q8", Ltx2WeightPrecision.Q8_0)]
    [InlineData("q8_0", Ltx2WeightPrecision.Q8_0)]
    [InlineData("q4_k", Ltx2WeightPrecision.Q4_K)]
    [InlineData("q4k", Ltx2WeightPrecision.Q4_K)]
    [InlineData("q4", Ltx2WeightPrecision.Q4_0)]
    [InlineData("q4_0", Ltx2WeightPrecision.Q4_0)]
    public void ParseLtx2WeightPrecision_ParsesValidValues(string raw, Ltx2WeightPrecision expected)
    {
        Assert.Equal(expected, ServeCommandHandler.ParseLtx2WeightPrecision(raw));
    }

    [Fact]
    public void ParseLtx2WeightPrecision_ThrowsOnInvalidValue()
    {
        Assert.Throws<ArgumentException>(() => ServeCommandHandler.ParseLtx2WeightPrecision("fp64"));
    }
}

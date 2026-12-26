namespace Glacier.Cli.Tests;

using System;
using System.IO;
using Glacier.Cli.Commands;
using Glacier.Media;
using Glacier.Media.Audio.Qwen3Tts;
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
    [InlineData("metal", MediaDevicePreference.Auto)]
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
}

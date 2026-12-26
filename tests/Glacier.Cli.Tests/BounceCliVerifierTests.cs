namespace Glacier.Cli.Tests;

using System;
using System.IO;
using System.Net.Http;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Cli.Commands;
using Glacier.Serve.Inference.Bounce;
using Xunit;

public sealed class BounceCliVerifierTests
{
    [Fact]
    public void ParseOptions_Defaults_MatchUpgradedBounceVerifierSettings()
    {
        var opts = BounceCommandHandler.ParseOptions([]);
        Assert.Equal("http://127.0.0.1:11434", opts.PrimaryEndpoint);
        Assert.Null(opts.CriticEndpoint);
        Assert.Equal(2, opts.MaxRepairs);
        Assert.True(opts.CompilerBounceEnabled);
        Assert.Equal(45, opts.CriticTimeoutSeconds);
        Assert.True(opts.EnableRuntimeTests);
        Assert.Equal(4, opts.PythonRuntimeTimeoutSeconds);
        Assert.Null(opts.DxcPath);
        Assert.False(opts.VerifyFirst);
        Assert.False(opts.EscalateOnFail);
    }

    [Fact]
    public void ParseOptions_AllNewVerifierFlags_ParseCleanly()
    {
        var opts = BounceCommandHandler.ParseOptions([
            "--primary", "http://127.0.0.1:8080",
            "--critic", "http://127.0.0.1:8081",
            "--critic-timeout", "90",
            "--no-runtime-tests",
            "--python-runtime-timeout", "7",
            "--dxc", "C:/tools/dxc.exe",
            "--max-repairs", "3",
            "--verify-first",
            "--escalate-on-fail"
        ]);

        Assert.Equal(90, opts.CriticTimeoutSeconds);
        Assert.False(opts.EnableRuntimeTests);
        Assert.Equal(7, opts.PythonRuntimeTimeoutSeconds);
        Assert.Equal("C:/tools/dxc.exe", opts.DxcPath);
        Assert.Equal(3, opts.MaxRepairs);
        Assert.True(opts.VerifyFirst);
        Assert.True(opts.EscalateOnFail);

        var lazyAlias = BounceCommandHandler.ParseOptions(["--lazy-critic"]);
        Assert.True(lazyAlias.VerifyFirst);

        var disabledVerifyFirst = BounceCommandHandler.ParseOptions(["--verify-first", "--no-verify-first"]);
        Assert.False(disabledVerifyFirst.VerifyFirst);

        var disabledEscalate = BounceCommandHandler.ParseOptions(["--escalate-on-fail", "--no-escalate-on-fail"]);
        Assert.False(disabledEscalate.EscalateOnFail);

        var reEnabled = BounceCommandHandler.ParseOptions(["--no-runtime-tests", "--runtime-tests"]);
        Assert.True(reEnabled.EnableRuntimeTests);
    }

    [Theory]
    [InlineData("--critic-timeout", "0")]
    [InlineData("--critic-timeout", "-5")]
    [InlineData("--critic-timeout", "abc")]
    [InlineData("--python-runtime-timeout", "0")]
    [InlineData("--python-runtime-timeout", "-2")]
    [InlineData("--python-runtime-timeout", "fast")]
    public void ParseOptions_InvalidTimeoutValues_ThrowArgumentException(string flag, string value)
    {
        Assert.Throws<ArgumentException>(() => BounceCommandHandler.ParseOptions([flag, value]));
    }

    [Fact]
    public void CreateVerifierAndService_PropagateNewOptionsCleanly()
    {
        var opts = BounceCommandHandler.ParseOptions([
            "--primary", "http://127.0.0.1:11434",
            "--critic", "http://127.0.0.1:11435",
            "--critic-timeout", "60",
            "--no-runtime-tests",
            "--python-runtime-timeout", "6",
            "--dxc", "custom_dxc.exe",
            "--max-repairs", "3",
            "--verify-first",
            "--escalate-on-fail"
        ]);

        var verifier = BounceCommandHandler.CreateVerifier(opts, resolvedHarnessPath: "custom_harness.exe", resolvedDxcPath: opts.DxcPath);
        Assert.Equal("custom_harness.exe", verifier.HarnessExePath);
        Assert.Equal("custom_dxc.exe", verifier.DxcExePath);
        Assert.False(verifier.EnableRuntimeTests);
        Assert.Equal(TimeSpan.FromSeconds(6), verifier.PythonRuntimeTimeout);

        using var http = new HttpClient();
        var svc = BounceCommandHandler.CreateBounceService(opts, http, verifier, opts.CriticEndpoint);
        Assert.Equal(TimeSpan.FromSeconds(60), svc.CriticTimeout);
        Assert.True(svc.VerifyFirst);
        Assert.True(svc.GetStatus().VerifyFirst);
        Assert.True(svc.EscalateOnFail);
        Assert.True(svc.GetStatus().EscalateOnFail);
        Assert.Equal("Verify-First (lazy critic) + Escalate-on-Fail", BounceCommandHandler.FormatModeSummary(opts));
        Assert.Equal("Verify-First (lazy critic)", BounceCommandHandler.FormatModeSummary(BounceCommandHandler.ParseOptions(["--verify-first"])));
        Assert.Equal("Standard (upfront critic)", BounceCommandHandler.FormatModeSummary(BounceCommandHandler.ParseOptions([])));
        Assert.Equal("Standard (upfront critic) + Escalate-on-Fail", BounceCommandHandler.FormatModeSummary(BounceCommandHandler.ParseOptions(["--escalate-on-fail"])));
    }

    [Fact]
    public void FormatActiveVerifiersSummary_ReflectsHarnessDxcRuntimeAndDisabledModes()
    {
        var defaultOpts = BounceCommandHandler.ParseOptions([]);
        string withHarness = BounceCommandHandler.FormatActiveVerifiersSummary(defaultOpts, "Glacier.EvaluationHarness.exe", null);
        Assert.Contains("Roslyn C# (harness)", withHarness);
        Assert.Contains("DXC HLSL (harness)", withHarness);
        Assert.Contains("HTML/CSS/JS", withHarness);
        Assert.Contains("Python syntax+runtime (4s)", withHarness);
        Assert.Contains("UnifiedDiff", withHarness);
        Assert.Contains("Regex", withHarness);
        Assert.Contains("<tool_call>", withHarness);
        Assert.Contains("FINAL_ANSWER", withHarness);

        string withDxcFallback = BounceCommandHandler.FormatActiveVerifiersSummary(defaultOpts, null, "dxc.exe");
        Assert.Contains("Roslyn C# (hygiene-only; harness missing)", withDxcFallback);
        Assert.Contains("DXC HLSL (dxc)", withDxcFallback);

        var noRuntimeOpts = BounceCommandHandler.ParseOptions(["--no-runtime-tests"]);
        string syntaxOnly = BounceCommandHandler.FormatActiveVerifiersSummary(noRuntimeOpts, null, null);
        Assert.Contains("DXC HLSL (unavailable)", syntaxOnly);
        Assert.Contains("Python syntax-only", syntaxOnly);

        var disabledOpts = BounceCommandHandler.ParseOptions(["--no-compiler-bounce"]);
        Assert.Contains("disabled", BounceCommandHandler.FormatActiveVerifiersSummary(disabledOpts, "Glacier.EvaluationHarness.exe", null));
    }

    [Fact]
    public void PrintHelp_DocumentsNewBounceVerifierOptions()
    {
        var sw = new StringWriter();
        var origOut = Console.Out;
        Console.SetOut(sw);
        try
        {
            BounceCommandHandler.PrintHelp();
        }
        finally
        {
            Console.SetOut(origOut);
        }

        string help = sw.ToString();
        Assert.Contains("--critic-timeout", help);
        Assert.Contains("--verify-first", help);
        Assert.Contains("--lazy-critic", help);
        Assert.Contains("--escalate-on-fail", help);
        Assert.Contains("--no-escalate-on-fail", help);
        Assert.Contains("--no-runtime-tests", help);
        Assert.Contains("--python-runtime-timeout", help);
        Assert.Contains("--dxc", help);
    }

    [Fact]
    public async Task CreateVerifier_EndToEnd_RespectsRuntimeTestsToggleAndCssDomVerification()
    {
        // 1. HTML/CSS/JS broken CSS must fail via wired verifier
        var enabledOpts = BounceCommandHandler.ParseOptions([]);
        var enabledVerifier = BounceCommandHandler.CreateVerifier(enabledOpts);

        string brokenCssHtml = """
            ```html
            <!DOCTYPE html>
            <html><head><style>body { color: red;</style></head>
            <body><div id="app"></div><script>const el = document.getElementById('app');</script></body></html>
            ```
            """;
        var cssRes = await enabledVerifier.VerifyAsync(BounceTaskKind.HtmlJs, "Write a single-file HTML app.", brokenCssHtml, CancellationToken.None);
        Assert.False(cssRes.Success);

        // 2. Python syntax error fails universally (both sandboxed Python and pure-C# lexical fallback)
        string syntaxFailPy = """
            ```python
            def broken(
            ```
            """;
        var pyBadSyntax = await enabledVerifier.VerifyAsync(BounceTaskKind.Python, "Write Python code.", syntaxFailPy, CancellationToken.None);
        Assert.False(pyBadSyntax.Success);

        // 3. Python NameError fails when runtime tests execute in the OS sandbox, passes syntax-only when --no-runtime-tests is set
        string runtimeFailPy = """
            ```python
            x = undefined_symbol_xyz + 1
            ```
            """;
        var pyRuntimeRes = await enabledVerifier.VerifyAsync(BounceTaskKind.Python, "Write Python code.", runtimeFailPy, CancellationToken.None);
        if (enabledVerifier.LastIsolationMechanism is not null)
        {
            Assert.False(pyRuntimeRes.Success);
        }

        var noRuntimeOpts = BounceCommandHandler.ParseOptions(["--no-runtime-tests"]);
        var syntaxOnlyVerifier = BounceCommandHandler.CreateVerifier(noRuntimeOpts);
        Assert.False(syntaxOnlyVerifier.EnableRuntimeTests);
        var pySyntaxRes = await syntaxOnlyVerifier.VerifyAsync(BounceTaskKind.Python, "Write Python code.", runtimeFailPy, CancellationToken.None);
        Assert.True(pySyntaxRes.Success);

        // 4. When EvaluationHarness is available locally, verify Roslyn C# & DXC HLSL wiring end-to-end
        string? harness = BounceCommandHandler.ResolveDefaultHarnessPath();
        if (!string.IsNullOrWhiteSpace(harness))
        {
            var fullVerifier = BounceCommandHandler.CreateVerifier(enabledOpts, resolvedHarnessPath: harness);
            var csOk = await fullVerifier.VerifyAsync(
                BounceTaskKind.CSharp,
                "Write a C# helper method.",
                "```csharp\npublic static class Calc { public static int Add(int a, int b) => a + b; }\n```",
                CancellationToken.None);
            Assert.True(csOk.Success, csOk.ErrorMessage);

            var csBad = await fullVerifier.VerifyAsync(
                BounceTaskKind.CSharp,
                "Write a C# helper method.",
                "```csharp\npublic static class Calc { public static int Add(int a, int b) => a + missing_var; }\n```",
                CancellationToken.None);
            Assert.False(csBad.Success);
            Assert.Contains("CS0103", csBad.ErrorMessage ?? string.Empty);
        }
    }
}

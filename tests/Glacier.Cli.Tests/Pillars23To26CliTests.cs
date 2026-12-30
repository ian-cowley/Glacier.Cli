using System;
using System.IO;
using System.Threading.Tasks;
using Glacier.Cli.Commands;
using Glacier.Inference.Memory;
using Xunit;

namespace Glacier.Cli.Tests;

public sealed class Pillars23To26CliTests
{
    [Fact]
    public void ServeOptions_ParsesHorizonKvTier_AndLoraBankSize()
    {
        var opts = ServeCommandHandler.ParseOptions(["model.gguf", "--kv-tier", "horizon", "--lora-bank-size", "12"]);
        Assert.Equal(KvTierMode.HorizonNvme, opts.KvTierMode);
        Assert.Equal(12, opts.LoraBankSize);

        var eqOpts = ServeCommandHandler.ParseOptions(["model.gguf", "--kv-tier=horizon", "--lora-bank-size=6"]);
        Assert.Equal(KvTierMode.HorizonNvme, eqOpts.KvTierMode);
        Assert.Equal(6, eqOpts.LoraBankSize);

        Assert.Throws<ArgumentException>(() => ServeCommandHandler.ParseOptions(["model.gguf", "--lora-bank-size", "0"]));
    }

    [Fact]
    public async Task TuneRepoLora_ParsesOptions_ValidatesRank_AndRunsDryRun()
    {
        string dir = Directory.CreateTempSubdirectory("glacier_cli_repolora_").FullName;
        try
        {
            File.WriteAllText(Path.Combine(dir, "AGENTS.md"), "# Rules\nUse Native AOT.");
            var opts = TuneCommandHandler.ParseRepoLoraOptions(
                ["--repo", dir, "--base-model-id", "lfm3-1.7b", "--rank", "8", "--alpha", "16", "--max-tokens", "40000", "--dry-run"]);
            Assert.Equal(8, opts.Rank);
            Assert.Equal(16f, opts.Alpha);
            Assert.Equal(40_000, opts.MaxTokens);
            Assert.True(opts.DryRun);

            Assert.Throws<ArgumentException>(() =>
                TuneCommandHandler.ParseRepoLoraOptions(["--repo", dir, "--rank", "4"]));

            int rc = await TuneCommandHandler.ExecuteAsync(["repo-lora", "--repo", dir, "--dry-run"]);
            Assert.Equal(0, rc);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void AgentOptions_ParsesRecipe_OtlpEndpoint_AndBenchSlip()
    {
        var opts = AgentCommandHandler.ParseOptions(
            ["--recipe", "agent.yaml", "--otlp-endpoint", "http://127.0.0.1:4318", "--benchslip", "summarize status"]);
        Assert.Equal("agent.yaml", opts.RecipePath);
        Assert.Equal("http://127.0.0.1:4318", opts.OtlpEndpoint);
        Assert.True(opts.BenchSlip);
        Assert.Equal("summarize status", opts.Prompt);

        var eqOpts = AgentCommandHandler.ParseOptions(
            ["--recipe=a.json", "--otlp-endpoint=http://localhost:4318", "--benchslip=true", "ping"]);
        Assert.Equal("a.json", eqOpts.RecipePath);
        Assert.Equal("http://localhost:4318", eqOpts.OtlpEndpoint);
        Assert.True(eqOpts.BenchSlip);
    }

    [Fact]
    public void CodeGraphCommand_IndexesIncremental_AndFindsSymbolsAndImpact()
    {
        string dir = Directory.CreateTempSubdirectory("glacier_cli_cg_").FullName;
        try
        {
            Directory.CreateDirectory(Path.Combine(dir, "src"));
            File.WriteAllText(Path.Combine(dir, "src", "Greeter.cs"),
                "namespace Demo;\npublic class Greeter\n{\n    public string Hello() => \"hi\";\n}\npublic class App\n{\n    public string Run(Greeter g) => g.Hello();\n}");
            string storePath = Path.Combine(dir, ".glacier", "graph.glgr");

            var parsed = CodeGraphCommandHandler.ParseOptions(
                ["--root", dir, "--store", storePath, "--incremental", "--workspace-manifest", "--find-symbol", "Greeter", "--find-impact", "Greeter", "--roslyn", "--limit", "10"]);
            Assert.True(parsed.Incremental);
            Assert.True(parsed.WorkspaceManifest);
            Assert.True(parsed.UseRoslyn);
            Assert.Equal("Greeter", parsed.FindSymbol);
            Assert.Equal("Greeter", parsed.FindImpact);
            Assert.Equal(10, parsed.Limit);

            int rc1 = CodeGraphCommandHandler.Execute(["--root", dir, "--store", storePath, "--find-symbol", "Greeter", "--find-impact", "Greeter"]);
            Assert.Equal(0, rc1);
            Assert.True(File.Exists(storePath));

            int rc2 = CodeGraphCommandHandler.Execute(["--root", dir, "--store", storePath, "--incremental", "--workspace-manifest", "--find-symbol", "Greeter"]);
            Assert.Equal(0, rc2);

            // Missing Roslyn sidecar fails closed with non-zero exit code
            int rcBadRoslyn = CodeGraphCommandHandler.Execute(["--root", dir, "--store", storePath, "--roslyn-exe", Path.Combine(dir, "nonexistent-roslyn.exe")]);
            Assert.Equal(1, rcBadRoslyn);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public async Task AgentCommand_RejectsInvalidRecipe_AndFlushesOtlpToCollector()
    {
        string dir = Directory.CreateTempSubdirectory("glacier_cli_agent_w2_").FullName;
        try
        {
            // Invalid recipe (empty name/prompt) fails validation with exit code 1
            string badRecipe = Path.Combine(dir, "bad.json");
            File.WriteAllText(badRecipe, """{"name":"","prompt":"","max_turns":0}""");
            int badRc = await AgentCommandHandler.ExecuteAsync(["--recipe", badRecipe]);
            Assert.Equal(1, badRc);

            // Local mock OTLP HTTP collector verifies FlushAsync posts /v1/traces before exit
            int port;
            using (var sock = new System.Net.Sockets.TcpListener(System.Net.IPAddress.Loopback, 0))
            {
                sock.Start();
                port = ((System.Net.IPEndPoint)sock.LocalEndpoint).Port;
            }
            using var listener = new System.Net.HttpListener();
            listener.Prefixes.Add($"http://127.0.0.1:{port}/");
            listener.Start();
            bool receivedTracePost = false;
            var listenTask = Task.Run(async () =>
            {
                var ctxTask = listener.GetContextAsync();
                var done = await Task.WhenAny(ctxTask, Task.Delay(TimeSpan.FromSeconds(5)));
                if (done == ctxTask)
                {
                    var ctx = ctxTask.Result;
                    receivedTracePost = ctx.Request.HttpMethod == "POST" && ctx.Request.Url?.AbsolutePath == "/v1/traces";
                    ctx.Response.StatusCode = 200;
                    ctx.Response.Close();
                }
            });

            int runRc = await AgentCommandHandler.ExecuteAsync(["--otlp-endpoint", $"http://127.0.0.1:{port}", "CALL ping: {}"]);
            Assert.Equal(0, runRc);
            await listenTask;
            listener.Stop();
            Assert.True(receivedTracePost, "Expected OtlpHttpTraceExporter.FlushAsync to POST /v1/traces before exit.");
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }
}

namespace Glacier.Cli.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Agent;
using Glacier.Agent.Runtime;
using Glacier.Cli.Commands;
using Glacier.Inference.Hardware;
using Xunit;

[Collection("ConsoleTests")]
public sealed class AgentJsonEventsTests
{
    private sealed class StubHttpMessageHandler(
        Func<HttpRequestMessage, string?, CancellationToken, HttpResponseMessage> handler) : HttpMessageHandler
    {
        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            string? body = request.Content != null
                ? await request.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false)
                : null;
            return handler(request, body, cancellationToken);
        }
    }

    private static HttpResponseMessage JsonResponse(HttpStatusCode status, string json)
        => new(status)
        {
            Content = new StringContent(json, Encoding.UTF8, "application/json")
        };

    private static List<JsonDocument> ParseNdjsonLines(string output)
    {
        string[] lines = output.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries);
        Assert.NotEmpty(lines);
        var docs = new List<JsonDocument>(lines.Length);
        foreach (string line in lines)
        {
            docs.Add(JsonDocument.Parse(line));
        }
        return docs;
    }

    [Fact]
    public void ParseOptions_JsonEvents_DefaultsFalseAndParsesFlag()
    {
        AgentCliOptions defaultOpts = AgentCommandHandler.ParseOptions(["hello"]);
        Assert.False(defaultOpts.JsonEvents);
        Assert.Equal("hello", defaultOpts.Prompt);

        AgentCliOptions enabledOpts = AgentCommandHandler.ParseOptions(["--json-events", "--max-steps", "4", "run", "task"]);
        Assert.True(enabledOpts.JsonEvents);
        Assert.Equal(4, enabledOpts.MaxSteps);
        Assert.Equal("run task", enabledOpts.Prompt);

        AgentCliOptions equalsTrue = AgentCommandHandler.ParseOptions(["--json-events=true", "ping"]);
        Assert.True(equalsTrue.JsonEvents);

        AgentCliOptions equalsFalse = AgentCommandHandler.ParseOptions(["--json-events=false", "ping"]);
        Assert.False(equalsFalse.JsonEvents);

        Assert.Throws<ArgumentException>(() => AgentCommandHandler.ParseOptions(["--json-events=invalid", "ping"]));
    }

    [Fact]
    public void AgentJsonEventWriter_ProducesValidSingleLineNdjson_WithUtcTimestampsAndSourceGenContext()
    {
        using var sw = new StringWriter();
        var writer = new AgentJsonEventWriter(sw);

        var localTime = new DateTimeOffset(2026, 6, 15, 14, 30, 0, TimeSpan.FromHours(2));
        writer.Write(new AgentJsonEvent(
            Type: AgentJsonEventTypes.RunStart,
            TimestampUtc: localTime,
            SessionId: "sess1234",
            Message: "Inspect devices"));

        writer.WriteToolCall("sess1234", step: 1, toolName: "devices", dataJson: "{}", message: "Calling devices");
        writer.WriteToolResult("sess1234", step: 2, toolName: "devices", success: true, message: "ok", dataJson: "[{\"id\":\"npu-0\"}]");
        writer.WriteAssistantMessage("sess1234", "Found 1 device\nLine 2", success: true);
        writer.WriteRunComplete(exitCode: 0, success: true, sessionId: "sess1234", elapsedMs: 12.5, message: "completed");

        string raw = sw.ToString();
        string[] lines = raw.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries);
        Assert.Equal(5, lines.Length);

        // Verify each line is valid single-line JSON parseable via JsonDocument.Parse and AgentEventsJsonContext
        using var doc0 = JsonDocument.Parse(lines[0]);
        Assert.Equal(AgentJsonEventTypes.RunStart, doc0.RootElement.GetProperty("type").GetString());
        Assert.Equal("sess1234", doc0.RootElement.GetProperty("session_id").GetString());
        DateTimeOffset parsedTs0 = doc0.RootElement.GetProperty("timestamp_utc").GetDateTimeOffset();
        Assert.Equal(TimeSpan.Zero, parsedTs0.Offset);
        Assert.Equal(new DateTimeOffset(2026, 6, 15, 12, 30, 0, TimeSpan.Zero), parsedTs0);

        AgentJsonEvent? roundTripped0 = JsonSerializer.Deserialize(lines[0], AgentEventsJsonContext.Default.AgentJsonEvent);
        Assert.NotNull(roundTripped0);
        Assert.Equal(AgentJsonEventTypes.RunStart, roundTripped0!.Type);
        Assert.Equal("Inspect devices", roundTripped0.Message);

        using var doc1 = JsonDocument.Parse(lines[1]);
        Assert.Equal(AgentJsonEventTypes.ToolCall, doc1.RootElement.GetProperty("type").GetString());
        Assert.Equal("devices", doc1.RootElement.GetProperty("tool_name").GetString());
        Assert.Equal(1, doc1.RootElement.GetProperty("step").GetInt32());

        using var doc2 = JsonDocument.Parse(lines[2]);
        Assert.Equal(AgentJsonEventTypes.ToolResult, doc2.RootElement.GetProperty("type").GetString());
        Assert.True(doc2.RootElement.GetProperty("success").GetBoolean());

        // Multiline message must remain escaped on a single NDJSON line
        using var doc3 = JsonDocument.Parse(lines[3]);
        Assert.Equal(AgentJsonEventTypes.AssistantMessage, doc3.RootElement.GetProperty("type").GetString());
        Assert.Equal("Found 1 device\nLine 2", doc3.RootElement.GetProperty("message").GetString());

        using var doc4 = JsonDocument.Parse(lines[4]);
        Assert.Equal(AgentJsonEventTypes.RunComplete, doc4.RootElement.GetProperty("type").GetString());
        Assert.Equal(0, doc4.RootElement.GetProperty("exit_code").GetInt32());
        Assert.True(doc4.RootElement.GetProperty("success").GetBoolean());
        Assert.Equal(12.5, doc4.RootElement.GetProperty("elapsed_ms").GetDouble(), precision: 2);
        Assert.Equal(TimeSpan.Zero, doc4.RootElement.GetProperty("timestamp_utc").GetDateTimeOffset().Offset);
    }

    [Fact]
    public async Task AgentJsonEventWriter_IsThreadSafeUnderConcurrentWrites()
    {
        using var sw = new StringWriter();
        var writer = new AgentJsonEventWriter(sw);

        const int count = 64;
        Task[] tasks = Enumerable.Range(0, count)
            .Select(i => Task.Run(() => writer.WriteStep("conc", i + 1, $"step-{i}")))
            .ToArray();
        await Task.WhenAll(tasks);

        List<JsonDocument> docs = ParseNdjsonLines(sw.ToString());
        try
        {
            Assert.Equal(count, docs.Count);
            foreach (JsonDocument doc in docs)
            {
                Assert.Equal(AgentJsonEventTypes.Step, doc.RootElement.GetProperty("type").GetString());
                Assert.Equal(TimeSpan.Zero, doc.RootElement.GetProperty("timestamp_utc").GetDateTimeOffset().Offset);
            }
        }
        finally
        {
            foreach (JsonDocument doc in docs)
                doc.Dispose();
        }
    }

    [Fact]
    public async Task ExecuteAsync_WithJsonEventsAndInvalidArgsOrMissingPrompt_EmitsStructuredErrorAndRunComplete()
    {
        // 1. Missing prompt
        using (var outWriter = new StringWriter())
        {
            int exitCode = await AgentCommandHandler.ExecuteAsync(
                ["--json-events"],
                httpClient: null,
                eventOutput: outWriter);

            Assert.Equal(1, exitCode);
            string raw = outWriter.ToString();
            Assert.DoesNotContain("GLACIER.AGENT", raw);

            List<JsonDocument> docs = ParseNdjsonLines(raw);
            try
            {
                Assert.Equal(2, docs.Count);
                Assert.Equal(AgentJsonEventTypes.Error, docs[0].RootElement.GetProperty("type").GetString());
                Assert.Contains("Missing agent task prompt", docs[0].RootElement.GetProperty("message").GetString());
                Assert.False(docs[0].RootElement.GetProperty("success").GetBoolean());

                Assert.Equal(AgentJsonEventTypes.RunComplete, docs[1].RootElement.GetProperty("type").GetString());
                Assert.Equal(1, docs[1].RootElement.GetProperty("exit_code").GetInt32());
                Assert.False(docs[1].RootElement.GetProperty("success").GetBoolean());
            }
            finally
            {
                foreach (JsonDocument d in docs) d.Dispose();
            }
        }

        // 2. Unknown / invalid CLI option with --json-events
        using (var outWriter = new StringWriter())
        {
            int exitCode = await AgentCommandHandler.ExecuteAsync(
                ["--json-events", "--unknown-flag", "hello"],
                httpClient: null,
                eventOutput: outWriter);

            Assert.Equal(1, exitCode);
            List<JsonDocument> docs = ParseNdjsonLines(outWriter.ToString());
            try
            {
                Assert.Equal(2, docs.Count);
                Assert.Equal(AgentJsonEventTypes.Error, docs[0].RootElement.GetProperty("type").GetString());
                Assert.Contains("--unknown-flag", docs[0].RootElement.GetProperty("message").GetString());

                Assert.Equal(AgentJsonEventTypes.RunComplete, docs[1].RootElement.GetProperty("type").GetString());
                Assert.Equal(1, docs[1].RootElement.GetProperty("exit_code").GetInt32());
                Assert.False(docs[1].RootElement.GetProperty("success").GetBoolean());
            }
            finally
            {
                foreach (JsonDocument d in docs) d.Dispose();
            }
        }

        // 3. Invalid --max-steps value with --json-events
        using (var outWriter = new StringWriter())
        {
            int exitCode = await AgentCommandHandler.ExecuteAsync(
                ["--json-events", "--max-steps", "0", "hello"],
                httpClient: null,
                eventOutput: outWriter);

            Assert.Equal(1, exitCode);
            List<JsonDocument> docs = ParseNdjsonLines(outWriter.ToString());
            try
            {
                Assert.Contains(docs, d => d.RootElement.GetProperty("type").GetString() == AgentJsonEventTypes.Error);
                JsonDocument last = docs[^1];
                Assert.Equal(AgentJsonEventTypes.RunComplete, last.RootElement.GetProperty("type").GetString());
                Assert.Equal(1, last.RootElement.GetProperty("exit_code").GetInt32());
            }
            finally
            {
                foreach (JsonDocument d in docs) d.Dispose();
            }
        }

        // 4. Missing local model file with --json-events via Console.Out redirection
        var origOut = Console.Out;
        var origErr = Console.Error;
        using var stdOut = new StringWriter();
        using var stdErr = new StringWriter();
        Console.SetOut(stdOut);
        Console.SetError(stdErr);
        try
        {
            int exitCode = await AgentCommandHandler.ExecuteAsync(["--json-events", "--model", "does_not_exist_json_events.gguf", "hello"]);
            Assert.Equal(1, exitCode);
            Assert.Empty(stdErr.ToString());

            List<JsonDocument> docs = ParseNdjsonLines(stdOut.ToString());
            try
            {
                Assert.Equal(AgentJsonEventTypes.Error, docs[0].RootElement.GetProperty("type").GetString());
                Assert.Contains("Model file not found", docs[0].RootElement.GetProperty("message").GetString());
                Assert.Equal(AgentJsonEventTypes.RunComplete, docs[^1].RootElement.GetProperty("type").GetString());
                Assert.Equal(1, docs[^1].RootElement.GetProperty("exit_code").GetInt32());
            }
            finally
            {
                foreach (JsonDocument d in docs) d.Dispose();
            }
        }
        finally
        {
            Console.SetOut(origOut);
            Console.SetError(origErr);
        }
    }

    [Fact]
    public async Task ExecuteAsync_WithJsonEvents_DirectiveToolExecution_SuppressesBannerAndStreamsNdjson()
    {
        var origOut = Console.Out;
        using var stdOut = new StringWriter();
        Console.SetOut(stdOut);

        try
        {
            int exitCode = await AgentCommandHandler.ExecuteAsync(["--json-events", "CALL ping: {}"]);
            Assert.Equal(0, exitCode);

            string raw = stdOut.ToString();
            Assert.DoesNotContain("GLACIER.AGENT", raw);
            Assert.DoesNotContain("[Agent Output]", raw);

            List<JsonDocument> docs = ParseNdjsonLines(raw);
            try
            {
                Assert.Equal(AgentJsonEventTypes.RunStart, docs[0].RootElement.GetProperty("type").GetString());
                Assert.Contains(docs, d =>
                    d.RootElement.GetProperty("type").GetString() == AgentJsonEventTypes.ToolCall &&
                    d.RootElement.GetProperty("tool_name").GetString() == "ping");
                Assert.Contains(docs, d =>
                    d.RootElement.GetProperty("type").GetString() == AgentJsonEventTypes.ToolResult &&
                    d.RootElement.GetProperty("tool_name").GetString() == "ping" &&
                    d.RootElement.GetProperty("success").GetBoolean() &&
                    d.RootElement.TryGetProperty("data_json", out var dataProp) &&
                    (dataProp.GetString()?.Contains("pong", StringComparison.Ordinal) ?? false));
                Assert.Contains(docs, d =>
                    d.RootElement.GetProperty("type").GetString() == AgentJsonEventTypes.AssistantMessage &&
                    (d.RootElement.GetProperty("message").GetString()?.Contains("pong", StringComparison.Ordinal) ?? false));

                JsonDocument last = docs[^1];
                Assert.Equal(AgentJsonEventTypes.RunComplete, last.RootElement.GetProperty("type").GetString());
                Assert.Equal(0, last.RootElement.GetProperty("exit_code").GetInt32());
                Assert.True(last.RootElement.GetProperty("success").GetBoolean());
            }
            finally
            {
                foreach (JsonDocument d in docs) d.Dispose();
            }
        }
        finally
        {
            Console.SetOut(origOut);
        }
    }

    [Fact]
    public async Task ExecuteAsync_WithJsonEvents_RemoteMultiStepToolLoop_StreamsLifecycleEventsCleanly()
    {
        int chatStep = 0;
        using var handler = new StubHttpMessageHandler((req, _, _) =>
        {
            if (req.RequestUri!.AbsolutePath == "/v1/chat/completions")
            {
                int step = Interlocked.Increment(ref chatStep);
                string contentJson = step == 1
                    ? "{\\\"tool\\\":\\\"ping\\\",\\\"arguments\\\":{}}"
                    : "Ping succeeded cleanly.";
                return JsonResponse(
                    HttpStatusCode.OK,
                    $"{{\"choices\":[{{\"message\":{{\"role\":\"assistant\",\"content\":\"{contentJson}\"}}}}]}}");
            }
            return JsonResponse(HttpStatusCode.NotFound, "{}");
        });
        using var client = new HttpClient(handler);

        var origOut = Console.Out;
        using var stdOut = new StringWriter();
        Console.SetOut(stdOut);
        try
        {
            int exitCode = await AgentCommandHandler.ExecuteAsync(
                ["--json-events", "--endpoint", "http://127.0.0.1:19123", "--model", "qwen3-4b", "--max-steps", "4", "Run ping"],
                httpClient: client);

            Assert.Equal(0, exitCode);
            Assert.Equal(2, chatStep);

            string raw = stdOut.ToString();
            Assert.DoesNotContain("GLACIER.AGENT", raw);
            Assert.DoesNotContain("LLM Backend:", raw);

            List<JsonDocument> docs = ParseNdjsonLines(raw);
            try
            {
                Assert.Equal(AgentJsonEventTypes.RunStart, docs[0].RootElement.GetProperty("type").GetString());
                Assert.Contains(docs, d =>
                    d.RootElement.GetProperty("type").GetString() == AgentJsonEventTypes.ToolCall &&
                    d.RootElement.GetProperty("tool_name").GetString() == "ping");
                Assert.Contains(docs, d =>
                    d.RootElement.GetProperty("type").GetString() == AgentJsonEventTypes.ToolResult &&
                    d.RootElement.GetProperty("tool_name").GetString() == "ping");
                Assert.Contains(docs, d =>
                    d.RootElement.GetProperty("type").GetString() == AgentJsonEventTypes.AssistantMessage &&
                    d.RootElement.GetProperty("message").GetString() == "Ping succeeded cleanly.");

                JsonDocument last = docs[^1];
                Assert.Equal(AgentJsonEventTypes.RunComplete, last.RootElement.GetProperty("type").GetString());
                Assert.Equal(0, last.RootElement.GetProperty("exit_code").GetInt32());
                Assert.True(last.RootElement.GetProperty("success").GetBoolean());
            }
            finally
            {
                foreach (JsonDocument d in docs) d.Dispose();
            }
        }
        finally
        {
            Console.SetOut(origOut);
        }
    }

    [Fact]
    public async Task ExecuteAsync_WithJsonEvents_RemoteAuthError_EmitsErrorAndRunCompleteExitOne()
    {
        using var handler = new StubHttpMessageHandler((_, _, _) =>
            JsonResponse(HttpStatusCode.Unauthorized, "{\"error\":\"invalid token\"}"));
        using var client = new HttpClient(handler);

        using var outWriter = new StringWriter();
        int exitCode = await AgentCommandHandler.ExecuteAsync(
            ["--json-events", "--endpoint", "http://127.0.0.1:19124", "--model", "qwen3-4b", "--api-key", "bad", "Run ping"],
            httpClient: client,
            eventOutput: outWriter);

        Assert.Equal(1, exitCode);
        List<JsonDocument> docs = ParseNdjsonLines(outWriter.ToString());
        try
        {
            Assert.Equal(AgentJsonEventTypes.RunStart, docs[0].RootElement.GetProperty("type").GetString());
            Assert.Contains(docs, d =>
                d.RootElement.GetProperty("type").GetString() == AgentJsonEventTypes.Error &&
                (d.RootElement.GetProperty("message").GetString()?.Contains("401", StringComparison.Ordinal) ?? false));
            Assert.Equal(AgentJsonEventTypes.RunComplete, docs[^1].RootElement.GetProperty("type").GetString());
            Assert.Equal(1, docs[^1].RootElement.GetProperty("exit_code").GetInt32());
            Assert.False(docs[^1].RootElement.GetProperty("success").GetBoolean());
        }
        finally
        {
            foreach (JsonDocument d in docs) d.Dispose();
        }
    }

    [Fact]
    public void PrintHelp_DocumentsJsonEventsFlag()
    {
        var origOut = Console.Out;
        using var stdOut = new StringWriter();
        Console.SetOut(stdOut);
        try
        {
            AgentCommandHandler.PrintHelp();
            Assert.Contains("--json-events", stdOut.ToString());
            Assert.Contains("--prompt-file", stdOut.ToString());
            Assert.Contains("--stdin", stdOut.ToString());
        }
        finally
        {
            Console.SetOut(origOut);
        }
    }

    [Fact]
    public async Task ExecuteAsync_WithPromptFileAndPipedStdin_ExecutesCleanlyInJsonEventsMode()
    {
        string tempFile = Path.Combine(Path.GetTempPath(), $"glacier_cli_prompt_{Guid.NewGuid():N}.txt");
        await File.WriteAllTextAsync(tempFile, "CALL ping: {}\n");
        try
        {
            using var fileOut = new StringWriter();
            int fileExit = await AgentCommandHandler.ExecuteAsync(
                ["--json-events", "--prompt-file", tempFile],
                httpClient: null,
                eventOutput: fileOut);

            Assert.Equal(0, fileExit);
            List<JsonDocument> fileDocs = ParseNdjsonLines(fileOut.ToString());
            try
            {
                Assert.Contains(fileDocs, d =>
                    d.RootElement.GetProperty("type").GetString() == AgentJsonEventTypes.ToolResult &&
                    d.RootElement.GetProperty("tool_name").GetString() == "ping");
                Assert.Equal(0, fileDocs[^1].RootElement.GetProperty("exit_code").GetInt32());
            }
            finally
            {
                foreach (JsonDocument d in fileDocs) d.Dispose();
            }

            using var stdinOut = new StringWriter();
            using var stdinReader = new StringReader("CALL ping: {}");
            int stdinExit = await AgentCommandHandler.ExecuteAsync(
                ["--json-events", "--stdin"],
                httpClient: null,
                eventOutput: stdinOut,
                promptInput: stdinReader);

            Assert.Equal(0, stdinExit);
            List<JsonDocument> stdinDocs = ParseNdjsonLines(stdinOut.ToString());
            try
            {
                Assert.Contains(stdinDocs, d =>
                    d.RootElement.GetProperty("type").GetString() == AgentJsonEventTypes.ToolResult &&
                    d.RootElement.GetProperty("tool_name").GetString() == "ping");
                Assert.Equal(0, stdinDocs[^1].RootElement.GetProperty("exit_code").GetInt32());
            }
            finally
            {
                foreach (JsonDocument d in stdinDocs) d.Dispose();
            }

            using var dashOut = new StringWriter();
            using var dashReader = new StringReader("CALL ping: {}");
            int dashExit = await AgentCommandHandler.ExecuteAsync(
                ["--json-events", "--prompt-file", "-"],
                httpClient: null,
                eventOutput: dashOut,
                promptInput: dashReader);

            Assert.Equal(0, dashExit);
            List<JsonDocument> dashDocs = ParseNdjsonLines(dashOut.ToString());
            try
            {
                Assert.Contains(dashDocs, d =>
                    d.RootElement.GetProperty("type").GetString() == AgentJsonEventTypes.ToolResult &&
                    d.RootElement.GetProperty("tool_name").GetString() == "ping");
                Assert.Equal(0, dashDocs[^1].RootElement.GetProperty("exit_code").GetInt32());
            }
            finally
            {
                foreach (JsonDocument d in dashDocs) d.Dispose();
            }

            using var missingOut = new StringWriter();
            int missingExit = await AgentCommandHandler.ExecuteAsync(
                ["--json-events"],
                httpClient: null,
                eventOutput: missingOut,
                promptInput: null);
            Assert.Equal(1, missingExit);
        }
        finally
        {
            if (File.Exists(tempFile)) File.Delete(tempFile);
        }
    }

    private sealed class RepeatingCharReader(char ch, long totalChars) : TextReader
    {
        private readonly long _totalChars = totalChars;
        private long _remaining = totalChars;

        public long CharsRead => _totalChars - _remaining;

        public override int Read(char[] buffer, int index, int count)
        {
            if (_remaining <= 0) return 0;
            int toCopy = (int)Math.Min(count, _remaining);
            Array.Fill(buffer, ch, index, toCopy);
            _remaining -= toCopy;
            return toCopy;
        }

        public override ValueTask<int> ReadAsync(Memory<char> buffer, CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (_remaining <= 0) return ValueTask.FromResult(0);
            int toCopy = (int)Math.Min(buffer.Length, _remaining);
            buffer.Span[..toCopy].Fill(ch);
            _remaining -= toCopy;
            return ValueTask.FromResult(toCopy);
        }
    }

    private sealed class BlockingCancelReader : TextReader
    {
        public override async ValueTask<int> ReadAsync(Memory<char> buffer, CancellationToken cancellationToken = default)
        {
            await Task.Delay(Timeout.Infinite, cancellationToken).ConfigureAwait(false);
            return 0;
        }
    }

    private sealed class ThrowingTextWriter(Exception toThrow) : TextWriter
    {
        public override Encoding Encoding => Encoding.UTF8;
        public override void Write(string? value) => throw toThrow;
        public override void Write(char value) => throw toThrow;
        public override void Flush() => throw toThrow;
    }

    private static void AssertStrictLfNdjson(string raw, int expectedMinLines = 1)
    {
        Assert.NotEmpty(raw);
        Assert.DoesNotContain("\r", raw, StringComparison.Ordinal);
        Assert.EndsWith("\n", raw, StringComparison.Ordinal);
        string[] lines = raw.Split('\n', StringSplitOptions.RemoveEmptyEntries);
        Assert.True(lines.Length >= expectedMinLines, $"Expected at least {expectedMinLines} NDJSON lines, got {lines.Length}.");
        foreach (string line in lines)
        {
            using JsonDocument doc = JsonDocument.Parse(line);
            Assert.True(doc.RootElement.TryGetProperty("type", out var typeProp));
            Assert.False(string.IsNullOrWhiteSpace(typeProp.GetString()));
            Assert.True(doc.RootElement.TryGetProperty("timestamp_utc", out var tsProp));
            Assert.Equal(TimeSpan.Zero, tsProp.GetDateTimeOffset().Offset);
            AgentJsonEvent? rt = JsonSerializer.Deserialize(line, AgentEventsJsonContext.Default.AgentJsonEvent);
            Assert.NotNull(rt);
        }
    }

    [Fact]
    public void AgentJsonEventWriter_AllEventTypes_StrictLfEvenWithCrlfNewLine_AndDataJsonCap()
    {
        using var sw = new StringWriter { NewLine = "\r\n" };
        var writer = new AgentJsonEventWriter(sw);

        string maxOkJson = "{\"k\":\"" + new string('a', AgentJsonEventWriter.MaxDataJsonChars - 8) + "\"}";
        Assert.Equal(AgentJsonEventWriter.MaxDataJsonChars, maxOkJson.Length);
        string tooBigJson = "{\"k\":\"" + new string('b', AgentJsonEventWriter.MaxDataJsonChars) + "\"}";
        Assert.True(tooBigJson.Length > AgentJsonEventWriter.MaxDataJsonChars);

        writer.WriteRunStart("s1", "hello", dataJson: maxOkJson);
        writer.WriteStep("s1", 1, "thinking", dataJson: tooBigJson);
        writer.WriteToolCall("s1", 2, "ping", dataJson: "{}", message: "calling");
        writer.WriteToolResult("s1", 3, "ping", success: false, message: "failed", dataJson: tooBigJson);
        writer.WriteAssistantMessage("s1", "line1\r\nline2", success: false, toolName: "ping");
        writer.WriteError("boom", sessionId: "s1", step: 4, dataJson: "{\"err\":1}");
        writer.WriteRunComplete(exitCode: 1, success: false, sessionId: "s1", elapsedMs: double.NaN, message: "incomplete");
        writer.WriteRunComplete(exitCode: 1, success: false, sessionId: "s1", elapsedMs: double.PositiveInfinity, message: "inf");
        writer.WriteRunComplete(exitCode: 1, success: false, sessionId: "s1", elapsedMs: double.NegativeInfinity, message: "neginf");

        string raw = sw.ToString();
        AssertStrictLfNdjson(raw, expectedMinLines: 9);

        List<JsonDocument> docs = ParseNdjsonLines(raw);
        try
        {
            Assert.Equal(AgentJsonEventTypes.RunStart, docs[0].RootElement.GetProperty("type").GetString());
            Assert.Equal(maxOkJson, docs[0].RootElement.GetProperty("data_json").GetString());

            Assert.Equal(AgentJsonEventTypes.Step, docs[1].RootElement.GetProperty("type").GetString());
            Assert.False(docs[1].RootElement.TryGetProperty("data_json", out _));

            Assert.Equal(AgentJsonEventTypes.ToolCall, docs[2].RootElement.GetProperty("type").GetString());
            Assert.Equal("{}", docs[2].RootElement.GetProperty("data_json").GetString());

            Assert.Equal(AgentJsonEventTypes.ToolResult, docs[3].RootElement.GetProperty("type").GetString());
            Assert.False(docs[3].RootElement.GetProperty("success").GetBoolean());
            Assert.False(docs[3].RootElement.TryGetProperty("data_json", out _));

            Assert.Equal(AgentJsonEventTypes.AssistantMessage, docs[4].RootElement.GetProperty("type").GetString());
            Assert.Equal("line1\r\nline2", docs[4].RootElement.GetProperty("message").GetString());

            Assert.Equal(AgentJsonEventTypes.Error, docs[5].RootElement.GetProperty("type").GetString());
            Assert.False(docs[5].RootElement.GetProperty("success").GetBoolean());

            Assert.Equal(AgentJsonEventTypes.RunComplete, docs[6].RootElement.GetProperty("type").GetString());
            Assert.False(docs[6].RootElement.TryGetProperty("elapsed_ms", out _));
            Assert.False(docs[7].RootElement.TryGetProperty("elapsed_ms", out _));
            Assert.False(docs[8].RootElement.TryGetProperty("elapsed_ms", out _));
        }
        finally
        {
            foreach (JsonDocument d in docs) d.Dispose();
        }
    }

    [Fact]
    public void AgentJsonEventWriter_SwallowsBrokenPipeAndObjectDisposedExceptions()
    {
        var ioWriter = new AgentJsonEventWriter(new ThrowingTextWriter(new IOException("Broken pipe")));
        ioWriter.WriteRunStart("s1", "hello");
        ioWriter.WriteRunComplete(0, true, "s1");

        var disposedWriter = new AgentJsonEventWriter(new ThrowingTextWriter(new ObjectDisposedException("stdout")));
        disposedWriter.WriteError("err", "s1");
    }

    [Fact]
    public async Task ExecuteAsync_WithJsonEvents_NonCancellationException_EmitsErrorAndRunCompleteFalse()
    {
        using var handler = new StubHttpMessageHandler((_, _, _) =>
            throw new InvalidOperationException("simulated backend explosion"));
        using var client = new HttpClient(handler);

        using var outWriter = new StringWriter { NewLine = "\r\n" };
        int exitCode = await AgentCommandHandler.ExecuteAsync(
            ["--json-events", "--endpoint", "http://127.0.0.1:19130", "--model", "qwen3", "hello"],
            httpClient: client,
            eventOutput: outWriter);

        Assert.Equal(1, exitCode);
        string raw = outWriter.ToString();
        AssertStrictLfNdjson(raw, expectedMinLines: 3);

        List<JsonDocument> docs = ParseNdjsonLines(raw);
        try
        {
            Assert.Equal(AgentJsonEventTypes.RunStart, docs[0].RootElement.GetProperty("type").GetString());
            Assert.Contains(docs, d =>
                d.RootElement.GetProperty("type").GetString() == AgentJsonEventTypes.Error &&
                (d.RootElement.GetProperty("message").GetString()?.Contains("simulated backend explosion", StringComparison.Ordinal) ?? false));
            Assert.Equal(AgentJsonEventTypes.RunComplete, docs[^1].RootElement.GetProperty("type").GetString());
            Assert.Equal(1, docs[^1].RootElement.GetProperty("exit_code").GetInt32());
            Assert.False(docs[^1].RootElement.GetProperty("success").GetBoolean());
        }
        finally
        {
            foreach (JsonDocument d in docs) d.Dispose();
        }
    }

    [Fact]
    public async Task ExecuteAsync_WithJsonEvents_CancellationDuringRemoteAndStdin_EmitsExit130AndFalse()
    {
        // 1. Cancelled during remote execution
        using (var cts = new CancellationTokenSource())
        {
            using var handler = new StubHttpMessageHandler((_, _, _) =>
            {
                cts.Cancel();
                throw new OperationCanceledException(cts.Token);
            });
            using var client = new HttpClient(handler);
            using var outWriter = new StringWriter();

            int exitCode = await AgentCommandHandler.ExecuteAsync(
                ["--json-events", "--endpoint", "http://127.0.0.1:19131", "--model", "qwen3", "hello"],
                httpClient: client,
                cancellationToken: cts.Token,
                eventOutput: outWriter);

            Assert.Equal(130, exitCode);
            string raw = outWriter.ToString();
            AssertStrictLfNdjson(raw, expectedMinLines: 3);
            List<JsonDocument> docs = ParseNdjsonLines(raw);
            try
            {
                Assert.Equal(AgentJsonEventTypes.RunComplete, docs[^1].RootElement.GetProperty("type").GetString());
                Assert.Equal(130, docs[^1].RootElement.GetProperty("exit_code").GetInt32());
                Assert.False(docs[^1].RootElement.GetProperty("success").GetBoolean());
                Assert.Equal("cancelled", docs[^1].RootElement.GetProperty("message").GetString());
            }
            finally
            {
                foreach (JsonDocument d in docs) d.Dispose();
            }
        }

        // 2. Cancelled during --stdin read
        using (var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(50)))
        {
            using var outWriter = new StringWriter();
            using var reader = new BlockingCancelReader();

            int exitCode = await AgentCommandHandler.ExecuteAsync(
                ["--json-events", "--stdin"],
                httpClient: null,
                cancellationToken: cts.Token,
                eventOutput: outWriter,
                promptInput: reader);

            Assert.Equal(130, exitCode);
            string raw = outWriter.ToString();
            AssertStrictLfNdjson(raw, expectedMinLines: 2);
            List<JsonDocument> docs = ParseNdjsonLines(raw);
            try
            {
                Assert.Equal(AgentJsonEventTypes.Error, docs[0].RootElement.GetProperty("type").GetString());
                Assert.Equal(AgentJsonEventTypes.RunComplete, docs[^1].RootElement.GetProperty("type").GetString());
                Assert.Equal(130, docs[^1].RootElement.GetProperty("exit_code").GetInt32());
                Assert.False(docs[^1].RootElement.GetProperty("success").GetBoolean());
            }
            finally
            {
                foreach (JsonDocument d in docs) d.Dispose();
            }
        }
    }

    [Fact]
    public async Task IncompleteRunsAndUnknownDirectiveTool_NeverEmitSuccessTrue()
    {
        // Pure contract checks
        Assert.False(AgentCommandHandler.ComputeRunSuccess(new AgentResponse("{\"status\":\"ok\"}", IsCompleted: false, ToolCallName: "ping")));
        Assert.False(AgentCommandHandler.ComputeRunSuccess(new AgentResponse("ok", IsCompleted: true, ToolCallName: "verify")
        {
            VerificationStatus = VerificationStatus.Failed
        }));
        Assert.False(AgentCommandHandler.ComputeRunSuccess(new AgentResponse("ok", IsCompleted: true, ToolCallName: "verify")
        {
            VerificationStatus = VerificationStatus.CircuitBreakerTripped
        }));
        Assert.True(AgentCommandHandler.ComputeRunSuccess(new AgentResponse("ok", IsCompleted: true)));

        Assert.False(AgentCommandHandler.ShouldMarkDirectiveStepCompleted(
            new AgentResponse("{\"ok\":true}", IsCompleted: false, ToolCallName: "ping"),
            sawToolCompleted: true,
            sawToolFailed: true));
        Assert.False(AgentCommandHandler.ShouldMarkDirectiveStepCompleted(
            new AgentResponse("{\"ok\":true}", IsCompleted: false, ToolCallName: "ping"),
            sawToolCompleted: false,
            sawToolFailed: false));
        Assert.False(AgentCommandHandler.ShouldMarkDirectiveStepCompleted(
            new AgentResponse("Error: boom", IsCompleted: false, ToolCallName: "ping"),
            sawToolCompleted: true,
            sawToolFailed: false));
        Assert.False(AgentCommandHandler.ShouldMarkDirectiveStepCompleted(
            new AgentResponse("{\"ok\":true}", IsCompleted: false, ToolCallName: "ping") { VerificationStatus = VerificationStatus.Failed },
            sawToolCompleted: true,
            sawToolFailed: false));
        Assert.True(AgentCommandHandler.ShouldMarkDirectiveStepCompleted(
            new AgentResponse("{\"status\":\"pong\"}", IsCompleted: false, ToolCallName: "ping"),
            sawToolCompleted: true,
            sawToolFailed: false));

        // End-to-end unregistered tool directive must emit tool_result(success:false) and run_complete(exit_code:1, success:false)
        using var outWriter = new StringWriter();
        int exitCode = await AgentCommandHandler.ExecuteAsync(
            ["--json-events", "CALL does_not_exist: {}"],
            httpClient: null,
            eventOutput: outWriter);

        Assert.Equal(1, exitCode);
        string raw = outWriter.ToString();
        AssertStrictLfNdjson(raw, expectedMinLines: 3);

        List<JsonDocument> docs = ParseNdjsonLines(raw);
        try
        {
            Assert.Contains(docs, d =>
                d.RootElement.GetProperty("type").GetString() == AgentJsonEventTypes.ToolResult &&
                !d.RootElement.GetProperty("success").GetBoolean());
            Assert.Equal(AgentJsonEventTypes.RunComplete, docs[^1].RootElement.GetProperty("type").GetString());
            Assert.Equal(1, docs[^1].RootElement.GetProperty("exit_code").GetInt32());
            Assert.False(docs[^1].RootElement.GetProperty("success").GetBoolean());
        }
        finally
        {
            foreach (JsonDocument d in docs) d.Dispose();
        }
    }

    [Fact]
    public async Task ReadBounded_AndPromptInputCaps_EnforceCharAndUtf8ByteLimitsWithoutOom()
    {
        // Multi-byte UTF-8 emojis (4 bytes / 2 UTF-16 chars each) split across reads
        string twoEmojis = "\U0001F600\U0001F601"; // 4 chars, 8 UTF-8 bytes
        using (var reader = new StringReader(twoEmojis))
        {
            Assert.Null(await AgentCommandHandler.ReadBoundedAsync(reader, maxChars: 10, maxBytes: 7, CancellationToken.None));
        }
        using (var reader = new StringReader(twoEmojis))
        {
            Assert.Equal(twoEmojis, await AgentCommandHandler.ReadBoundedAsync(reader, maxChars: 4, maxBytes: 8, CancellationToken.None));
        }
        using (var reader = new StringReader(twoEmojis))
        {
            Assert.Null(await AgentCommandHandler.ReadBoundedAsync(reader, maxChars: 3, maxBytes: 16, CancellationToken.None));
        }

        // End-to-end oversized --stdin stops promptly without consuming entire stream
        long hugeLength = (long)AgentCommandHandler.MaxPromptChars * 4;
        using var hugeReader = new RepeatingCharReader('a', hugeLength);
        using var stdinOut = new StringWriter();
        int stdinExit = await AgentCommandHandler.ExecuteAsync(
            ["--json-events", "--stdin"],
            httpClient: null,
            eventOutput: stdinOut,
            promptInput: hugeReader);

        Assert.Equal(1, stdinExit);
        Assert.True(hugeReader.CharsRead <= AgentCommandHandler.MaxPromptChars + 4096);
        AssertStrictLfNdjson(stdinOut.ToString(), expectedMinLines: 2);
        Assert.Contains("exceeds maximum size", stdinOut.ToString(), StringComparison.OrdinalIgnoreCase);

        // End-to-end oversized --prompt-file rejected cleanly
        string tempFile = Path.Combine(Path.GetTempPath(), $"glacier_cli_big_{Guid.NewGuid():N}.txt");
        try
        {
            await using (var fs = new FileStream(tempFile, FileMode.Create, FileAccess.Write, FileShare.None))
            {
                fs.SetLength(AgentCommandHandler.MaxPromptBytes + 1L);
            }

            using var fileOut = new StringWriter();
            int fileExit = await AgentCommandHandler.ExecuteAsync(
                ["--json-events", "--prompt-file", tempFile],
                httpClient: null,
                eventOutput: fileOut);

            Assert.Equal(1, fileExit);
            AssertStrictLfNdjson(fileOut.ToString(), expectedMinLines: 2);
            Assert.Contains("exceeds maximum size", fileOut.ToString(), StringComparison.OrdinalIgnoreCase);

            // Conflicts & invalid path chars
            using var conflictOut = new StringWriter();
            Assert.Equal(1, await AgentCommandHandler.ExecuteAsync(
                ["--json-events", "--prompt-file", tempFile, "positional"],
                httpClient: null,
                eventOutput: conflictOut));
            AssertStrictLfNdjson(conflictOut.ToString(), expectedMinLines: 2);

            using var bothFlagsOut = new StringWriter();
            Assert.Equal(1, await AgentCommandHandler.ExecuteAsync(
                ["--json-events", "--prompt-file", tempFile, "--stdin"],
                httpClient: null,
                eventOutput: bothFlagsOut));
            AssertStrictLfNdjson(bothFlagsOut.ToString(), expectedMinLines: 2);

            using var invalidPathOut = new StringWriter();
            Assert.Equal(1, await AgentCommandHandler.ExecuteAsync(
                ["--json-events", "--prompt-file", "bad\0path.txt"],
                httpClient: null,
                eventOutput: invalidPathOut));
            AssertStrictLfNdjson(invalidPathOut.ToString(), expectedMinLines: 2);
        }
        finally
        {
            if (File.Exists(tempFile)) File.Delete(tempFile);
        }
    }

    [Theory]
    [InlineData("https://api.example.com/v1", true)]
    [InlineData("http://localhost:8080/v1", true)]
    [InlineData("http://127.0.0.1:8080/v1", true)]
    [InlineData("http://[::1]:8080/v1", true)]
    [InlineData("http://api.example.com/v1", false)]
    [InlineData("http://192.168.1.50:8080/v1", false)]
    [InlineData("http://localhost.evil.com:8080/v1", false)]
    [InlineData("http://127.0.0.1.nip.io:8080/v1", false)]
    [InlineData("http://0.0.0.0:8080/v1", false)]
    [InlineData("ftp://localhost:8080/v1", false)]
    public void IsSecureOrLoopbackUri_ValidatesSchemeAndLoopbackStrictly(string url, bool expected)
    {
        Assert.Equal(expected, AgentCommandHandler.IsSecureOrLoopbackUri(new Uri(url)));
    }

    [Theory]
    [InlineData("http://api.example.com/v1")]
    [InlineData("http://192.168.1.50:8080/v1")]
    [InlineData("http://localhost.evil.com:8080/v1")]
    [InlineData("http://0.0.0.0:8080/v1")]
    public async Task ExecuteAsync_WithApiKeyAndPlainHttpNonLoopback_RejectsWithoutSendingRequest(string endpoint)
    {
        int calls = 0;
        using var handler = new StubHttpMessageHandler((_, _, _) =>
        {
            Interlocked.Increment(ref calls);
            return JsonResponse(HttpStatusCode.OK, "{}");
        });
        using var client = new HttpClient(handler);
        using var outWriter = new StringWriter();

        int exitCode = await AgentCommandHandler.ExecuteAsync(
            ["--json-events", "--endpoint", endpoint, "--model", "qwen3", "--api-key", "sk-secret", "hello"],
            httpClient: client,
            eventOutput: outWriter);

        Assert.Equal(1, exitCode);
        Assert.Equal(0, calls);
        string raw = outWriter.ToString();
        AssertStrictLfNdjson(raw, expectedMinLines: 2);
        Assert.Contains("plain HTTP", raw, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task ExecuteAsync_WithApiKeyAndHttpsOrLoopback_AndAutoNpuInsecureCandidate_EnforcesBearerGuard()
    {
        // 1. HTTPS endpoint allowed and forwards Bearer token
        string? seenHttpsAuth = null;
        using (var handler = new StubHttpMessageHandler((req, _, _) =>
        {
            seenHttpsAuth = req.Headers.Authorization?.ToString();
            return JsonResponse(HttpStatusCode.OK, "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"secure ok\"}}]}");
        }))
        using (var client = new HttpClient(handler))
        using (var outWriter = new StringWriter())
        {
            int exitCode = await AgentCommandHandler.ExecuteAsync(
                ["--json-events", "--endpoint", "https://api.example.com/v1", "--model", "qwen3", "--api-key", "sk-https", "hello"],
                httpClient: client,
                eventOutput: outWriter);

            Assert.Equal(0, exitCode);
            Assert.Equal("Bearer sk-https", seenHttpsAuth);
            AssertStrictLfNdjson(outWriter.ToString(), expectedMinLines: 3);
        }

        // 2. IPv6 loopback allowed and forwards Bearer token
        string? seenIpv6Auth = null;
        using (var handler = new StubHttpMessageHandler((req, _, _) =>
        {
            seenIpv6Auth = req.Headers.Authorization?.ToString();
            return JsonResponse(HttpStatusCode.OK, "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"ipv6 ok\"}}]}");
        }))
        using (var client = new HttpClient(handler))
        using (var outWriter = new StringWriter())
        {
            int exitCode = await AgentCommandHandler.ExecuteAsync(
                ["--json-events", "--endpoint", "http://[::1]:19135/v1", "--model", "qwen3", "--api-key", "sk-v6", "hello"],
                httpClient: client,
                eventOutput: outWriter);

            Assert.Equal(0, exitCode);
            Assert.Equal("Bearer sk-v6", seenIpv6Auth);
            AssertStrictLfNdjson(outWriter.ToString(), expectedMinLines: 3);
        }

        // 3. auto-npu with custom non-loopback plain-HTTP candidate must NEVER leak Bearer during probe and must refuse remote run
        NpuSidecarDiscovery.InvalidateCache();
        string? probeAuth = "NOT_CALLED";
        int chatCalls = 0;
        using (var handler = new StubHttpMessageHandler((req, _, _) =>
        {
            if (req.RequestUri!.AbsolutePath == "/v1/models")
            {
                probeAuth = req.Headers.Authorization?.ToString();
                return JsonResponse(HttpStatusCode.OK, "{\"data\":[{\"id\":\"qwen3\"}]}");
            }
            Interlocked.Increment(ref chatCalls);
            return JsonResponse(HttpStatusCode.OK, "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"should not run\"}}]}");
        }))
        using (var client = new HttpClient(handler))
        using (var outWriter = new StringWriter())
        {
            var insecureCandidates = new (string, NpuSidecarRuntime)[]
            {
                ("http://untrusted.example.com:8000", NpuSidecarRuntime.LemonadeServer)
            };

            int exitCode = await AgentCommandHandler.ExecuteAsync(
                ["--json-events", "--npu", "--api-key", "sk-never-leak", "hello"],
                httpClient: client,
                npuCandidates: insecureCandidates,
                eventOutput: outWriter);

            Assert.Equal(1, exitCode);
            Assert.Null(probeAuth);
            Assert.Equal(0, chatCalls);
            AssertStrictLfNdjson(outWriter.ToString(), expectedMinLines: 3);
            Assert.Contains("plain HTTP", outWriter.ToString(), StringComparison.OrdinalIgnoreCase);
        }
    }
}

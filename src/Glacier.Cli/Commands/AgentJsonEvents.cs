namespace Glacier.Cli.Commands;

using System;
using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading;

public static class AgentJsonEventTypes
{
    public const string RunStart = "run_start";
    public const string Step = "step";
    public const string ToolCall = "tool_call";
    public const string ToolResult = "tool_result";
    public const string AssistantMessage = "assistant_message";
    public const string Error = "error";
    public const string RunComplete = "run_complete";
}

public sealed record AgentJsonEvent(
    [property: JsonPropertyName("type")] string Type,
    [property: JsonPropertyName("timestamp_utc")] DateTimeOffset TimestampUtc = default,
    [property: JsonPropertyName("session_id")] string? SessionId = null,
    [property: JsonPropertyName("step")] int? Step = null,
    [property: JsonPropertyName("tool_name")] string? ToolName = null,
    [property: JsonPropertyName("success")] bool? Success = null,
    [property: JsonPropertyName("message")] string? Message = null,
    [property: JsonPropertyName("data_json")] string? DataJson = null,
    [property: JsonPropertyName("exit_code")] int? ExitCode = null,
    [property: JsonPropertyName("elapsed_ms")] double? ElapsedMs = null);

[JsonSourceGenerationOptions(
    WriteIndented = false,
    DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(AgentJsonEvent))]
internal partial class AgentEventsJsonContext : JsonSerializerContext
{
}

public sealed class AgentJsonEventWriter
{
    private readonly TextWriter _writer;
    private readonly Lock _sync = new();

    public AgentJsonEventWriter(TextWriter writer)
    {
        _writer = writer ?? throw new ArgumentNullException(nameof(writer));
    }

    public const int MaxDataJsonChars = 64 * 1024;

    public void Write(AgentJsonEvent evt)
    {
        ArgumentNullException.ThrowIfNull(evt);

        DateTimeOffset timestampUtc = evt.TimestampUtc == default
            ? DateTimeOffset.UtcNow
            : evt.TimestampUtc.ToUniversalTime();

        string? safeDataJson = evt.DataJson;
        if (safeDataJson != null && safeDataJson.Length > MaxDataJsonChars)
        {
            safeDataJson = null;
        }

        double? safeElapsedMs = evt.ElapsedMs is { } ms && double.IsFinite(ms) ? ms : null;

        AgentJsonEvent normalized = evt.TimestampUtc.EqualsExact(timestampUtc)
            && ReferenceEquals(safeDataJson, evt.DataJson)
            && evt.ElapsedMs == safeElapsedMs
            ? evt
            : evt with { TimestampUtc = timestampUtc, DataJson = safeDataJson, ElapsedMs = safeElapsedMs };

        string line = JsonSerializer.Serialize(normalized, AgentEventsJsonContext.Default.AgentJsonEvent);

        lock (_sync)
        {
            try
            {
                _writer.Write(line);
                _writer.Write('\n');
                _writer.Flush();
            }
            catch (IOException)
            {
                // Ignore broken-pipe when downstream consumer closes stdout early.
            }
            catch (ObjectDisposedException)
            {
            }
        }
    }

    public void WriteRunStart(string sessionId, string prompt, string? dataJson = null)
        => Write(new AgentJsonEvent(
            Type: AgentJsonEventTypes.RunStart,
            TimestampUtc: DateTimeOffset.UtcNow,
            SessionId: sessionId,
            Message: prompt,
            DataJson: dataJson));

    public void WriteStep(string? sessionId, int step, string message, string? dataJson = null)
        => Write(new AgentJsonEvent(
            Type: AgentJsonEventTypes.Step,
            TimestampUtc: DateTimeOffset.UtcNow,
            SessionId: sessionId,
            Step: step,
            Message: message,
            DataJson: dataJson));

    public void WriteToolCall(string? sessionId, int? step, string toolName, string? dataJson = null, string? message = null)
        => Write(new AgentJsonEvent(
            Type: AgentJsonEventTypes.ToolCall,
            TimestampUtc: DateTimeOffset.UtcNow,
            SessionId: sessionId,
            Step: step,
            ToolName: toolName,
            Message: message,
            DataJson: dataJson));

    public void WriteToolResult(string? sessionId, int? step, string toolName, bool success, string? message = null, string? dataJson = null)
        => Write(new AgentJsonEvent(
            Type: AgentJsonEventTypes.ToolResult,
            TimestampUtc: DateTimeOffset.UtcNow,
            SessionId: sessionId,
            Step: step,
            ToolName: toolName,
            Success: success,
            Message: message,
            DataJson: dataJson));

    public void WriteAssistantMessage(string? sessionId, string message, bool? success = null, string? toolName = null)
        => Write(new AgentJsonEvent(
            Type: AgentJsonEventTypes.AssistantMessage,
            TimestampUtc: DateTimeOffset.UtcNow,
            SessionId: sessionId,
            ToolName: toolName,
            Success: success,
            Message: message));

    public void WriteError(string message, string? sessionId = null, int? step = null, string? dataJson = null)
        => Write(new AgentJsonEvent(
            Type: AgentJsonEventTypes.Error,
            TimestampUtc: DateTimeOffset.UtcNow,
            SessionId: sessionId,
            Step: step,
            Success: false,
            Message: message,
            DataJson: dataJson));

    public void WriteRunComplete(int exitCode, bool success, string? sessionId = null, double? elapsedMs = null, string? message = null)
        => Write(new AgentJsonEvent(
            Type: AgentJsonEventTypes.RunComplete,
            TimestampUtc: DateTimeOffset.UtcNow,
            SessionId: sessionId,
            Success: success,
            Message: message,
            ExitCode: exitCode,
            ElapsedMs: elapsedMs));
}

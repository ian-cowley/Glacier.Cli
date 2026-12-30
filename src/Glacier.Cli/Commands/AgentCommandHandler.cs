namespace Glacier.Cli.Commands;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Agent;
using Glacier.Agent.Llm;
using Glacier.Agent.Recipes;
using Glacier.Agent.Runtime;
using Glacier.Agent.Verification;
using Glacier.Clavier.Engine;
using Glacier.Inference.Engine;
using Glacier.Inference.Hardware;
using Glacier.Inference.Sampling;
using Glacier.MemEx.Models;

public sealed record AgentCliOptions(
    string? Model = null,
    string? Endpoint = null,
    string? ApiKey = null,
    int MaxSteps = 8,
    int MaxTokens = 512,
    string Prompt = "",
    string? ClavierModel = null,
    bool JsonEvents = false,
    string? PromptFile = null,
    bool ReadStdin = false,
    string? RecipePath = null,
    string? OtlpEndpoint = null,
    bool BenchSlip = false);

internal sealed record AgentRemoteResolution(
    string? BaseUrl,
    string? ModelId,
    NpuSidecarRuntime? Runtime,
    bool IsNpuActive,
    string? FallbackReason);

public static class AgentCommandHandler
{
    public static AgentCliOptions ParseOptions(string[] args)
    {
        ArgumentNullException.ThrowIfNull(args);

        string? model = null;
        string? endpoint = null;
        string? apiKey = null;
        string? clavierModel = null;
        int maxSteps = 8;
        int maxTokens = 512;
        bool jsonEvents = false;
        string? promptFile = null;
        bool readStdin = false;
        string? recipePath = null;
        string? otlpEndpoint = null;
        bool benchSlip = false;
        var promptParts = new List<string>();

        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            if (TrySplitEqualsFlag(arg, out string eqFlag, out string eqValue))
            {
                switch (eqFlag)
                {
                    case "-m":
                    case "--model":
                        model = RequireNonEmptyOptionValue(eqFlag, eqValue);
                        break;
                    case "--endpoint":
                        endpoint = RequireNonEmptyOptionValue(eqFlag, eqValue);
                        break;
                    case "--api-key":
                        apiKey = RequireNonEmptyOptionValue(eqFlag, eqValue);
                        break;
                    case "--clavier-model":
                        clavierModel = RequireNonEmptyOptionValue(eqFlag, eqValue);
                        break;
                    case "--max-steps":
                        maxSteps = ParsePositiveInt(eqFlag, RequireNonEmptyOptionValue(eqFlag, eqValue));
                        break;
                    case "-n":
                    case "--tokens":
                    case "--max-tokens":
                        maxTokens = ParsePositiveInt(eqFlag, RequireNonEmptyOptionValue(eqFlag, eqValue));
                        break;
                    case "--json-events":
                        jsonEvents = ParseBool(eqFlag, RequireNonEmptyOptionValue(eqFlag, eqValue));
                        break;
                    case "--prompt-file":
                        promptFile = RequireNonEmptyOptionValue(eqFlag, eqValue);
                        break;
                    case "--stdin":
                        readStdin = ParseBool(eqFlag, RequireNonEmptyOptionValue(eqFlag, eqValue));
                        break;
                    case "--recipe":
                        recipePath = RequireNonEmptyOptionValue(eqFlag, eqValue);
                        break;
                    case "--otlp-endpoint":
                        otlpEndpoint = RequireNonEmptyOptionValue(eqFlag, eqValue);
                        break;
                    case "--benchslip":
                        benchSlip = ParseBool(eqFlag, RequireNonEmptyOptionValue(eqFlag, eqValue));
                        break;
                    default:
                        throw new ArgumentException($"Unknown option '{arg}'.");
                }
                continue;
            }

            switch (arg)
            {
                case "-m":
                case "--model":
                    model = RequireNonEmptyOptionValue(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
                    break;
                case "--endpoint":
                    endpoint = RequireNonEmptyOptionValue(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
                    break;
                case "--npu":
                    endpoint = "auto-npu";
                    break;
                case "--api-key":
                    apiKey = CliOptionHelpers.RequireValue(args, ref i, arg);
                    break;
                case "--clavier-model":
                    clavierModel = RequireNonEmptyOptionValue(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
                    break;
                case "--max-steps":
                    maxSteps = ParsePositiveInt(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
                    break;
                case "-n":
                case "--tokens":
                case "--max-tokens":
                    maxTokens = ParsePositiveInt(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
                    break;
                case "--json-events":
                    jsonEvents = true;
                    break;
                case "--prompt-file":
                    promptFile = RequireNonEmptyOptionValue(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
                    break;
                case "--stdin":
                    readStdin = true;
                    break;
                case "--recipe":
                    recipePath = RequireNonEmptyOptionValue(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
                    break;
                case "--otlp-endpoint":
                    otlpEndpoint = RequireNonEmptyOptionValue(arg, CliOptionHelpers.RequireValue(args, ref i, arg));
                    break;
                case "--benchslip":
                    benchSlip = true;
                    break;
                default:
                    if (arg.StartsWith('-'))
                        throw new ArgumentException($"Unknown option '{arg}'.");
                    promptParts.Add(arg);
                    break;
            }
        }

        return new AgentCliOptions(
            Model: model,
            Endpoint: endpoint,
            ApiKey: apiKey,
            MaxSteps: maxSteps,
            MaxTokens: maxTokens,
            Prompt: string.Join(" ", promptParts).Trim(),
            ClavierModel: clavierModel,
            JsonEvents: jsonEvents,
            PromptFile: promptFile,
            ReadStdin: readStdin,
            RecipePath: recipePath,
            OtlpEndpoint: otlpEndpoint,
            BenchSlip: benchSlip);
    }

    public static Task<int> ExecuteAsync(string[] args)
        => ExecuteAsync(args, httpClient: null, npuCandidates: null, deviceProvider: null, cancellationToken: default, eventOutput: null);

    public static Task<int> ExecuteAsync(string[] args, CancellationToken cancellationToken)
        => ExecuteAsync(args, httpClient: null, npuCandidates: null, deviceProvider: null, cancellationToken: cancellationToken, eventOutput: null);

    internal const int MaxPromptChars = 4 * 1024 * 1024;
    internal const int MaxPromptBytes = 4 * 1024 * 1024;

    // Preserved 5-parameter overload for binary compatibility.
    public static Task<int> ExecuteAsync(
        string[] args,
        HttpClient? httpClient,
        IReadOnlyList<(string BaseUrl, NpuSidecarRuntime Runtime)>? npuCandidates,
        Func<IReadOnlyList<DeviceInfo>>? deviceProvider,
        CancellationToken cancellationToken)
        => ExecuteAsync(args, httpClient, npuCandidates, deviceProvider, cancellationToken, eventOutput: null, promptInput: null);

    public static async Task<int> ExecuteAsync(
        string[] args,
        HttpClient? httpClient,
        IReadOnlyList<(string BaseUrl, NpuSidecarRuntime Runtime)>? npuCandidates = null,
        Func<IReadOnlyList<DeviceInfo>>? deviceProvider = null,
        CancellationToken cancellationToken = default,
        TextWriter? eventOutput = null,
        TextReader? promptInput = null)
    {
        if (args.Length == 0)
        {
            PrintHelp();
            return 1;
        }

        bool jsonEventsRequested = HasJsonEventsFlag(args);
        AgentJsonEventWriter? earlyEventWriter = jsonEventsRequested
            ? new AgentJsonEventWriter(eventOutput ?? Console.Out)
            : null;

        AgentCliOptions opts;
        try
        {
            opts = ParseOptions(args);
        }
        catch (Exception ex) when (ex is ArgumentException or FormatException)
        {
            if (earlyEventWriter != null)
            {
                earlyEventWriter.WriteError(ex.Message);
                earlyEventWriter.WriteRunComplete(exitCode: 1, success: false, message: ex.Message);
            }
            else
            {
                Console.ForegroundColor = ConsoleColor.Red;
                Console.Error.WriteLine($"Error: {ex.Message}");
                Console.ResetColor();
            }
            return 1;
        }

        AgentJsonEventWriter? eventWriter = opts.JsonEvents
            ? (earlyEventWriter ?? new AgentJsonEventWriter(eventOutput ?? Console.Out))
            : null;

        try
        {
            if (!string.IsNullOrWhiteSpace(opts.PromptFile))
            {
                if (!string.IsNullOrWhiteSpace(opts.Prompt))
                {
                    const string conflictMsg = "Specify either positional prompt arguments, --prompt-file, or --stdin, not both.";
                    EmitError(eventWriter, conflictMsg);
                    return 1;
                }

                if (opts.ReadStdin)
                {
                    const string conflictMsg = "Specify either --prompt-file or --stdin, not both.";
                    EmitError(eventWriter, conflictMsg);
                    return 1;
                }

                if (string.Equals(opts.PromptFile, "-", StringComparison.Ordinal))
                {
                    TextReader reader = promptInput ?? Console.In;
                    string? pipedPrompt = await ReadBoundedAsync(reader, MaxPromptChars, MaxPromptBytes, cancellationToken).ConfigureAwait(false);
                    if (pipedPrompt == null)
                    {
                        EmitError(eventWriter, $"Prompt input exceeds maximum size of {MaxPromptChars} characters / {MaxPromptBytes} UTF-8 bytes.");
                        return 1;
                    }
                    if (!string.IsNullOrWhiteSpace(pipedPrompt))
                    {
                        opts = opts with { Prompt = pipedPrompt.Trim() };
                    }
                }
                else
                {
                    try
                    {
                        string? filePrompt = await ReadBoundedFileAsync(opts.PromptFile, MaxPromptChars, MaxPromptBytes, cancellationToken).ConfigureAwait(false);
                        if (filePrompt == null)
                        {
                            EmitError(eventWriter, $"Prompt file '{opts.PromptFile}' exceeds maximum size of {MaxPromptChars} characters / {MaxPromptBytes} UTF-8 bytes.");
                            return 1;
                        }
                        opts = opts with { Prompt = filePrompt.Trim() };
                    }
                    catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
                    {
                        EmitError(eventWriter, $"Failed to read --prompt-file '{opts.PromptFile}': {ex.Message}");
                        return 1;
                    }
                }
            }
            else if (opts.ReadStdin)
            {
                if (!string.IsNullOrWhiteSpace(opts.Prompt))
                {
                    const string conflictMsg = "Specify either positional prompt arguments or --stdin, not both.";
                    EmitError(eventWriter, conflictMsg);
                    return 1;
                }

                TextReader reader = promptInput ?? Console.In;
                string? pipedPrompt = await ReadBoundedAsync(reader, MaxPromptChars, MaxPromptBytes, cancellationToken).ConfigureAwait(false);
                if (pipedPrompt == null)
                {
                    EmitError(eventWriter, $"Prompt input exceeds maximum size of {MaxPromptChars} characters / {MaxPromptBytes} UTF-8 bytes.");
                    return 1;
                }
                if (!string.IsNullOrWhiteSpace(pipedPrompt))
                {
                    opts = opts with { Prompt = pipedPrompt.Trim() };
                }
            }
            else if (string.IsNullOrWhiteSpace(opts.Prompt) && promptInput != null)
            {
                string? pipedPrompt = await ReadBoundedAsync(promptInput, MaxPromptChars, MaxPromptBytes, cancellationToken).ConfigureAwait(false);
                if (pipedPrompt == null)
                {
                    EmitError(eventWriter, $"Prompt input exceeds maximum size of {MaxPromptChars} characters / {MaxPromptBytes} UTF-8 bytes.");
                    return 1;
                }
                if (!string.IsNullOrWhiteSpace(pipedPrompt))
                {
                    opts = opts with { Prompt = pipedPrompt.Trim() };
                }
            }
        }
        catch (OperationCanceledException) when (eventWriter != null && cancellationToken.IsCancellationRequested)
        {
            eventWriter.WriteError("Cancelled.");
            eventWriter.WriteRunComplete(exitCode: 130, success: false, message: "cancelled");
            return 130;
        }
        catch (Exception ex) when (eventWriter != null && ex is not OperationCanceledException)
        {
            EmitError(eventWriter, $"Failed to read prompt input: {ex.Message}");
            return 1;
        }

        if (opts.BenchSlip)
        {
            var suite = BenchSlipSuite.CreateStandardSuite();
            Console.WriteLine($"[benchslip] Standard Pillar 23 suite loaded: {suite.Count} deterministic isolated-worktree tasks.");
            if (string.IsNullOrWhiteSpace(opts.Prompt))
                return 0;
        }

        if (!string.IsNullOrWhiteSpace(opts.RecipePath))
        {
            if (!File.Exists(opts.RecipePath))
            {
                EmitError(eventWriter, $"Recipe file not found: '{opts.RecipePath}'.");
                return 1;
            }
            var recipe = AgentRecipeLoader.LoadFile(opts.RecipePath);
            var validationErrors = AgentRecipeLoader.Validate(recipe);
            if (validationErrors.Count > 0)
            {
                EmitError(eventWriter, $"Invalid recipe '{opts.RecipePath}': {string.Join("; ", validationErrors)}");
                return 1;
            }
            string? recipeModel = !string.IsNullOrWhiteSpace(recipe.WorkerModel)
                ? recipe.WorkerModel
                : (!string.IsNullOrWhiteSpace(recipe.Model) ? recipe.Model : null);
            opts = opts with
            {
                Prompt = string.IsNullOrWhiteSpace(opts.Prompt) && !string.IsNullOrWhiteSpace(recipe.Prompt) ? recipe.Prompt : opts.Prompt,
                Model = string.IsNullOrWhiteSpace(opts.Model) && recipeModel is not null ? recipeModel : opts.Model,
                MaxSteps = recipe.MaxTurns > 0 ? recipe.MaxTurns : opts.MaxSteps
            };
            Console.WriteLine($"[agent] Loaded recipe '{recipe.Name}' (model={opts.Model ?? "default"}, max_turns={opts.MaxSteps}, max_build_retries={recipe.MaxBuildRetries?.ToString() ?? "default"}, max_consecutive_tool_failures={recipe.MaxConsecutiveToolFailures?.ToString() ?? "default"}, schema_validation_fail={recipe.SchemaValidationFail?.ToString() ?? "default"}).");
        }

        OtlpHttpTraceExporter? otlpExporter = null;
        Activity? cliRunActivity = null;

        if (string.IsNullOrWhiteSpace(opts.Prompt))
        {
            const string missingPromptMsg = "Missing agent task prompt. Usage: glacier agent [--model <path|id>] [--endpoint <url|auto-npu>] [--npu] [--prompt-file <path|->] [--stdin] <prompt>";
            EmitError(eventWriter, missingPromptMsg);
            return 1;
        }

        bool hasEndpointOption = !string.IsNullOrWhiteSpace(opts.Endpoint);
        if (!hasEndpointOption && !string.IsNullOrEmpty(opts.Model) && !File.Exists(opts.Model))
        {
            EmitError(eventWriter, $"Model file not found: {opts.Model}");
            return 1;
        }

        if (hasEndpointOption && !IsAutoNpuAlias(opts.Endpoint) && !IsValidHttpEndpoint(opts.Endpoint!.Trim(), httpClient))
        {
            EmitError(eventWriter, $"Invalid endpoint URL '{opts.Endpoint}'.");
            return 1;
        }

        string? normalizedApiKey = string.IsNullOrWhiteSpace(opts.ApiKey) ? null : opts.ApiKey.Trim();
        AuthenticationHeaderValue? bearerAuth = null;
        if (normalizedApiKey != null)
        {
            try
            {
                bearerAuth = new AuthenticationHeaderValue("Bearer", normalizedApiKey);
                using var headerValidationReq = new HttpRequestMessage();
                headerValidationReq.Headers.Authorization = bearerAuth;
            }
            catch (FormatException ex)
            {
                EmitError(eventWriter, $"Invalid --api-key format: {ex.Message}");
                return 1;
            }

            if (hasEndpointOption && !IsAutoNpuAlias(opts.Endpoint))
            {
                Uri? resolvedEndpointUri = ResolveAbsoluteEndpointUri(opts.Endpoint!.Trim(), httpClient);
                if (resolvedEndpointUri == null || !IsSecureOrLoopbackUri(resolvedEndpointUri))
                {
                    EmitError(
                        eventWriter,
                        $"Refusing to send --api-key over unencrypted plain HTTP to non-loopback endpoint '{opts.Endpoint}'. Use HTTPS or a loopback address (localhost, 127.0.0.1, ::1).");
                    return 1;
                }
            }
        }

        ClavierSession? conformalRouter = null;
        try
        {
            conformalRouter = LoadOptionalClavierSession(opts.ClavierModel);
        }
        catch (Exception ex) when (ex is FileNotFoundException or DirectoryNotFoundException or InvalidDataException or EndOfStreamException or IOException or ArgumentException)
        {
            EmitError(eventWriter, $"Failed to load --clavier-model '{opts.ClavierModel}': {ex.Message}");
            return 1;
        }

        if (!string.IsNullOrWhiteSpace(opts.OtlpEndpoint))
        {
            otlpExporter = new OtlpHttpTraceExporter(new OtlpTraceExporterOptions { Endpoint = opts.OtlpEndpoint });
            cliRunActivity = Telemetry.ActivitySource.StartActivity("agent.run");
            cliRunActivity?.SetTag("glacier.cli.session_id", Guid.NewGuid().ToString("N")[..8]);
        }

        var sw = Stopwatch.StartNew();
        string sessionId = Guid.NewGuid().ToString("N")[..8];
        JsonEventTracker? tracker = eventWriter != null ? new JsonEventTracker(eventWriter, sessionId) : null;

        if (tracker != null)
        {
            tracker.Writer.WriteRunStart(sessionId, opts.Prompt);
        }
        else
        {
            Console.ForegroundColor = ConsoleColor.Cyan;
            Console.WriteLine("╔═══════════════════════════════════════════════════════════════════════════════╗");
            Console.WriteLine("║                 GLACIER.AGENT - Autonomous Agent Runtime                      ║");
            Console.WriteLine("║            High-Speed Actor Engine | In-Memory MCP | SIMD Tokenizer           ║");
            Console.WriteLine("╚═══════════════════════════════════════════════════════════════════════════════╝");
            Console.ResetColor();

            Console.WriteLine($"\n  Task: {opts.Prompt}\n");
        }

        bool ownsHttpClient = httpClient == null;
        HttpClient effectiveClient = httpClient ?? new HttpClient { Timeout = TimeSpan.FromMinutes(5) };
        HttpClient? probeClient = null;
        if (bearerAuth != null)
        {
            probeClient = new HttpClient(new BearerAuthForwardingHandler(effectiveClient, bearerAuth), disposeHandler: true)
            {
                BaseAddress = effectiveClient.BaseAddress,
                Timeout = effectiveClient.Timeout
            };
        }

        try
        {
            AgentRemoteResolution remote = await ResolveRemoteBackendAsync(
                opts,
                probeClient ?? effectiveClient,
                npuCandidates,
                cancellationToken).ConfigureAwait(false);

            AgentResponse response;
            if (remote.BaseUrl != null && remote.ModelId != null)
            {
                if (normalizedApiKey != null)
                {
                    Uri? resolvedRemoteUri = ResolveAbsoluteEndpointUri(remote.BaseUrl, effectiveClient);
                    if (resolvedRemoteUri == null || !IsSecureOrLoopbackUri(resolvedRemoteUri))
                    {
                        sw.Stop();
                        EmitError(
                            eventWriter,
                            $"Refusing to send --api-key over unencrypted plain HTTP to non-loopback endpoint '{remote.BaseUrl}'. Use HTTPS or a loopback address (localhost, 127.0.0.1, ::1).",
                            sessionId: sessionId,
                            elapsedMs: sw.Elapsed.TotalMilliseconds);
                        return 1;
                    }
                }

                string runtimeLabel = remote.Runtime is { } rt && rt != NpuSidecarRuntime.Unknown
                    ? $", runtime={rt}"
                    : string.Empty;
                if (tracker == null)
                {
                    Console.WriteLine($"  ✓ LLM Backend: OpenAI/NPU ({remote.BaseUrl}, model={remote.ModelId}{runtimeLabel})");
                }

                var openAiService = new OpenAiService(remote.BaseUrl, normalizedApiKey, httpClient: effectiveClient);
                var chatModel = new LlmServiceChatModel(
                    openAiService,
                    remote.ModelId,
                    temperature: 0.1f,
                    maxTokens: opts.MaxTokens);

                using var engine = new AgentExecutionEngine("glacier-cli-agent", chatModel);
                RegisterBuiltInTools(engine, deviceProvider);

                var memExOptions = remote.IsNpuActive
                    ? new MemExOptions
                    {
                        EnableNpuEmbeddings = true,
                        EmbeddingEndpoint = remote.BaseUrl,
                        EmbeddingApiKey = normalizedApiKey,
                        HttpClient = probeClient ?? effectiveClient,
                        ProbeTimeout = TimeSpan.FromMilliseconds(500),
                        EmbeddingTimeout = TimeSpan.FromSeconds(10)
                    }
                    : new MemExOptions { EnableNpuEmbeddings = false };

                using var episodicMemory = new Glacier.MemEx.MemExEngine(memExOptions);
                if (remote.IsNpuActive)
                {
                    bool npuEmbeddingsReady = await episodicMemory
                        .InitializeEmbeddingsAsync(cancellationToken)
                        .ConfigureAwait(false);
                    if (tracker == null)
                    {
                        if (npuEmbeddingsReady)
                        {
                            Console.WriteLine(
                                $"  ✓ Episodic Memory: NPU semantic embeddings ({episodicMemory.ActiveEmbeddingModelId}, {episodicMemory.ActiveEmbeddingDimensions}d)");
                        }
                        else
                        {
                            Console.ForegroundColor = ConsoleColor.Yellow;
                            Console.WriteLine("  ! Episodic Memory: NPU embedding probe failed — using local FastHashEmbeddingModel (384d)");
                            Console.ResetColor();
                        }
                    }
                }
                else if (tracker == null)
                {
                    Console.WriteLine("  ✓ Episodic Memory: FastHashEmbeddingModel (384d, local)");
                }

                engine.AttachEpisodicMemory(episodicMemory);

                if (conformalRouter != null)
                {
                    engine.AttachConformalRouter(conformalRouter);
                }

                AttachEventLogger(engine, tracker);

                try
                {
                    response = await engine.ExecuteLoopAsync(sessionId, opts.Prompt, opts.MaxSteps, cancellationToken)
                        .ConfigureAwait(false);
                }
                catch (HttpRequestException ex) when (ex.StatusCode is HttpStatusCode.Unauthorized or HttpStatusCode.Forbidden)
                {
                    sw.Stop();
                    string authErr = $"Remote endpoint rejected credentials ({(int)ex.StatusCode.Value} {ex.StatusCode}). Check --api-key.";
                    if (tracker != null)
                    {
                        tracker.Writer.WriteError(authErr, sessionId: sessionId);
                        tracker.Writer.WriteRunComplete(exitCode: 1, success: false, sessionId: sessionId, elapsedMs: sw.Elapsed.TotalMilliseconds, message: authErr);
                    }
                    else
                    {
                        Console.ForegroundColor = ConsoleColor.Red;
                        Console.Error.WriteLine($"Error: {authErr}");
                        Console.ResetColor();
                    }
                    return 1;
                }
                catch (HttpRequestException ex) when (IsTransientRemoteFailure(ex))
                {
                    if (tracker != null)
                    {
                        tracker.Writer.WriteStep(sessionId, tracker.NextStep(), $"Remote endpoint unavailable ({ex.Message}) — falling back to local execution.");
                    }
                    else
                    {
                        Console.ForegroundColor = ConsoleColor.Yellow;
                        Console.WriteLine($"  ! Remote endpoint unavailable ({ex.Message}) — falling back to local execution.");
                        Console.ResetColor();
                    }

                    response = await RunLocalOrDirectiveFallbackAsync(
                        opts,
                        sessionId,
                        deviceProvider,
                        conformalRouter,
                        tracker,
                        cancellationToken).ConfigureAwait(false);
                }
                catch (HttpRequestException ex)
                {
                    sw.Stop();
                    string statusDesc = ex.StatusCode.HasValue
                        ? $"{(int)ex.StatusCode.Value} {ex.StatusCode.Value}"
                        : "HTTP error";
                    string remoteErr = $"Remote endpoint request failed ({statusDesc}): {ex.Message}";
                    if (tracker != null)
                    {
                        tracker.Writer.WriteError(remoteErr, sessionId: sessionId);
                        tracker.Writer.WriteRunComplete(exitCode: 1, success: false, sessionId: sessionId, elapsedMs: sw.Elapsed.TotalMilliseconds, message: remoteErr);
                    }
                    else
                    {
                        Console.ForegroundColor = ConsoleColor.Red;
                        Console.Error.WriteLine($"Error: {remoteErr}");
                        Console.ResetColor();
                    }
                    return 1;
                }
                catch (TaskCanceledException) when (!cancellationToken.IsCancellationRequested)
                {
                    if (tracker != null)
                    {
                        tracker.Writer.WriteStep(sessionId, tracker.NextStep(), "Remote endpoint timed out — falling back to local execution.");
                    }
                    else
                    {
                        Console.ForegroundColor = ConsoleColor.Yellow;
                        Console.WriteLine("  ! Remote endpoint timed out — falling back to local execution.");
                        Console.ResetColor();
                    }

                    response = await RunLocalOrDirectiveFallbackAsync(
                        opts,
                        sessionId,
                        deviceProvider,
                        conformalRouter,
                        tracker,
                        cancellationToken).ConfigureAwait(false);
                }
            }
            else
            {
                if (!string.IsNullOrWhiteSpace(remote.FallbackReason))
                {
                    if (tracker != null)
                    {
                        tracker.Writer.WriteStep(sessionId, tracker.NextStep(), $"Remote/NPU backend: {remote.FallbackReason} Falling back to local execution.");
                    }
                    else
                    {
                        Console.ForegroundColor = ConsoleColor.Yellow;
                        Console.WriteLine($"  ! Remote/NPU backend: {remote.FallbackReason} Falling back to local execution.");
                        Console.ResetColor();
                    }
                }

                response = await RunLocalOrDirectiveFallbackAsync(
                    opts,
                    sessionId,
                    deviceProvider,
                    conformalRouter,
                    tracker,
                    cancellationToken).ConfigureAwait(false);
            }

            sw.Stop();

            bool runSuccess = ComputeRunSuccess(response);
            int exitCode = runSuccess ? 0 : 1;

            if (tracker != null)
            {
                if (!string.IsNullOrWhiteSpace(response.ToolCallName) && !tracker.SawToolResult)
                {
                    tracker.Writer.WriteToolResult(
                        sessionId,
                        tracker.NextStep(),
                        response.ToolCallName,
                        success: runSuccess,
                        message: response.Output,
                        dataJson: TryExtractJsonOrNull(response.Output));
                }

                tracker.Writer.WriteAssistantMessage(
                    sessionId,
                    response.Output,
                    success: runSuccess,
                    toolName: response.ToolCallName);

                tracker.Writer.WriteRunComplete(
                    exitCode: exitCode,
                    success: runSuccess,
                    sessionId: sessionId,
                    elapsedMs: sw.Elapsed.TotalMilliseconds,
                    message: runSuccess ? "completed" : "incomplete");
            }
            else
            {
                Console.ForegroundColor = runSuccess ? ConsoleColor.Green : ConsoleColor.Yellow;
                Console.WriteLine($"\n[Agent Output] {response.Output}");
                Console.WriteLine($"✓ Completed in {sw.Elapsed.TotalMilliseconds:F1} ms (IsCompleted: {response.IsCompleted})");
                Console.ResetColor();
            }

            return exitCode;
        }
        catch (OperationCanceledException) when (tracker != null && cancellationToken.IsCancellationRequested)
        {
            sw.Stop();
            tracker.Writer.WriteError("Cancelled.", sessionId: sessionId);
            tracker.Writer.WriteRunComplete(
                exitCode: 130,
                success: false,
                sessionId: sessionId,
                elapsedMs: sw.Elapsed.TotalMilliseconds,
                message: "cancelled");
            return 130;
        }
        catch (Exception ex) when (tracker != null)
        {
            sw.Stop();
            tracker.Writer.WriteError(ex.Message, sessionId: sessionId);
            tracker.Writer.WriteRunComplete(
                exitCode: 1,
                success: false,
                sessionId: sessionId,
                elapsedMs: sw.Elapsed.TotalMilliseconds,
                message: "error");
            return 1;
        }
        finally
        {
            cliRunActivity?.Dispose();
            if (otlpExporter is not null)
            {
                try
                {
                    await otlpExporter.FlushAsync(CancellationToken.None).ConfigureAwait(false);
                }
                catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException or OperationCanceledException or IOException)
                {
                    Console.Error.WriteLine($"[Warn] Failed to flush OTLP traces: {ex.Message}");
                }
                otlpExporter.Dispose();
            }
            conformalRouter?.Dispose();
            probeClient?.Dispose();
            if (ownsHttpClient)
                effectiveClient.Dispose();
        }
    }

    internal static ClavierSession? LoadOptionalClavierSession(string? clavierModelPath)
    {
        if (string.IsNullOrWhiteSpace(clavierModelPath))
            return null;

        string fullPath = Path.GetFullPath(clavierModelPath.Trim());
        if (!File.Exists(fullPath))
            throw new FileNotFoundException($"Clavier checkpoint file not found: '{fullPath}'.", fullPath);

        using var fs = new FileStream(fullPath, FileMode.Open, FileAccess.Read, FileShare.Read);
        using var reader = new BinaryReader(fs, Encoding.UTF8, leaveOpen: true);

        if (fs.Length < 20)
            throw new InvalidDataException($"Clavier checkpoint '{fullPath}' is shorter than the 20-byte header.");

        uint magic = reader.ReadUInt32();
        if (magic != 0x52564C43u)
            throw new InvalidDataException($"Invalid Clavier checkpoint magic header 0x{magic:X8}.");

        int version = reader.ReadInt32();
        if (version < 1 || version > 3)
            throw new InvalidDataException($"Unsupported Clavier checkpoint version {version}.");

        int embDim = reader.ReadInt32();
        int hidDim = reader.ReadInt32();
        int numActions = reader.ReadInt32();
        if (embDim <= 0 || embDim > 16384 || hidDim <= 0 || hidDim > 16384 || numActions <= 0 || numActions > 16384)
        {
            throw new InvalidDataException(
                $"Invalid Clavier checkpoint dimensions ({embDim}, {hidDim}, {numActions}).");
        }

        fs.Position = 0;
        var session = new ClavierSession(embDim, hidDim, numActions);
        try
        {
            session.LoadCheckpoint(fs);
            return session;
        }
        catch
        {
            session.Dispose();
            throw;
        }
    }

    internal static async Task<AgentRemoteResolution> ResolveRemoteBackendAsync(
        AgentCliOptions opts,
        HttpClient httpClient,
        IReadOnlyList<(string BaseUrl, NpuSidecarRuntime Runtime)>? npuCandidates = null,
        CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(opts.Endpoint))
            return new AgentRemoteResolution(null, null, null, IsNpuActive: false, FallbackReason: null);

        string rawEndpoint = opts.Endpoint.Trim();
        if (IsAutoNpuAlias(rawEndpoint))
        {
            var discovered = await NpuSidecarDiscovery.ProbeCachedAsync(
                httpClient: httpClient,
                candidates: npuCandidates,
                cancellationToken: cancellationToken).ConfigureAwait(false);

            if (discovered is null)
            {
                return new AgentRemoteResolution(
                    null,
                    null,
                    null,
                    IsNpuActive: false,
                    FallbackReason: "No local NPU sidecar detected on FastFlowLM :52625 or Lemonade :8000/:13305.");
            }

            string modelId = !string.IsNullOrWhiteSpace(opts.Model)
                ? opts.Model.Trim()
                : SelectChatModelId(discovered.Models) ?? "default";

            return new AgentRemoteResolution(
                discovered.BaseUrl,
                modelId,
                discovered.Runtime,
                IsNpuActive: true,
                FallbackReason: null);
        }

        if (!string.IsNullOrWhiteSpace(opts.Model))
        {
            return new AgentRemoteResolution(
                rawEndpoint,
                opts.Model.Trim(),
                Runtime: null,
                IsNpuActive: false,
                FallbackReason: null);
        }

        var probed = await NpuSidecarDiscovery.ProbeSingleAsync(
            httpClient,
            rawEndpoint,
            NpuSidecarRuntime.Unknown,
            cancellationToken: cancellationToken).ConfigureAwait(false);

        if (probed is null)
        {
            return new AgentRemoteResolution(
                null,
                null,
                null,
                IsNpuActive: false,
                FallbackReason: $"Endpoint '{rawEndpoint}' is unreachable or returned no models.");
        }

        string discoveredModelId = SelectChatModelId(probed.Models) ?? "default";
        bool isNpu = probed.Runtime is NpuSidecarRuntime.FastFlowLM or NpuSidecarRuntime.LemonadeServer;

        return new AgentRemoteResolution(
            probed.BaseUrl,
            discoveredModelId,
            probed.Runtime,
            IsNpuActive: isNpu,
            FallbackReason: null);
    }

    private static async Task<AgentResponse> RunLocalOrDirectiveFallbackAsync(
        AgentCliOptions opts,
        string sessionId,
        Func<IReadOnlyList<DeviceInfo>>? deviceProvider,
        ClavierSession? conformalRouter,
        JsonEventTracker? tracker,
        CancellationToken cancellationToken)
    {
        bool hasLocalGguf = !string.IsNullOrEmpty(opts.Model) && File.Exists(opts.Model);
        using InferenceSession? session = hasLocalGguf
            ? new InferenceSession(opts.Model!, maxSeqLen: 4096)
            : null;

        using AgentExecutionEngine engine = session != null
            ? new AgentExecutionEngine("glacier-cli-agent", new InferenceSessionChatModel(session, opts.MaxTokens))
            : new AgentExecutionEngine("glacier-cli-agent");

        RegisterBuiltInTools(engine, deviceProvider);

        using var episodicMemory = new Glacier.MemEx.MemExEngine(new MemExOptions
        {
            EnableNpuEmbeddings = false
        });
        engine.AttachEpisodicMemory(episodicMemory);

        if (conformalRouter != null)
        {
            engine.AttachConformalRouter(conformalRouter);
        }

        AttachEventLogger(engine, tracker);

        if (session != null)
        {
            return await engine.ExecuteLoopAsync(sessionId, opts.Prompt, opts.MaxSteps, cancellationToken).ConfigureAwait(false);
        }

        int sawToolCompleted = 0;
        int sawToolFailed = 0;
        engine.EventPublished += evt =>
        {
            string eventType = evt.EventType?.ToString() ?? string.Empty;
            if (eventType.Equals("ToolCompleted", StringComparison.OrdinalIgnoreCase))
            {
                Interlocked.Exchange(ref sawToolCompleted, 1);
            }
            else if (eventType.Contains("ToolFailed", StringComparison.OrdinalIgnoreCase) ||
                     eventType.Contains("ToolError", StringComparison.OrdinalIgnoreCase))
            {
                Interlocked.Exchange(ref sawToolFailed, 1);
            }
        };

        AgentResponse stepResponse = await engine
            .ExecuteStepAsync(new AgentContext(sessionId, opts.Prompt, StepCount: 1), cancellationToken)
            .ConfigureAwait(false);

        if (Volatile.Read(ref sawToolFailed) != 0)
        {
            return stepResponse with { IsCompleted = false };
        }

        if (ShouldMarkDirectiveStepCompleted(
                stepResponse,
                sawToolCompleted: Volatile.Read(ref sawToolCompleted) != 0,
                sawToolFailed: false))
        {
            return stepResponse with { IsCompleted = true };
        }

        return stepResponse;
    }

    private static void AttachEventLogger(AgentExecutionEngine engine, JsonEventTracker? tracker)
    {
        if (tracker != null)
        {
            AttachJsonEventLogger(engine, tracker);
            return;
        }

        AttachConsoleLogger(engine);
    }

    private static void AttachConsoleLogger(AgentExecutionEngine engine)
    {
        engine.EventPublished += evt =>
        {
            Console.ForegroundColor = ConsoleColor.DarkGray;
            Console.WriteLine($"  [{DateTime.Now:HH:mm:ss.fff}] ({evt.SourceAgent}) {evt.EventType}: {evt.Payload}");
            Console.ResetColor();
        };
    }

    private static void AttachJsonEventLogger(AgentExecutionEngine engine, JsonEventTracker tracker)
    {
        engine.EventPublished += evt =>
        {
            string rawType = evt.EventType?.ToString() ?? string.Empty;
            string normalized = rawType.Trim().ToLowerInvariant();
            string payload = evt.Payload ?? string.Empty;
            string? dataJson = TryExtractJsonOrNull(payload);

            bool mentionsTool = normalized.Contains("tool", StringComparison.Ordinal);
            bool isToolResult = mentionsTool &&
                (normalized.Contains("result", StringComparison.Ordinal) ||
                 normalized.Contains("complet", StringComparison.Ordinal) ||
                 normalized.Contains("finish", StringComparison.Ordinal) ||
                 normalized.Contains("output", StringComparison.Ordinal) ||
                 normalized.Contains("response", StringComparison.Ordinal) ||
                 normalized.Contains("executed", StringComparison.Ordinal) ||
                 normalized.Contains("fail", StringComparison.Ordinal) ||
                 normalized.Contains("error", StringComparison.Ordinal));
            bool isToolCall = mentionsTool && !isToolResult &&
                (normalized.Contains("call", StringComparison.Ordinal) ||
                 normalized.Contains("invok", StringComparison.Ordinal) ||
                 normalized.Contains("start", StringComparison.Ordinal) ||
                 normalized.Contains("request", StringComparison.Ordinal) ||
                 normalized.Contains("dispatch", StringComparison.Ordinal));

            if (isToolCall)
            {
                string toolName = TryExtractToolName(payload, dataJson) ?? "unknown";
                tracker.Writer.WriteToolCall(
                    tracker.SessionId,
                    tracker.NextStep(),
                    toolName,
                    dataJson: dataJson,
                    message: payload);
                return;
            }

            if (isToolResult)
            {
                tracker.MarkToolResultSeen();
                string toolName = TryExtractToolName(payload, dataJson) ?? "unknown";
                string? resultDataJson = dataJson ?? TryExtractArrowPayloadJson(payload);
                bool isFailure = normalized.Contains("error", StringComparison.Ordinal) ||
                                 normalized.Contains("fail", StringComparison.Ordinal);
                tracker.Writer.WriteToolResult(
                    tracker.SessionId,
                    tracker.NextStep(),
                    toolName,
                    success: !isFailure,
                    message: payload,
                    dataJson: resultDataJson);
                return;
            }

            if (normalized.Contains("error", StringComparison.Ordinal) ||
                normalized.Contains("fail", StringComparison.Ordinal))
            {
                tracker.Writer.WriteError(
                    string.IsNullOrEmpty(rawType) ? payload : $"{rawType}: {payload}",
                    sessionId: tracker.SessionId,
                    step: tracker.NextStep(),
                    dataJson: dataJson);
                return;
            }

            string stepMessage = string.IsNullOrEmpty(rawType) ? payload : $"{rawType}: {payload}";
            tracker.Writer.WriteStep(
                tracker.SessionId,
                tracker.NextStep(),
                stepMessage,
                dataJson: dataJson);
        };
    }

    public static void RegisterBuiltInTools(AgentExecutionEngine engine)
        => RegisterBuiltInTools(engine, deviceProvider: null);

    public static void RegisterBuiltInTools(AgentExecutionEngine engine, Func<IReadOnlyList<DeviceInfo>>? deviceProvider)
    {
        ArgumentNullException.ThrowIfNull(engine);

        engine.RegisterTool(DelegateAgentTool.Create(
            name: "ping",
            description: "Health check tool returning runtime status.",
            parameterJsonSchema: "{\"type\":\"object\",\"properties\":{}}",
            handler: _ => "{\"status\":\"pong\",\"runtime\":\"Glacier.Agent\"}"));

        engine.RegisterTool(DelegateAgentTool.Create(
            name: "clock",
            description: "Returns the current UTC timestamp in ISO-8601 format.",
            parameterJsonSchema: "{\"type\":\"object\",\"properties\":{}}",
            handler: _ => $"{{\"utc\":\"{DateTimeOffset.UtcNow:O}\"}}"));

        engine.RegisterTool(DelegateAgentTool.Create(
            name: "devices",
            description: "Enumerates available CPU/GPU/NPU compute accelerators detected by Glacier.",
            parameterJsonSchema: "{\"type\":\"object\",\"properties\":{}}",
            handler: _ =>
            {
                var devices = (deviceProvider ?? DeviceManager.GetDevices)();
                using var ms = new MemoryStream();
                using (var writer = new Utf8JsonWriter(ms))
                {
                    writer.WriteStartArray();
                    foreach (var d in devices)
                    {
                        writer.WriteStartObject();
                        writer.WriteString("id", d.Id);
                        writer.WriteString("name", d.Name);
                        writer.WriteString("vendor", d.Vendor.ToString());
                        writer.WriteNumber("dedicatedVramGb", d.DedicatedVramGb);
                        writer.WriteBoolean("isNpu", d.IsNpu);
                        writer.WriteNumber("sharedVramGb", d.SharedVramGb);
                        writer.WriteEndObject();
                    }
                    writer.WriteEndArray();
                }
                return Encoding.UTF8.GetString(ms.ToArray());
            }));
    }

    private sealed class InferenceSessionChatModel(InferenceSession session, int maxTokens) : IAgentChatModel
    {
        public async ValueTask<string> CompleteAsync(string systemPrompt, string userPrompt, CancellationToken ct = default)
        {
            string combined = $"{systemPrompt}\n\nUser: {userPrompt}\nAssistant:";
            var sampling = new SamplingOptions { MaxTokens = maxTokens, Temperature = 0.1f };
            var result = await session.GenerateAsync(combined, sampling, formatChat: true, ct: ct);
            return result.Text;
        }
    }

    public static void PrintHelp()
    {
        Console.ForegroundColor = ConsoleColor.Cyan;
        Console.WriteLine("glacier agent - High-speed pure C# autonomous agent execution");
        Console.ResetColor();
        Console.WriteLine();
        Console.WriteLine("Usage:");
        Console.WriteLine("  glacier agent [options] <prompt / command>");
        Console.WriteLine();
        Console.WriteLine("Options:");
        Console.WriteLine("  -m, --model <path|id>                Local GGUF path or remote/NPU model ID");
        Console.WriteLine("  --endpoint <url|auto-npu>            OpenAI-compatible endpoint (or 'auto-npu' for FastFlowLM/Lemonade)");
        Console.WriteLine("  --npu                                Shorthand for --endpoint auto-npu (zero-VRAM NPU execution)");
        Console.WriteLine("  --api-key <key>                      Optional bearer token for remote endpoints");
        Console.WriteLine("  --clavier-model <path>               Optional trained Clavier checkpoint (.clvr) for System-1 routing");
        Console.WriteLine("  --max-steps <int>                    Maximum reasoning/tool steps (default: 8)");
        Console.WriteLine("  -n, --tokens, --max-tokens <int>     Max tokens per LLM step (default: 512)");
        Console.WriteLine("  --prompt-file <path|->               Read prompt text from UTF-8 file or '-' for stdin");
        Console.WriteLine("  --stdin                              Read prompt text from redirected stdin");
        Console.WriteLine("  --json-events                        Emit machine-readable NDJSON execution events on stdout");
        Console.WriteLine("  --recipe <yaml|json>                 Load Pillar 23 AgentRecipe (Lead/Worker escalation & thresholds)");
        Console.WriteLine("  --otlp-endpoint <url>                Export correlated OTLP HTTP trace spans (e.g. http://127.0.0.1:4318)");
        Console.WriteLine("  --benchslip                          Run Pillar 23 BenchSlip A/B evaluation summary mode");
        Console.WriteLine();
        Console.WriteLine("Examples:");
        Console.WriteLine("  glacier agent --model model.gguf \"Inspect available GPU accelerators\"");
        Console.WriteLine("  glacier agent --npu \"Inspect available hardware and run ping\"");
        Console.WriteLine("  glacier agent --endpoint auto-npu --model qwen3-4b \"Summarize workspace status\"");
        Console.WriteLine("  glacier agent --json-events \"CALL ping: {}\"");
        Console.WriteLine("  glacier agent \"CALL ping: {}\"");
        Console.WriteLine("  glacier agent \"CALL devices: {}\"");
    }

    internal static bool IsAutoNpuAlias(string? value)
    {
        if (string.IsNullOrWhiteSpace(value))
            return false;

        string trimmed = value.Trim();
        return trimmed.Equals("auto-npu", StringComparison.OrdinalIgnoreCase) ||
               trimmed.Equals("npu", StringComparison.OrdinalIgnoreCase);
    }

    internal static string? SelectChatModelId(IReadOnlyList<string>? models)
    {
        if (models is null || models.Count == 0)
            return null;

        string? firstNonEmpty = null;
        foreach (string candidate in models)
        {
            if (string.IsNullOrWhiteSpace(candidate))
                continue;

            string trimmed = candidate.Trim();
            firstNonEmpty ??= trimmed;
            if (!trimmed.Contains("embed", StringComparison.OrdinalIgnoreCase))
                return trimmed;
        }

        return firstNonEmpty;
    }

    private static bool IsValidHttpEndpoint(string endpoint, HttpClient? httpClient)
    {
        if (Uri.TryCreate(endpoint, UriKind.Absolute, out Uri? absoluteUri))
        {
            return absoluteUri.Scheme.Equals(Uri.UriSchemeHttp, StringComparison.OrdinalIgnoreCase) ||
                   absoluteUri.Scheme.Equals(Uri.UriSchemeHttps, StringComparison.OrdinalIgnoreCase);
        }

        return httpClient?.BaseAddress != null && Uri.TryCreate(endpoint, UriKind.Relative, out _);
    }

    internal static bool IsSecureOrLoopbackUri(Uri uri)
        => uri.IsAbsoluteUri &&
           (uri.Scheme.Equals(Uri.UriSchemeHttps, StringComparison.OrdinalIgnoreCase) ||
            (uri.Scheme.Equals(Uri.UriSchemeHttp, StringComparison.OrdinalIgnoreCase) && uri.IsLoopback));

    private static Uri? ResolveAbsoluteEndpointUri(string endpoint, HttpClient? httpClient)
    {
        if (Uri.TryCreate(endpoint, UriKind.Absolute, out Uri? absoluteUri))
            return absoluteUri;

        if (httpClient?.BaseAddress != null &&
            Uri.TryCreate(httpClient.BaseAddress, endpoint, out Uri? combinedUri))
        {
            return combinedUri;
        }

        return null;
    }

    internal static bool ComputeRunSuccess(AgentResponse response)
        => response.IsCompleted &&
           response.VerificationStatus is not (VerificationStatus.Failed or VerificationStatus.CircuitBreakerTripped);

    internal static bool ShouldMarkDirectiveStepCompleted(
        AgentResponse stepResponse,
        bool sawToolCompleted,
        bool sawToolFailed)
        => !sawToolFailed &&
           sawToolCompleted &&
           !string.IsNullOrWhiteSpace(stepResponse.ToolCallName) &&
           stepResponse.VerificationStatus is not (VerificationStatus.Failed or VerificationStatus.CircuitBreakerTripped) &&
           !string.IsNullOrWhiteSpace(stepResponse.Output) &&
           !stepResponse.Output.StartsWith("Error", StringComparison.OrdinalIgnoreCase);

    private static bool IsTransientRemoteFailure(HttpRequestException ex)
        => ex.StatusCode is null
            or HttpStatusCode.BadGateway
            or HttpStatusCode.ServiceUnavailable
            or HttpStatusCode.GatewayTimeout;

    private static bool TrySplitEqualsFlag(string arg, out string flag, out string value)
    {
        if (arg.StartsWith('-'))
        {
            int eqIdx = arg.IndexOf('=');
            if (eqIdx > 0)
            {
                flag = arg[..eqIdx];
                value = arg[(eqIdx + 1)..];
                return true;
            }
        }

        flag = string.Empty;
        value = string.Empty;
        return false;
    }

    private static string RequireNonEmptyOptionValue(string flag, string value)
    {
        if (string.IsNullOrWhiteSpace(value))
            throw new ArgumentException($"Option '{flag}' requires a value.");

        return value;
    }

    private static int ParsePositiveInt(string flag, string rawValue)
    {
        if (!int.TryParse(rawValue, NumberStyles.Integer, CultureInfo.InvariantCulture, out int parsed) || parsed <= 0)
            throw new ArgumentException($"Invalid {flag} '{rawValue}'. Expected a positive integer.");

        return parsed;
    }

    private static bool ParseBool(string flag, string rawValue)
    {
        if (!bool.TryParse(rawValue.Trim(), out bool parsed))
            throw new ArgumentException($"Invalid {flag} '{rawValue}'. Expected 'true' or 'false'.");

        return parsed;
    }

    private static bool HasJsonEventsFlag(string[] args)
    {
        bool enabled = false;
        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            if (arg == "--json-events")
            {
                enabled = true;
                continue;
            }

            if (TrySplitEqualsFlag(arg, out string eqFlag, out string eqValue) && eqFlag == "--json-events")
            {
                enabled = bool.TryParse(eqValue.Trim(), out bool parsed) && parsed;
                continue;
            }

            if (arg is "-m" or "--model" or "--endpoint" or "--api-key" or "--clavier-model" or "--max-steps" or "-n" or "--tokens" or "--max-tokens" or "--prompt-file")
            {
                i++;
            }
        }

        return enabled;
    }

    internal static async Task<string?> ReadBoundedFileAsync(string path, int maxChars, int maxBytes, CancellationToken ct)
    {
        await using var fs = new FileStream(
            path,
            FileMode.Open,
            FileAccess.Read,
            FileShare.Read,
            bufferSize: 8192,
            useAsync: true);

        if (fs.CanSeek && fs.Length > maxBytes)
            return null;

        using var ms = new MemoryStream();
        byte[] buf = new byte[8192];
        int totalBytes = 0;

        while (true)
        {
            int remaining = maxBytes - totalBytes;
            int toRead = remaining < buf.Length ? remaining + 1 : buf.Length;
            int read = await fs.ReadAsync(buf.AsMemory(0, toRead), ct).ConfigureAwait(false);
            if (read == 0)
                break;
            if (read > remaining)
                return null;
            ms.Write(buf, 0, read);
            totalBytes += read;
        }

        ms.Position = 0;
        using var sr = new StreamReader(ms, Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
        return await ReadBoundedAsync(sr, maxChars, maxBytes, ct).ConfigureAwait(false);
    }

    internal static async Task<string?> ReadBoundedAsync(TextReader reader, int maxChars, int maxBytes, CancellationToken ct)
    {
        var sb = new StringBuilder();
        Encoder utf8Encoder = Encoding.UTF8.GetEncoder();
        char[] buf = new char[4096];
        int totalUtf8Bytes = 0;

        while (true)
        {
            int remainingChars = maxChars - sb.Length;
            int toRead = remainingChars < buf.Length ? remainingChars + 1 : buf.Length;
            int read = await reader.ReadAsync(buf.AsMemory(0, toRead), ct).ConfigureAwait(false);
            if (read == 0)
            {
                int tailBytes = utf8Encoder.GetByteCount(ReadOnlySpan<char>.Empty, flush: true);
                if (tailBytes > maxBytes - totalUtf8Bytes)
                    return null;
                return sb.ToString();
            }

            if (read > remainingChars)
                return null;

            int chunkBytes = utf8Encoder.GetByteCount(buf.AsSpan(0, read), flush: false);
            if (chunkBytes > maxBytes - totalUtf8Bytes)
                return null;

            totalUtf8Bytes += chunkBytes;
            sb.Append(buf, 0, read);
        }
    }

    private static void EmitError(
        AgentJsonEventWriter? eventWriter,
        string message,
        string? sessionId = null,
        double? elapsedMs = null)
    {
        if (eventWriter != null)
        {
            eventWriter.WriteError(message, sessionId: sessionId);
            eventWriter.WriteRunComplete(
                exitCode: 1,
                success: false,
                sessionId: sessionId,
                elapsedMs: elapsedMs,
                message: message);
        }
        else
        {
            Console.ForegroundColor = ConsoleColor.Red;
            Console.Error.WriteLine($"Error: {message}");
            Console.ResetColor();
        }
    }

    private static string? TryExtractJsonOrNull(string? text)
    {
        if (string.IsNullOrWhiteSpace(text))
            return null;

        string trimmed = text.Trim();
        if (trimmed.Length > AgentJsonEventWriter.MaxDataJsonChars || trimmed[0] is not ('{' or '['))
            return null;

        try
        {
            using var _ = JsonDocument.Parse(trimmed);
            return trimmed;
        }
        catch (JsonException)
        {
            return null;
        }
    }

    private static string? TryExtractToolName(string? payload, string? dataJson)
    {
        if (!string.IsNullOrEmpty(dataJson))
        {
            try
            {
                using var doc = JsonDocument.Parse(dataJson);
                if (doc.RootElement.ValueKind == JsonValueKind.Object)
                {
                    if (doc.RootElement.TryGetProperty("tool", out var toolProp) && toolProp.ValueKind == JsonValueKind.String)
                        return toolProp.GetString();
                    if (doc.RootElement.TryGetProperty("tool_name", out var toolNameSnake) && toolNameSnake.ValueKind == JsonValueKind.String)
                        return toolNameSnake.GetString();
                    if (doc.RootElement.TryGetProperty("toolName", out var toolNameCamel) && toolNameCamel.ValueKind == JsonValueKind.String)
                        return toolNameCamel.GetString();
                    if (doc.RootElement.TryGetProperty("name", out var nameProp) && nameProp.ValueKind == JsonValueKind.String)
                        return nameProp.GetString();
                }
            }
            catch (JsonException)
            {
                // Ignore malformed JSON
            }
        }

        if (string.IsNullOrWhiteSpace(payload))
            return null;

        string trimmed = payload.Trim();

        int arrowIdx = trimmed.IndexOf("->", StringComparison.Ordinal);
        if (arrowIdx > 0 && arrowIdx <= 64)
        {
            string arrowPrefix = trimmed[..arrowIdx].Trim();
            if (!string.IsNullOrEmpty(arrowPrefix) && !arrowPrefix.Contains(' ') && !arrowPrefix.StartsWith('{'))
                return arrowPrefix;
        }

        int colonIdx = trimmed.IndexOf(':');
        if (colonIdx > 0 && colonIdx <= 64)
        {
            string prefix = trimmed[..colonIdx].Trim();
            if (!string.IsNullOrEmpty(prefix) && !prefix.Contains(' ') && !prefix.StartsWith('{'))
                return prefix;
        }

        if (trimmed.Length <= 64 && !trimmed.Contains(' ') && !trimmed.StartsWith('{') && !trimmed.StartsWith('['))
            return trimmed;

        return null;
    }

    private static string? TryExtractArrowPayloadJson(string? payload)
    {
        if (string.IsNullOrWhiteSpace(payload))
            return null;

        int arrowIdx = payload.IndexOf("->", StringComparison.Ordinal);
        if (arrowIdx < 0)
            return null;

        return TryExtractJsonOrNull(payload[(arrowIdx + 2)..]);
    }

    private sealed class JsonEventTracker(AgentJsonEventWriter writer, string sessionId)
    {
        private int _step;

        private int _sawToolResult;
        public AgentJsonEventWriter Writer { get; } = writer;
        public string SessionId { get; } = sessionId;
        public bool SawToolResult => Volatile.Read(ref _sawToolResult) != 0;

        public void MarkToolResultSeen() => Interlocked.Exchange(ref _sawToolResult, 1);
        public int NextStep() => Interlocked.Increment(ref _step);
    }

    private sealed class BearerAuthForwardingHandler(HttpClient innerClient, AuthenticationHeaderValue bearerAuth)
        : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            Uri? targetUri = request.RequestUri;
            if (targetUri != null && !targetUri.IsAbsoluteUri && innerClient.BaseAddress != null)
            {
                Uri.TryCreate(innerClient.BaseAddress, targetUri, out targetUri);
            }

            var forwarded = new HttpRequestMessage(request.Method, request.RequestUri)
            {
                Version = request.Version,
                VersionPolicy = request.VersionPolicy,
                Content = request.Content
            };

            foreach (var header in request.Headers)
            {
                if (!header.Key.Equals("Authorization", StringComparison.OrdinalIgnoreCase))
                    forwarded.Headers.TryAddWithoutValidation(header.Key, header.Value);
            }

            if (targetUri != null && IsSecureOrLoopbackUri(targetUri))
            {
                forwarded.Headers.Authorization = bearerAuth;
            }
            return innerClient.SendAsync(forwarded, cancellationToken);
        }
    }
}

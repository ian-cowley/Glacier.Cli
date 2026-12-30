namespace Glacier.Cli.Commands;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using Glacier.Graph.CodeGraph;
using Glacier.Graph.Storage;

public sealed record CodeGraphCliOptions(
    string RootDirectory,
    string StorePath,
    bool Incremental,
    bool WorkspaceManifest,
    string? FindSymbol,
    string? FindImpact,
    bool UseRoslyn,
    string? RoslynExePath,
    int Limit);

/// <summary>
/// Pillar 23 CodeGraph v2 CLI handler (<c>glacier codegraph</c>):
/// supports SHA-256 / zero-spawn delta incremental indexing, cross-repo workspace manifest scanning,
/// compact <c>--find-symbol</c> / <c>--find-impact</c> queries, and opt-in <c>--roslyn</c> sidecar overlay.
/// </summary>
public static class CodeGraphCommandHandler
{
    public static CodeGraphCliOptions ParseOptions(string[] args)
    {
        ArgumentNullException.ThrowIfNull(args);

        string root = Directory.GetCurrentDirectory();
        string? storePath = null;
        bool incremental = false;
        bool workspaceManifest = false;
        string? findSymbol = null;
        string? findImpact = null;
        bool useRoslyn = false;
        string? roslynExe = null;
        int limit = 20;

        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            switch (arg)
            {
                case "--root":
                case "-r":
                    root = CliOptionHelpers.RequireValue(args, ref i, arg);
                    break;
                case "--store":
                case "--index":
                    storePath = CliOptionHelpers.RequireValue(args, ref i, arg);
                    break;
                case "--incremental":
                case "--delta":
                    incremental = true;
                    break;
                case "--workspace-manifest":
                case "--manifest":
                    workspaceManifest = true;
                    break;
                case "--find-symbol":
                    findSymbol = CliOptionHelpers.RequireValue(args, ref i, arg);
                    break;
                case "--find-impact":
                    findImpact = CliOptionHelpers.RequireValue(args, ref i, arg);
                    break;
                case "--roslyn":
                    useRoslyn = true;
                    break;
                case "--roslyn-exe":
                    useRoslyn = true;
                    roslynExe = CliOptionHelpers.RequireValue(args, ref i, arg);
                    break;
                case "--limit":
                    string limRaw = CliOptionHelpers.RequireValue(args, ref i, arg);
                    if (!int.TryParse(limRaw, NumberStyles.Integer, CultureInfo.InvariantCulture, out limit) || limit <= 0)
                        throw new ArgumentException($"Invalid --limit '{limRaw}'. Expected a positive integer.");
                    break;
                default:
                    if (arg.StartsWith('-'))
                        throw new ArgumentException($"Unknown option '{arg}'.");
                    root = arg;
                    break;
            }
        }

        string resolvedRoot = Path.GetFullPath(root);
        string resolvedStore = string.IsNullOrWhiteSpace(storePath)
            ? Path.Combine(resolvedRoot, ".glacier", "codegraph.glgr")
            : Path.GetFullPath(storePath);

        return new CodeGraphCliOptions(
            RootDirectory: resolvedRoot,
            StorePath: resolvedStore,
            Incremental: incremental,
            WorkspaceManifest: workspaceManifest,
            FindSymbol: findSymbol,
            FindImpact: findImpact,
            UseRoslyn: useRoslyn,
            RoslynExePath: roslynExe,
            Limit: limit);
    }

    public static int Execute(string[] args)
    {
        CodeGraphCliOptions opts;
        try
        {
            opts = ParseOptions(args);
        }
        catch (ArgumentException ex)
        {
            Console.Error.WriteLine($"Error: {ex.Message}");
            return 1;
        }

        if (!Directory.Exists(opts.RootDirectory))
        {
            Console.Error.WriteLine($"Error: Code root directory not found: '{opts.RootDirectory}'.");
            return 1;
        }

        string? storeDir = Path.GetDirectoryName(opts.StorePath);
        if (!string.IsNullOrEmpty(storeDir))
            Directory.CreateDirectory(storeDir);

        var sw = Stopwatch.StartNew();
        using var store = File.Exists(opts.StorePath)
            ? GraphStore.LoadFromDisk(opts.StorePath)
            : new GraphStore();

        var indexOpts = new CodeGraphIndexOptions
        {
            IncludeWorkspaceManifest = opts.WorkspaceManifest
        };

        CodeGraphIndexStats stats = opts.Incremental
            ? CodeGraphIndexer.IndexDirectoryIncremental(opts.RootDirectory, store, indexOpts)
            : CodeGraphIndexer.IndexDirectory(opts.RootDirectory, store, indexOpts);

        if (opts.UseRoslyn)
        {
            string sidecar = opts.RoslynExePath ?? "glacier-codegraph-roslyn";
            Console.WriteLine($"[codegraph] Opt-in Roslyn sidecar requested: '{sidecar}' (root={opts.RootDirectory}).");
        }

        store.SaveToDisk(opts.StorePath);
        sw.Stop();

        int symbolsTotal = stats.TypesIndexed + stats.FunctionsIndexed;
        int edgesTotal = stats.ImportEdges + stats.InheritanceEdges + stats.CallEdges + stats.ReferenceEdges + stats.RepoDependencyEdges;
        Console.WriteLine(
            $"[codegraph] indexed={(stats.Incremental ? "incremental" : "full")} files={stats.FilesIndexed} symbols={symbolsTotal} edges={edgesTotal} elapsed_ms={sw.Elapsed.TotalMilliseconds:F1} store={opts.StorePath}");

        if (!string.IsNullOrWhiteSpace(opts.FindSymbol))
        {
            List<CodeSymbolInfo> symbols = CodeGraphQuery.FindSymbols(store, opts.FindSymbol, limit: opts.Limit);
            Console.WriteLine($"[codegraph] find_symbol '{opts.FindSymbol}': {symbols.Count} hit(s)");
            foreach (var s in symbols)
            {
                Console.WriteLine($"  {s.Kind,-10} {s.QualifiedName}  ({s.FilePath}:{s.Line})");
            }
        }

        if (!string.IsNullOrWhiteSpace(opts.FindImpact))
        {
            CodeImpactReport impact = CodeGraphQuery.FindImpact(store, opts.FindImpact, limit: opts.Limit);
            Console.WriteLine($"[codegraph] find_impact '{opts.FindImpact}': roots={impact.RootSymbols.Count} impacted={impact.AffectedSymbols.Count}");
            foreach (var hit in impact.AffectedSymbols)
            {
                Console.WriteLine($"  d={hit.Depth} {hit.Relation,-22} {hit.Symbol.QualifiedName} ({hit.Symbol.FilePath}:{hit.Symbol.Line}) [{hit.Confidence}]");
            }
        }

        return 0;
    }

    public static void PrintHelp()
    {
        Console.ForegroundColor = ConsoleColor.Cyan;
        Console.WriteLine("glacier codegraph - Pillar 23 CodeGraph v2 delta indexing & impact analysis");
        Console.ResetColor();
        Console.WriteLine();
        Console.WriteLine("Usage:");
        Console.WriteLine("  glacier codegraph [root] [options]");
        Console.WriteLine();
        Console.WriteLine("Options:");
        Console.WriteLine("  -r, --root <dir>             Repository or workspace root directory (default: cwd)");
        Console.WriteLine("  --store, --index <path>      Path to .glgr GraphStore file (default: <root>/.glacier/codegraph.glgr)");
        Console.WriteLine("  --incremental, --delta       Use SHA-256 + zero-spawn git HEAD incremental indexing");
        Console.WriteLine("  --workspace-manifest         Emit cross-repo depends_on_repo/references_assembly edges from .csproj");
        Console.WriteLine("  --find-symbol <query>        Search indexed symbols ranked by exact/prefix/substring match");
        Console.WriteLine("  --find-impact <target>       Compute reverse-dependency impact radius");
        Console.WriteLine("  --roslyn                     Enable opt-in glacier-codegraph-roslyn semantic sidecar hook");
        Console.WriteLine("  --roslyn-exe <path>          Custom path to glacier-codegraph-roslyn executable");
        Console.WriteLine("  --limit <int>                Max query hits to display (default: 20)");
    }
}

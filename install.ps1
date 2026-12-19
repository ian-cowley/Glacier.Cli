[CmdletBinding()]
param (
    [string]$Version = "latest",
    [string]$InstallDir = "$env:LOCALAPPDATA\Glacier\bin",
    [string]$ExpectedSha256 = "",
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"

function Test-SafeUninstallDir {
    param([string]$Dir)
    if ([string]::IsNullOrWhiteSpace($Dir)) { return $false }
    $full = [IO.Path]::GetFullPath($Dir).TrimEnd('\', '/')
    $root = [IO.Path]::GetPathRoot($full).TrimEnd('\', '/')
    if ($full -eq $root) { return $false }
    $forbidden = @(
        $env:SystemRoot,
        $env:ProgramFiles,
        ${env:ProgramFiles(x86)},
        $env:USERPROFILE,
        $env:LOCALAPPDATA,
        $env:APPDATA
    ) | Where-Object { -not [string]::IsNullOrWhiteSpace($_) } | ForEach-Object { [IO.Path]::GetFullPath($_).TrimEnd('\', '/') }
    foreach ($f in $forbidden) {
        if ($full.Equals($f, [StringComparison]::OrdinalIgnoreCase)) { return $false }
    }
    return $true
}

function Test-ExactPathEntry {
    param([string]$PathValue, [string]$Entry)
    if ([string]::IsNullOrWhiteSpace($PathValue)) { return $false }
    $target = [IO.Path]::GetFullPath($Entry).TrimEnd('\', '/')
    foreach ($p in ($PathValue -split ";")) {
        if ([string]::IsNullOrWhiteSpace($p)) { continue }
        try {
            if ([IO.Path]::GetFullPath($p.Trim()).TrimEnd('\', '/').Equals($target, [StringComparison]::OrdinalIgnoreCase)) {
                return $true
            }
        } catch { }
    }
    return $false
}

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "  GLACIER CLI: Pure C# .NET 10 AI Platform" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan

if ($Uninstall) {
    Write-Host "`n[Glacier Installer] Uninstalling Glacier CLI..." -ForegroundColor Yellow
    if (!(Test-SafeUninstallDir $InstallDir)) {
        throw "Refusing to uninstall from unsafe directory '$InstallDir'."
    }
    if (Test-Path $InstallDir) {
        $resolved = [IO.Path]::GetFullPath($InstallDir)
        Remove-Item (Join-Path $resolved "*") -Recurse -Force -ErrorAction Stop
        Write-Host "  [OK] Cleared: $resolved" -ForegroundColor Green
    }

    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (Test-ExactPathEntry $UserPath $InstallDir) {
        $target = [IO.Path]::GetFullPath($InstallDir).TrimEnd('\', '/')
        $NewPath = ($UserPath -split ";" | Where-Object {
            if ([string]::IsNullOrWhiteSpace($_)) { return $false }
            try { return -not [IO.Path]::GetFullPath($_.Trim()).TrimEnd('\', '/').Equals($target, [StringComparison]::OrdinalIgnoreCase) }
            catch { return $true }
        }) -join ";"
        [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
        Write-Host "  [OK] Removed $InstallDir from User PATH." -ForegroundColor Green
    }
    Write-Host "`nGlacier CLI has been successfully uninstalled.`n" -ForegroundColor Cyan
    return
}

if (!(Test-Path $InstallDir)) {
    New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
}

$ExeTarget = Join-Path $InstallDir "glacier.exe"
$ScriptDir = if ($MyInvocation.MyCommand.Path) { Split-Path -Parent $MyInvocation.MyCommand.Path } else { "" }
$LocalDistDir = if ($ScriptDir) { Join-Path $ScriptDir "dist\win-x64" } else { "" }
$LocalDistExe = if ($LocalDistDir) { Join-Path $LocalDistDir "glacier.exe" } else { "" }

if ($LocalDistExe -and (Test-Path $LocalDistExe)) {
    Write-Host "`n[1/3] Copying local distribution files to $InstallDir..." -ForegroundColor Yellow
    Copy-Item "$LocalDistDir\*" -Destination $InstallDir -Recurse -Force
    Write-Host "  [OK] Local distribution copied." -ForegroundColor Green
} else {
    $AssetName = "glacier-win-x64.zip"
    if ($Version -eq "latest" -or [string]::IsNullOrWhiteSpace($Version)) {
        $BaseUrl = "https://github.com/ian-cowley/Glacier.Cli/releases/latest/download"
    } else {
        if ($Version -notmatch '^[A-Za-z0-9._-]+$') {
            throw "Invalid version string '$Version'."
        }
        $Tag = if ($Version.StartsWith("v")) { $Version } else { "v$Version" }
        $BaseUrl = "https://github.com/ian-cowley/Glacier.Cli/releases/download/$Tag"
    }

    $DownloadUrl = "$BaseUrl/$AssetName"
    $ChecksumsUrl = "$BaseUrl/SHA256SUMS.txt"
    $TempWorkDir = Join-Path ([IO.Path]::GetTempPath()) ("glacier-install-" + [Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $TempWorkDir -Force | Out-Null
    $ZipPath = Join-Path $TempWorkDir $AssetName

    try {
        Write-Host "`n[1/3] Downloading Glacier CLI ($Version) from GitHub Releases..." -ForegroundColor Yellow
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 -bor [Net.SecurityProtocolType]::Tls13
        Invoke-WebRequest -Uri $DownloadUrl -OutFile $ZipPath -UseBasicParsing

        $ActualHash = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ([string]::IsNullOrWhiteSpace($ExpectedSha256)) {
            $ChecksumsPath = Join-Path $TempWorkDir "SHA256SUMS.txt"
            Invoke-WebRequest -Uri $ChecksumsUrl -OutFile $ChecksumsPath -UseBasicParsing
            $MatchLine = Get-Content -Path $ChecksumsPath | Where-Object { $_ -match ("^([0-9a-fA-F]{64})\s+\*?" + [Regex]::Escape($AssetName) + "$") } | Select-Object -First 1
            if (-not $MatchLine) {
                throw "SHA256SUMS.txt does not contain an entry for $AssetName."
            }
            $ExpectedSha256 = ($MatchLine -split '\s+')[0]
        }

        if (-not $ActualHash.Equals($ExpectedSha256.Trim().ToLowerInvariant(), [StringComparison]::Ordinal)) {
            throw "SHA-256 verification failed for $AssetName (expected $ExpectedSha256, actual $ActualHash)."
        }
        Write-Host "  [OK] SHA-256 verified ($ActualHash). Extracting..." -ForegroundColor Green

        $ExtractDir = Join-Path $TempWorkDir "extract"
        Expand-Archive -Path $ZipPath -DestinationPath $ExtractDir -Force
        $ExtractedExe = Join-Path $ExtractDir "glacier.exe"
        if (Test-Path $ExtractedExe) {
            $sig = Get-AuthenticodeSignature -FilePath $ExtractedExe
            if ($sig.Status -eq 'HashMismatch' -or $sig.Status -eq 'NotTrusted') {
                throw "Authenticode signature check failed for glacier.exe ($($sig.Status))."
            }
        }
        Copy-Item (Join-Path $ExtractDir "*") -Destination $InstallDir -Recurse -Force
    } finally {
        if (Test-Path $TempWorkDir) {
            Remove-Item $TempWorkDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

Write-Host "`n[2/3] Configuring Environment Variables..." -ForegroundColor Yellow
$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (-not (Test-ExactPathEntry $UserPath $InstallDir)) {
    $NewPath = if ([string]::IsNullOrWhiteSpace($UserPath)) { $InstallDir } else { "$UserPath;$InstallDir" }
    [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
    $env:Path = "$env:Path;$InstallDir"
    Write-Host "  [OK] Added '$InstallDir' to User PATH." -ForegroundColor Green
} else {
    Write-Host "  [OK] PATH already includes '$InstallDir'." -ForegroundColor Green
}

Write-Host "`n[3/3] Verifying Glacier CLI Installation..." -ForegroundColor Yellow
if (Test-Path $ExeTarget) {
    & $ExeTarget --help | Out-Null
    Write-Host "`n======================================================================" -ForegroundColor Green
    Write-Host "  SUCCESS: Glacier CLI is installed and ready to use!" -ForegroundColor Green
    Write-Host "  Binary Location: $ExeTarget" -ForegroundColor Gray
    Write-Host "======================================================================" -ForegroundColor Green
    Write-Host "`nQuickstart Commands (open a new terminal window):" -ForegroundColor Cyan
    Write-Host "  glacier devices                                    # Audit NVIDIA/AMD/CPU accelerators"
    Write-Host "  glacier pull Qwen/Qwen2.5-7B-Instruct-GGUF         # Download foundation model"
    Write-Host "  glacier run model.gguf `"Explain relativity`"        # Instant GPU/CPU inference"
    Write-Host "  glacier tune model.gguf --data data.jsonl          # In-process LoRA fine-tuning"
    Write-Host "  glacier serve model.gguf --port 11434              # PagedAttention OpenAI server`n"
} else {
    Write-Error "Installation failed: $ExeTarget not found."
}

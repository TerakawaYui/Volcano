param(
    [Parameter(Mandatory = $true)][string]$FitsPath,
    [string]$OutputDir,
    [ValidateRange(1, 32)][int]$Workers = 3,
    [Nullable[double]]$BeamArcsec,
    [Nullable[double]]$MaxRadiusArcsec,
    [string]$Config,
    [string]$BeamMap,
    [string]$SourceRun,
    [string]$FirstCheck,
    [string]$PythonPath,
    [switch]$NoFigures
)

$ErrorActionPreference = 'Stop'

if (-not $PythonPath) {
    $localVenv = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    $fallbackVenv = Join-Path (Split-Path $PSScriptRoot -Parent) 'Volcano_v5\.venv\Scripts\python.exe'
    $PythonPath = if (Test-Path -LiteralPath $localVenv) { $localVenv } else { $fallbackVenv }
}

if (-not (Test-Path -LiteralPath $PythonPath)) {
    throw 'Python virtual environment not found. Create .venv and install requirements.txt first (see README.md).'
}

$source = (Resolve-Path -LiteralPath $FitsPath -ErrorAction Stop).Path

if (-not $OutputDir) {
    $stamp = [DateTimeOffset]::UtcNow.ToOffset([TimeSpan]::FromHours(8)).ToString('yyyyMMdd_HHmmss')
    $name = [IO.Path]::GetFileNameWithoutExtension($source.TrimEnd('\'))
    $OutputDir = Join-Path $PSScriptRoot "outputs\${name}_$stamp"
}

New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
$OutputDir = (Resolve-Path -LiteralPath $OutputDir).Path

$argsList = @(
    '-u',
    (Join-Path $PSScriptRoot 'main.py'),
    $source,
    '--output', $OutputDir,
    '--workers', "$Workers"
)

if ($null -ne $BeamArcsec)      { $argsList += @('--beam-arcsec', "$BeamArcsec") }
if ($null -ne $MaxRadiusArcsec) { $argsList += @('--max-radius-arcsec', "$MaxRadiusArcsec") }
if ($Config)                    { $argsList += @('--config', (Resolve-Path -LiteralPath $Config).Path) }

if ($BeamMap) {
    $argsList += @('--beam-map', (Resolve-Path -LiteralPath $BeamMap).Path)
} elseif (-not $SourceRun -and $null -eq $BeamArcsec) {
    $argsList += @('--beam-map', (Join-Path $PSScriptRoot 'settings\archive_beams.json'))
}

if ($SourceRun)  { $argsList += @('--recheck', (Resolve-Path -LiteralPath $SourceRun).Path) }
if ($FirstCheck) { $argsList += @('--firstcheck', (Resolve-Path -LiteralPath $FirstCheck).Path) }
if ($NoFigures)  { $argsList += '--no-figures' }

# Prevent nested BLAS/OpenMP oversubscription inside worker processes.
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:PYTHONIOENCODING = 'utf-8'

Write-Host "Output directory: $OutputDir"
Write-Host "To resume an interrupted run, pass -OutputDir `"$OutputDir`"."

$ErrorActionPreference = 'Continue'
& $PythonPath @argsList 2>&1 | Tee-Object -FilePath (Join-Path $OutputDir 'run.log') -Append
$runExit = $LASTEXITCODE

if ($runExit -ne 0) {
    Write-Error "Run exited with code $runExit; check run.log and manifest.json for details."
}
exit $runExit

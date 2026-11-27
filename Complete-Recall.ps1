[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [Parameter(Mandatory = $true)][string]$SourceRun,
    [Parameter(Mandatory = $true)][string]$Fits,
    [Parameter(Mandatory = $true)][string]$Output,
    [ValidateRange(1, 64)][int]$Workers = 6,
    [ValidateSet('Refits', 'Full', 'Compact')][string]$Mode = 'Refits',
    [string]$PythonPath,
    [switch]$NoFigures
)

$ErrorActionPreference = 'Stop'
$workflow = $PSCmdlet

if (-not $PythonPath) {
    $localVenv = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    $fallbackVenv = Join-Path (Split-Path $PSScriptRoot -Parent) 'Volcano_v5\.venv\Scripts\python.exe'
    $PythonPath = if (Test-Path -LiteralPath $localVenv) { $localVenv } else { $fallbackVenv }
}

$sourcePath = (Resolve-Path -LiteralPath $SourceRun).Path
$fitsPath = (Resolve-Path -LiteralPath $Fits).Path
$outputPath = [System.IO.Path]::GetFullPath($Output)

if ($outputPath.Equals($sourcePath, [StringComparison]::OrdinalIgnoreCase) -or
    $outputPath.StartsWith($sourcePath.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Specify a separate output directory outside the source run.'
}

$manifest = Get-Content -LiteralPath (Join-Path $sourcePath 'manifest.json') -Raw | ConvertFrom-Json
if ($manifest.status -ne 'complete') {
    throw 'The source detection run must have status "complete".'
}

$refits = if ($Mode -eq 'Refits') { $outputPath } else { Join-Path $outputPath '_stages\existing_refits' }
$proposals = Join-Path $outputPath '_stages\blind_firstcheck_seeds'

function Invoke-PythonStage([string]$Name, [string[]]$StageArguments) {
    if ($workflow.ShouldProcess($outputPath, $Name + ': ' + ($StageArguments -join ' '))) {
        & $PythonPath @StageArguments
        if ($LASTEXITCODE -ne 0) {
            throw "$Name failed with exit code $LASTEXITCODE"
        }
    }
}

Push-Location -LiteralPath $PSScriptRoot
try {
    Invoke-PythonStage 'Refit eligible candidates' @(
        '-u', '-m', 'pipeline.recovery', $sourcePath,
        '--fits', $fitsPath,
        '--output', $refits,
        '--workers', "$Workers",
        '--no-figures'
    )

    if ($Mode -eq 'Full') {
        Invoke-PythonStage 'Screen FirstCheck envelopes' @(
            '-u', '-m', 'pipeline.recovery_proposals', $sourcePath,
            '--fits', $fitsPath,
            '--output', $proposals,
            '--workers', "$Workers"
        )
        Invoke-PythonStage 'Validate and merge supplemental seeds' @(
            '-u', '-m', 'pipeline.recovery_seeds', $sourcePath,
            '--seeds', (Join-Path $proposals 'firstcheck_wall_seeds.json'),
            '--fits', $fitsPath,
            '--output', $outputPath,
            '--base', $refits,
            '--workers', "$Workers"
        )
    } elseif ($Mode -eq 'Compact') {
        Invoke-PythonStage 'Fit compact projected 3D shells' @(
            '-u', '-m', 'pipeline.compact', $refits,
            '--fits', $fitsPath,
            '--output', $outputPath,
            '--workers', "$Workers"
        )
    }

    if (-not $NoFigures) {
        $renderCode = @'
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from imaging.fits_image import FitsImage
from pipeline.joint_search import export

out = Path(sys.argv[1])
meta = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
with closing(sqlite3.connect(out / 'joint_state.sqlite')) as db, FitsImage(sys.argv[2]) as image:
    report = export(db, image, out, meta['config'], True)
meta.update(report)
(out / 'manifest.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
'@
        Invoke-PythonStage 'Render diagnostic figures' @('-c', $renderCode, $outputPath, $fitsPath)
    }
} finally {
    Pop-Location
}

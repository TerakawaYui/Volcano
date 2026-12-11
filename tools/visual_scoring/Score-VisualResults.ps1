# Run on Windows with Ollama serving the selected vision model.
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Archive,
    [string]$Output = '.\outputs',
    [string]$Model = 'qwen3-vl:4b',
    [string]$Ollama = 'http://127.0.0.1:11434',
    [ValidateRange(1,86400)][int]$TimeoutSec = 600,
    [ValidateRange(0,5)][int]$TimeoutRetries = 1
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$root = (Get-Item -LiteralPath $Archive).FullName.TrimEnd('\')
$tag = (Invoke-RestMethod "$Ollama/api/tags").models | Where-Object name -eq $Model | Select-Object -First 1
if (!$tag.digest) { throw "Model unavailable. Run: ollama pull $Model" }
$run = Join-Path $Output ('LLM_Visual_Scores\' + ($Model -replace '[^A-Za-z0-9._-]', '_') + '_' + $tag.digest.Substring(0,8) + '_v1')
[void][IO.Directory]::CreateDirectory($run)
$prompt = @"
Inspect only the central radio source in this intensity cutout. Ignore axis text and the cyan scale bar.
Describe the ridge in Chinese in one short sentence, specifying clock positions of visible connections or gaps. Do not connect separated peaks by imagination.
Set shape to ring, arc, blobs, filled, or uncertain. Grade visual evidence for a ring OR an arc:
2 = a clearly traceable curved ridge (an open arc can get 2); 1 = some curvature but the connection is ambiguous;
0 = adequate image showing blobs or a filled source without a traceable curved ridge; NA = inadequate evidence to judge.
Return shape, score (string), and evidence in JSON.
"@
$schema = @{type='object';required=@('shape','score','evidence');properties=@{
    shape=@{type='string';enum=@('ring','arc','blobs','filled','uncertain')}
    score=@{type='string';enum=@('0','1','2','NA')}
    evidence=@{type='string'}
}}
function Get-Cutout($file) {
    $img = [Drawing.Bitmap]::new($file)
    try {
        if ($img.Width -ne 1320 -or $img.Height -ne 1140) { throw "Unsupported figure layout: $($img.Width)x$($img.Height)" }
        # Upper-left intensity panel, including its scale bar but excluding the figure-level grading title.
        $rect = [Drawing.Rectangle]::new(40,96,596,480)
        $cut = $img.Clone($rect,$img.PixelFormat)
        $buf = [IO.MemoryStream]::new()
        try {
            $cut.Save($buf,[Drawing.Imaging.ImageFormat]::Png)
            return [Convert]::ToBase64String($buf.ToArray())
        } finally { $cut.Dispose(); $buf.Dispose() }
    } finally { $img.Dispose() }
}
$cats = @(Get-ChildItem -LiteralPath $root -Filter catalog.csv -File -Recurse | Where-Object { $_.Directory.Name -eq 'result' } | Sort-Object FullName)
if (!$cats.Count) { throw "No result/catalog.csv under $root" }
$rows = [Collections.Generic.List[object]]::new()
$fail = 0
$lock = [IO.File]::Open((Join-Path $run 'run.lock'),'OpenOrCreate','ReadWrite','None')
try {
    foreach ($cat in $cats) {
        $relative = $cat.FullName.Substring($root.Length+1)
        Write-Host $relative
        foreach ($src in (Import-Csv -LiteralPath $cat.FullName)) {
            $row = [ordered]@{source_catalog=$relative;rank=$src.rank;candidate_id=$src.candidate_id;model=$Model;status='ok';shape='';score='';evidence='';error=''}
            try {
                if ($src.rank -notmatch '^\d+$') { throw "Invalid rank: $($src.rank)" }
                $name = 'rank_' + $src.rank
                $file = Join-Path $cat.DirectoryName ($name + '.png')
                $dir = Join-Path (Join-Path $run 'cache') (Split-Path $relative -Parent)
                $cache = Join-Path $dir ($name + '.json')
                $hash = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash
                $answer = $null
                if (Test-Path -LiteralPath $cache) {
                    $saved = Get-Content -LiteralPath $cache -Raw -Encoding UTF8 | ConvertFrom-Json
                    if ($saved.hash -eq $hash) { $answer = $saved.answer }
                }
                if (!$answer) {
                    $body = @{model=$Model;stream=$false;format=$schema;options=@{temperature=0};messages=@(@{role='user';content=$prompt;images=@((Get-Cutout $file))})} | ConvertTo-Json -Depth 12 -Compress
                    $request = @{
                        Uri = "$Ollama/api/chat"
                        Method = 'Post'
                        ContentType = 'application/json; charset=utf-8'
                        Body = [Text.Encoding]::UTF8.GetBytes($body)
                        TimeoutSec = $TimeoutSec
                    }
                    # Recent PowerShell versions expose a separate response-read timeout.
                    if ((Get-Command Invoke-RestMethod).Parameters.ContainsKey('OperationTimeoutSeconds')) {
                        $request.OperationTimeoutSeconds = $TimeoutSec
                    }
                    for ($attempt = 0; ; $attempt++) {
                        try {
                            $reply = Invoke-RestMethod @request
                            break
                        } catch {
                            $ex = $_.Exception
                            $timedOut = $false
                            while ($null -ne $ex) {
                                if ($ex -is [TimeoutException] -or $ex -is [Threading.Tasks.TaskCanceledException] -or
                                    ($ex -is [Net.WebException] -and $ex.Status -eq [Net.WebExceptionStatus]::Timeout) -or
                                    $ex.Message -match 'timed?\s*out|timeout|超时') {
                                    $timedOut = $true
                                    break
                                }
                                $ex = $ex.InnerException
                            }
                            if (!$timedOut -or $attempt -ge $TimeoutRetries) { throw }
                            Write-Warning "$relative rank $($src.rank): timeout; retry $($attempt+1)/$TimeoutRetries"
                            Start-Sleep -Seconds (5 * ($attempt+1))
                        }
                    }
                    $answer = $reply.message.content | ConvertFrom-Json
                    if ($answer.shape -notin $schema.properties.shape.enum -or [string]$answer.score -notin $schema.properties.score.enum -or [string]::IsNullOrWhiteSpace($answer.evidence)) { throw 'Invalid model response' }
                    [void][IO.Directory]::CreateDirectory($dir)
                    @{hash=$hash;answer=$answer} | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath "$cache.tmp" -Encoding UTF8
                    Move-Item -LiteralPath "$cache.tmp" -Destination $cache -Force
                }
                foreach ($key in 'shape','score','evidence') { $row[$key]=$answer.$key }
            } catch {
                $row.status='error'; $row.error=$_.Exception.Message; $fail++
                Write-Warning "$relative rank $($src.rank): $($row.error)"
            }
            $rows.Add([pscustomobject]$row)
        }
    }
    if (!$rows.Count) { throw 'No candidate rows found.' }
    $csv = Join-Path $run 'visual_scores.csv'
    $rows | Export-Csv -LiteralPath "$csv.tmp" -Encoding UTF8 -NoTypeInformation
    Move-Item -LiteralPath "$csv.tmp" -Destination $csv -Force
    Write-Host "$($rows.Count) rows, $fail errors. $csv"
    if ($fail) { throw 'Some candidates failed. Check the error column and rerun to retry.' }
} finally { $lock.Dispose() }

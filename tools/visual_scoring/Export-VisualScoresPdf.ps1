# Windows PowerShell 5.1+; no model or browser required.
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Archive,
    [string]$ScoresCsv
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$root = (Get-Item -LiteralPath $Archive).FullName.TrimEnd('\')
if (!$ScoresCsv) {
    $runs = Join-Path (Split-Path $root -Parent) 'LLM_Visual_Scores'
    $found = @(Get-ChildItem -LiteralPath $runs -Filter visual_scores.csv -File -Recurse | Sort-Object LastWriteTime -Descending)
    if (!$found.Count) { throw "No visual_scores.csv under $runs" }
    $ScoresCsv = $found[0].FullName
}
$csv = Get-Item -LiteralPath $ScoresCsv
Write-Host "Reading $($csv.FullName)"
$rows = @(Import-Csv -LiteralPath $csv.FullName -Encoding UTF8)
if (!$rows.Count) { throw 'Empty score table.' }
foreach ($field in 'source_catalog','rank','candidate_id','model','status','shape','score','evidence','error') {
    if ($field -notin $rows[0].PSObject.Properties.Name) { throw "Missing CSV field: $field" }
}
$shapes = @{ring='闭合环';arc='开放弧';blobs='分离亮团';filled='实心源';uncertain='难判'}
$out = Join-Path $csv.DirectoryName 'visual_scores_atlas.pdf'
$temp = Join-Path $csv.DirectoryName ([guid]::NewGuid().ToString()+'.pdf.tmp')
$stream = [IO.File]::Open($temp,'CreateNew','Write','None')
$offsets = [Collections.Generic.List[long]]::new()
function PdfText([string]$s) {
    $bytes = [Text.Encoding]::ASCII.GetBytes($s)
    $stream.Write($bytes,0,$bytes.Length)
}
function Obj([int]$id) {
    $offsets.Add($stream.Position)
    PdfText "$id 0 obj`n"
}
function WriteLineAt($s,$font,$color,$x,$y) {
    $g.DrawString([string]$s,$font,$color,[single]$x,[single]$y)
}
$font = [Drawing.Font]::new('Microsoft YaHei',23,[Drawing.GraphicsUnit]::Pixel)
$big = [Drawing.Font]::new('Microsoft YaHei',33,[Drawing.FontStyle]::Bold,[Drawing.GraphicsUnit]::Pixel)
$small = [Drawing.Font]::new('Microsoft YaHei',19,[Drawing.GraphicsUnit]::Pixel)
$ink = [Drawing.Brushes]::MidnightBlue
$missing = 0
try {
    PdfText "%PDF-1.4`n"
    Obj 1
    PdfText "<< /Type /Catalog /Pages 2 0 R >>`nendobj`n"
    Obj 2
    PdfText "<< /Type /Pages /Count $($rows.Count) /Kids ["
    for ($i=0; $i -lt $rows.Count; $i++) { PdfText "$((3+3*$i)) 0 R " }
    PdfText "] >>`nendobj`n"
    for ($i=0; $i -lt $rows.Count; $i++) {
        $r = $rows[$i]
        $page = 3+3*$i
        $bmp = [Drawing.Bitmap]::new(1360,1570)
        $g = [Drawing.Graphics]::FromImage($bmp)
        $jpeg = [IO.MemoryStream]::new()
        try {
            $g.Clear([Drawing.Color]::White)
            $g.TextRenderingHint = [Drawing.Text.TextRenderingHint]::AntiAliasGridFit
            WriteLineAt "Rank $($r.rank)   $($r.candidate_id)" $big $ink 32 12
            WriteLineAt "$($r.model)    $($i+1) / $($rows.Count)" $small $ink 980 22
            WriteLineAt $r.source_catalog $small ([Drawing.Brushes]::DimGray) 32 66
            $reason = $r.evidence
            if ($r.status -eq 'ok') {
                $grade = if ($r.score -eq 'NA') {'NA · 证据不足'} else {"$($r.score) / 2"}
                $title = "视觉评分   $grade      $($shapes[$r.shape])"
            } else {
                $title = '评分失败'
                $reason = $r.error
            }
            $g.FillRectangle($ink,20,110,1320,62)
            WriteLineAt $title $big ([Drawing.Brushes]::White) 36 116
            $path = $null
            if ($r.rank -match '^\d+$' -and $r.source_catalog) {
                $p = [IO.Path]::GetFullPath((Join-Path $root $r.source_catalog))
                if (!$p.StartsWith($root+'\',[StringComparison]::OrdinalIgnoreCase)) { throw "Unexpected catalog: $p" }
                $path = Join-Path (Split-Path $p -Parent) ("rank_"+$r.rank+".png")
            }
            if ($path -and [IO.File]::Exists($path)) {
                $img = [Drawing.Image]::FromFile($path)
                try {
                    $scale = [Math]::Min(1320.0/$img.Width,1140.0/$img.Height)
                    $w = [int]($scale*$img.Width)
                    $h = [int]($scale*$img.Height)
                    $g.DrawImage($img,[Drawing.Rectangle]::new([int]((1360-$w)/2),178,$w,$h))
                } finally { $img.Dispose() }
            } else {
                $missing++
                WriteLineAt '未找到该候选的展示图' $font $ink 40 510
            }
            $g.DrawLine([Drawing.Pens]::Silver,32,1330,1328,1330)
            $heading = if ($r.status -eq 'ok') {'模型阅图依据'} else {'错误信息'}
            WriteLineAt $heading $font $ink 32 1342
            $box = [Drawing.RectangleF]::new(32,1386,1296,167)
            $g.DrawString([string]$reason,$font,[Drawing.Brushes]::Black,$box)
            $bmp.Save($jpeg,[Drawing.Imaging.ImageFormat]::Jpeg)
            Obj $page
            PdfText "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 680 785] /Resources << /XObject << /Img $($page+1) 0 R >> >> /Contents $($page+2) 0 R >>`nendobj`n"
            Obj ($page+1)
            PdfText "<< /Type /XObject /Subtype /Image /Width 1360 /Height 1570 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length $($jpeg.Length) >>`nstream`n"
            $jpeg.WriteTo($stream)
            PdfText "`nendstream`nendobj`n"
            Obj ($page+2)
            $drawing = "q 680 0 0 785 0 0 cm /Img Do Q`n"
            PdfText "<< /Length $($drawing.Length) >>`nstream`n${drawing}endstream`nendobj`n"
        } finally { $jpeg.Dispose(); $g.Dispose(); $bmp.Dispose() }
    }
    $xref = $stream.Position
    PdfText "xref`n0 $($offsets.Count+1)`n0000000000 65535 f`r`n"
    foreach ($pos in $offsets) { PdfText ($pos.ToString('D10')+" 00000 n`r`n") }
    PdfText "trailer`n<< /Size $($offsets.Count+1) /Root 1 0 R >>`nstartxref`n$xref`n%%EOF`n"
    $stream.Dispose()
    Move-Item -LiteralPath $temp -Destination $out -Force
    Write-Host "$($rows.Count) pages, $missing missing images. $out"
} finally {
    $stream.Dispose(); $font.Dispose(); $small.Dispose(); $big.Dispose()
    if ([IO.File]::Exists($temp)) { [IO.File]::Delete($temp) }
}

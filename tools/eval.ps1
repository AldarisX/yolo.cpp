# eval.ps1 - recall@IoU vs YOLO-format labels, using our own inference binary
param(
    [string]$Model = 'D:\Data\source\aldaris\yolo-board\projects\video-watcher\runs\train\weights\best.pt',
    [string]$DataRoot = 'D:\Data\source\aldaris\yolo-board\projects\video-watcher\dataset',
    [int]$Num = 8,
    [double]$Conf = 0.10,
    [string]$Exe = '.\build\Release\yolo.exe'
)
$names = @('face_m','pussy','dick','pussy_m','dick_m','breast_big','breast_middle','breast_small','breast_flat')
$imgs = Get-ChildItem "$DataRoot\images\train\*.jpg" | Select-Object -First $Num
$hits = 0; $total = 0; $files = 0
foreach ($img in $imgs) {
    & ffmpeg -y -loglevel error -i $img.FullName -pix_fmt rgb24 build\eval.ppm
    $out = & $Exe --model $Model --image build\eval.ppm --threads 32 --conf $Conf 2>&1
    $W = 0; $H = 0
    foreach ($l in $out) {
        if ($l -match 'image: .*?(\d+)x(\d+) ->') { $W = [int]$Matches[1]; $H = [int]$Matches[2]; break }
    }
    if ($W -eq 0) { continue }
    $dets = @()
    foreach ($line in $out) {
        if ($line -match '^\s+(\w+)\s+([0-9.]+)\s+\[(-?[0-9.]+), (-?[0-9.]+), (-?[0-9.]+), (-?[0-9.]+)\]') {
            $dets += [pscustomobject]@{ name = $Matches[1]; x1 = [double]$Matches[3]; y1 = [double]$Matches[4]; x2 = [double]$Matches[5]; y2 = [double]$Matches[6] }
        }
    }
    $lbl = "$DataRoot\labels\train\$($img.BaseName).txt"
    if (-not (Test-Path $lbl)) { continue }
    $files++
    foreach ($gl in Get-Content $lbl) {
        $p = $gl -split '\s+'
        if ($p.Count -lt 5) { continue }
        $c = [int]$p[0]
        $cx = [double]::Parse($p[1], [Globalization.CultureInfo]::InvariantCulture) * $W
        $cy = [double]::Parse($p[2], [Globalization.CultureInfo]::InvariantCulture) * $H
        $bw = [double]::Parse($p[3], [Globalization.CultureInfo]::InvariantCulture) * $W
        $bh = [double]::Parse($p[4], [Globalization.CultureInfo]::InvariantCulture) * $H
        $gx1 = $cx - $bw / 2; $gy1 = $cy - $bh / 2; $gx2 = $cx + $bw / 2; $gy2 = $cy + $bh / 2
        $total++
        $found = $false
        foreach ($d in $dets) {
            if ($d.name -ne $names[$c]) { continue }
            $ix1 = [Math]::Max($gx1, $d.x1); $iy1 = [Math]::Max($gy1, $d.y1)
            $ix2 = [Math]::Min($gx2, $d.x2); $iy2 = [Math]::Min($gy2, $d.y2)
            $iw = $ix2 - $ix1; $ih = $iy2 - $iy1
            if ($iw -le 0 -or $ih -le 0) { continue }
            $inter = $iw * $ih
            $union = ($gx2 - $gx1) * ($gy2 - $gy1) + ($d.x2 - $d.x1) * ($d.y2 - $d.y1) - $inter
            if ($union -gt 0 -and ($inter / $union) -gt 0.5) { $found = $true; break }
        }
        if ($found) { $hits++ }
    }
}
if ($total -gt 0) {
    Write-Output ("files={0} gt={1} hit={2} recall@0.5={3:P1}" -f $files, $total, $hits, ($hits / $total))
} else {
    Write-Output "no GT boxes found"
}

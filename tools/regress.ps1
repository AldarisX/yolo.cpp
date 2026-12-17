# regress.ps1 - layer-by-layer regression against the official ultralytics implementation
#
# For each model: export the letterboxed input from yolo.cpp, run the official model on that exact
# tensor (tools/ref_dump.py), export every layer output from yolo.cpp, then compare per-layer
# cosine similarity (tools/compare_layers.py).
#
# usage:
#   .\tools\regress.ps1                                  # default model set
#   .\tools\regress.ps1 -Models a.pt,b.pt -Image in.ppm
#   .\tools\regress.ps1 -Backend vulkan -VkDevice RTX -Fp16 -Threshold 0.995
param(
    [string[]]$Models = @(
        'D:\Data\source\aldaris\yolo-board\model_base\yolov8n.pt',
        'D:\Data\source\aldaris\yolo-board\model_base\yolo26n.pt',
        'D:\Data\source\aldaris\yolo-board\projects\video-watcher\runs\train\weights\best.pt'
    ),
    [string]$Image = 'build\test.ppm',
    [string]$Python = 'E:\Game\steam\steamapps\common\VRChat\vrc-auto-fish\.venv_rocm\Scripts\python.exe',
    [double]$Threshold = 0.999,
    [string]$OutRoot = 'build\regress',
    [string]$Backend = '',
    [string]$VkDevice = '',
    [switch]$Fp16,
    [string]$Exe = '.\build\Release\yolo.exe'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if (-not (Test-Path $Exe)) { $Exe = '.\build-hip\Release\yolo.exe' }   # same CPU backend, other tree
if (-not (Test-Path $Exe)) { throw "yolo.exe not found (build it first)" }
if (-not (Test-Path $Image)) { throw "image not found: $Image" }
$env:YOLO_CONFIG_DIR = Join-Path $root 'build\ultra_cfg'

$results = @()
foreach ($m in $Models) {
    if (-not (Test-Path $m)) { Write-Warning "skip missing model: $m"; continue }
    $name = [IO.Path]::GetFileNameWithoutExtension($m)
    $dir = Join-Path $OutRoot $name
    Remove-Item -Recurse -Force $dir -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force -Path $dir | Out-Null

    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    $runArgs = @('--model', $m, '--image', $Image, '--threads', '32', '--quiet')
    if ($Backend) { $runArgs += @('--backend', $Backend) }
    if ($VkDevice) { $runArgs += @('--vk-device', $VkDevice) }
    if ($Fp16) { $runArgs += '--fp16' }
    $runArgs += @('--dump-input', (Join-Path $dir 'input.f32'), '--dump-layers', (Join-Path $dir 'ours'))
    & $Exe @runArgs | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "yolo failed for $name (exit $LASTEXITCODE)" }
    & $Python tools\ref_dump.py --model $m --input (Join-Path $dir 'input.f32') --out (Join-Path $dir 'ref.json') --npy-dir (Join-Path $dir 'ref')
    if ($LASTEXITCODE -ne 0) { throw "reference dump failed for $name (exit $LASTEXITCODE)" }
    & $Python tools\compare_layers.py --ours (Join-Path $dir 'ours') --ref (Join-Path $dir 'ref') --threshold $Threshold --json (Join-Path $dir 'compare.json')
    $results += [pscustomobject]@{ model = $name; pass = ($LASTEXITCODE -eq 0) }
}

Write-Host "`n=== summary ===" -ForegroundColor Cyan
$results | Format-Table -AutoSize | Out-String | Write-Host
if ($results | Where-Object { -not $_.pass }) { exit 1 }

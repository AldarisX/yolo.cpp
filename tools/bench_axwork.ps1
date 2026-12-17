# bench_axwork.ps1 - Vulkan benchmark sweep on the AXWork box (RX 6800 XT / Arc A380).
#   powershell -NoProfile -ExecutionPolicy Bypass -File D:\bench\yolo-vk\tools\bench_axwork.ps1
#   ... -Models_ yolo11n,yolo11m -Devices 0 -Iters 50
# Prints one line per (device, model, precision): the per-run means and the median.
# The numbers in docs/vulkan_cross_vendor.md and the README Vulkan table come from this run.
param(
    [string]$Exe = 'D:\bench\yolo-vk\build-vk\Release\yolo.exe',
    [string]$Models = 'D:\bench\yolo-vk\models',
    [int[]]$Devices = @(0, 1),
    [string[]]$ModelNames = @('yolo11n', 'yolo11s', 'yolo11m', 'yolov8n', 'yolo26n'),
    [int]$Reps = 3,
    [int]$Iters = 20
)

# native stderr (the backend prints diagnostics there) must not abort the sweep
$ErrorActionPreference = 'Continue'
$PSNativeCommandUseErrorActionPreference = $false

foreach ($dev in $Devices) {
    $devName = (& $Exe --list-devices | Select-String -Pattern ("^\s*{0}\s+" -f $dev) | ForEach-Object { $_.Line })
    Write-Output ("# device {0}: {1}" -f $dev, $devName.Trim())

    foreach ($m in $ModelNames) {
        foreach ($fp16 in @($true, $false)) {
            $samples = @()
            $extra = if ($fp16) { '--fp16' } else { @() }
            for ($r = 1; $r -le $Reps; $r++) {
                $argv = @('--model', (Join-Path $Models "$m.pt"), '--backend', 'vulkan',
                          '--vk-device', "$dev", '--bench', "$Iters")
                if ($fp16) { $argv += '--fp16' }
                $out = & $Exe @argv 2>&1 | Out-String
                $mm = [regex]::Match($out, 'inference:\s+([0-9.]+)\s+ms')
                if (-not $mm.Success) {
                    Write-Output ("  {0} {1} rep{2}: FAILED" -f $m, $(if ($fp16) { 'fp16' } else { 'fp32' }), $r)
                    Write-Output ($out.Trim())
                    continue
                }
                $samples += [double]$mm.Groups[1].Value
            }
            if ($samples.Count -eq 0) { continue }
            $sorted = $samples | Sort-Object
            $med = $sorted[[int][math]::Floor($sorted.Count / 2)]
            Write-Output ("dev{0}|{1}|{2}|{3}|median={4:N2}" -f $dev, $m, $(if ($fp16) { 'fp16' } else { 'fp32' }),
                          (($samples | ForEach-Object { $_ }) -join ','), $med)
        }
    }
}

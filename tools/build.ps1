# build.ps1 - configure and build yolo.cpp with a chosen set of backends.
#
# The CPU backend is always compiled in; everything else is opt-in:
#
#   .\tools\build.ps1                              # cpu only                -> build/
#   .\tools\build.ps1 -Backends vulkan             # cpu + vulkan            -> build/
#   .\tools\build.ps1 -Backends hip                # cpu + hip (ROCm)        -> build/
#   .\tools\build.ps1 -Backends onednn             # cpu + oneDNN            -> build/
#   .\tools\build.ps1 -Backends vulkan,hip         # all three
#   .\tools\build.ps1 -Backends hip -Archs gfx1030,gfx1036   # one binary, two cards
#   .\tools\build.ps1 -Backends hip -Target yolo_capi -BuildDir build-hip
#
# SDK locations are never hardcoded: the HIP backend is built from whatever HIP_PATH (or
# ROCM_PATH) points at, the Vulkan backend from VULKAN_SDK. Use -RocmRoot / -VulkanSdk only to
# override those for one invocation.
#
# Only the device translation unit (backend_hip.hip) goes through hipcc; CMake's HIP language
# is not available for the Visual Studio generator, so the object is compiled by a custom
# command and linked by the normal MSVC toolchain.
param(
    [string[]]$Backends = 'cpu',
    [string]$BuildDir = 'build',
    [string]$Config = 'Release',
    [string]$Target = '',
    [string[]]$Archs = '',
    [string]$RocmRoot = '',
    [string]$VulkanSdk = '',
    [switch]$NoCopyDeps,
    [switch]$Clean
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

# [string[]] so that both `-Backends vulkan,hip` (a PowerShell array) and
# `-Backends vulkan;hip` / `-File ... -Backends vulkan,hip` (one literal string) work
$list = (($Backends -join ';') -replace ',', ';' -replace '\+', ';')
$list = (($list -split ';') | ForEach-Object { $_.Trim() } | Where-Object { $_ }) -join ';'
if (-not $list) { $list = 'cpu' }

if ($Clean) {
    Remove-Item -Recurse -Force $BuildDir -ErrorAction SilentlyContinue
}

$cfg = @('-S', $root, '-B', $BuildDir, "-DYOLO_BACKENDS=$list")
if ($RocmRoot) { $cfg += "-DYOLO_ROCM_ROOT=$RocmRoot" }
if ($VulkanSdk) { $cfg += "-DYOLO_VULKAN_SDK=$VulkanSdk" }
if ($Archs) {
    $archList = (($Archs -join ';') -replace ',', ';' -split ';' | ForEach-Object { $_.Trim() } |
                 Where-Object { $_ }) -join ';'
    $cfg += "-DAMDGPU_TARGETS=$archList"
}
if ($NoCopyDeps) { $cfg += '-DYOLO_COPY_DEPS=OFF' }

if ($list -match 'hip' -and -not $RocmRoot -and -not $env:HIP_PATH -and -not $env:ROCM_PATH) {
    throw 'the hip backend needs HIP_PATH (or ROCM_PATH) pointing at the ROCm root, ' +
          'or pass -RocmRoot <path>'
}
if ($list -match 'vulkan' -and -not $VulkanSdk -and -not $env:VULKAN_SDK) {
    throw 'the vulkan backend needs VULKAN_SDK pointing at the Vulkan SDK root, ' +
          'or pass -VulkanSdk <path>'
}

Write-Host "configure: cmake $($cfg -join ' ')"
& cmake @cfg
if ($LASTEXITCODE -ne 0) { throw "cmake configure failed with $LASTEXITCODE" }

$buildArgs = @('--build', $BuildDir, '--config', $Config)
if ($Target) { $buildArgs += @('--target', $Target) }
Write-Host "build: cmake $($buildArgs -join ' ')"
& cmake @buildArgs
if ($LASTEXITCODE -ne 0) { throw "cmake build failed with $LASTEXITCODE" }

$out = Join-Path $BuildDir $Config
Write-Host ''
Write-Host "artifacts in ${out}:"
foreach ($n in @('yolo.exe', 'yolocpp.dll')) {
    $p = Join-Path $out $n
    if (Test-Path $p) { Write-Host ("  {0}  {1:0.0} MB" -f $n, ((Get-Item $p).Length / 1MB)) }
}
if (-not $NoCopyDeps) {
    $bundled = @(Get-ChildItem $out -Filter 'amdhip64*.dll' -ErrorAction SilentlyContinue)
    if ($bundled.Count -gt 0) {
        $mb = ((Get-ChildItem $out -File -Recurse | Measure-Object Length -Sum).Sum / 1MB)
        Write-Host ("  (+ staged runtime DLLs, {0:0} MB total)" -f $mb)
    }
}

param(
    [string]$BlenderPython = "C:\Users\azoo\git\build_windows_Release_x64_vc17_Release\bin\5.2\python\bin\python.exe",
    [string]$BlenderExecutable = "C:\Users\azoo\git\build_windows_Release_x64_vc17_Release\bin\blender.exe",
    [string]$OptixRoot = "C:\Users\azoo\git\optix-sdk-9.1.0",
    [string]$Configuration = "Release",
    [switch]$SkipBenchmark
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BuildDirectory = Join-Path $ProjectRoot "build"
$NativeSource = Join-Path $ProjectRoot "native"

if (-not (Test-Path -LiteralPath $BlenderPython)) {
    throw "Blender Python not found: $BlenderPython"
}
if (-not (Test-Path -LiteralPath $BlenderExecutable)) {
    throw "Blender executable not found: $BlenderExecutable"
}
if (-not (Test-Path -LiteralPath (Join-Path $OptixRoot "include\optix.h"))) {
    throw "OptiX SDK 9.1 headers not found: $OptixRoot"
}

cmake -S $NativeSource -B $BuildDirectory -G "Visual Studio 17 2022" -A x64 `
    "-DPython3_EXECUTABLE=$BlenderPython" `
    "-DBGRP_OPTIX_ROOT=$OptixRoot" `
    "-DADMM_OUTPUT_DIRECTORY=$ProjectRoot"
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }

cmake --build $BuildDirectory --config $Configuration --target _admm_native_0_1_0 --parallel
if ($LASTEXITCODE -ne 0) { throw "Native build failed" }

& $BlenderPython (Join-Path $ProjectRoot "tools\validate_native.py")
if ($LASTEXITCODE -ne 0) { throw "Native validation failed" }

& $BlenderPython (Join-Path $ProjectRoot "tests\cache_format_check.py")
if ($LASTEXITCODE -ne 0) { throw "Cache identity validation failed" }

& $BlenderPython (Join-Path $ProjectRoot "tests\recipe_check.py")
if ($LASTEXITCODE -ne 0) { throw "Recipe validation failed" }

& $BlenderExecutable --background --factory-startup `
    --python (Join-Path $ProjectRoot "tests\simulation_feedback_check.py")
if ($LASTEXITCODE -ne 0) { throw "Surface Feedback validation failed" }

& $BlenderExecutable --background --factory-startup `
    --python (Join-Path $ProjectRoot "tests\blender_bgrp_smoke.py")
if ($LASTEXITCODE -ne 0) { throw "Blender Bone-Guided OptiX validation failed" }

if (-not $SkipBenchmark) {
    & $BlenderPython (Join-Path $ProjectRoot "tools\benchmark_collision.py") `
        --strands 256 --face-subdivisions 32 --repetitions 3
    if ($LASTEXITCODE -ne 0) { throw "Collision backend benchmark failed" }
}

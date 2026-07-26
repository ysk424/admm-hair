[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"

$componentRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$repositoryRoot = [IO.Path]::GetFullPath((Join-Path $componentRoot ".."))
$distRoot = [IO.Path]::GetFullPath((Join-Path $repositoryRoot "dist"))
$stagingRoot = [IO.Path]::GetFullPath((Join-Path $repositoryRoot "build\bgrp-source-package"))

$cmakeText = Get-Content -LiteralPath (Join-Path $componentRoot "CMakeLists.txt") -Raw
$versionMatch = [regex]::Match(
    $cmakeText,
    'project\s*\(\s*bone_guided_ray_projection\s+VERSION\s+([0-9]+(?:\.[0-9]+){2})',
    [Text.RegularExpressions.RegexOptions]::IgnoreCase
)
if (-not $versionMatch.Success) {
    throw "Could not read the BGRP version from CMakeLists.txt"
}

$packageName = "bone_guided_ray_projection-$($versionMatch.Groups[1].Value)"
$packageRoot = Join-Path $stagingRoot $packageName
$zipPath = Join-Path $distRoot "$packageName.zip"

function Assert-ChildPath {
    param(
        [Parameter(Mandatory)] [string] $Path,
        [Parameter(Mandatory)] [string] $Parent
    )

    $fullPath = [IO.Path]::GetFullPath($Path).TrimEnd([IO.Path]::DirectorySeparatorChar)
    $fullParent = [IO.Path]::GetFullPath($Parent).TrimEnd([IO.Path]::DirectorySeparatorChar)
    $prefix = $fullParent + [IO.Path]::DirectorySeparatorChar
    if (-not $fullPath.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to modify a path outside '$fullParent': '$fullPath'"
    }
}

Assert-ChildPath -Path $stagingRoot -Parent (Join-Path $repositoryRoot "build")
Assert-ChildPath -Path $zipPath -Parent $distRoot

if (Test-Path -LiteralPath $stagingRoot) {
    Remove-Item -LiteralPath $stagingRoot -Recurse -Force
}
if (Test-Path -LiteralPath $zipPath) {
    Remove-Item -LiteralPath $zipPath -Force
}

New-Item -ItemType Directory -Path $packageRoot -Force | Out-Null
New-Item -ItemType Directory -Path $distRoot -Force | Out-Null

$packageEntries = @(
    "CMakeLists.txt",
    "LICENSE",
    "README.md",
    "cmake",
    "include",
    "src",
    "tests",
    "tools"
)

foreach ($entry in $packageEntries) {
    $source = Join-Path $componentRoot $entry
    if (-not (Test-Path -LiteralPath $source)) {
        throw "Required package entry is missing: '$source'"
    }
    Copy-Item -LiteralPath $source -Destination $packageRoot -Recurse -Force
}

Compress-Archive -LiteralPath $packageRoot -DestinationPath $zipPath -CompressionLevel Optimal
Write-Output $zipPath

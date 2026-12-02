<#
.SYNOPSIS
    ShadowVox 统一双轨发布入口（单文件独立版 + THE SHADOW Manager 不可变校验包）。
.DESCRIPTION
    遵循 THE SHADOW 全家桶统一打包规范：
      -Target standalone : 调用 tools/build_release.py 构建 ShadowVox-<ver>.exe 并生成 SHA256SUMS.txt
      -Target manager    : 对成品执行 --shadow-self-test --json 无界面探针（可选 -SkipProbe 适配旧版成品）并用 shadow-pack 产出 Zip64 校验包与 .report.json
      -Target all        : 一次构建同时产出 standalone 与 manager（默认）
#>
[CmdletBinding()]
param(
    [ValidateSet('standalone', 'manager', 'all')]
    [string]$Target = 'all',

    [string]$OutDir,
    [string]$ManagerOutDir,
    [string]$ShadowPackExe,
    [string]$PrebuiltExe,
    [string]$OverrideVersion,
    [switch]$Candidate,
    [switch]$SkipBuild,
    [switch]$SkipProbe,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$RepoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))

$initText = Get-Content -LiteralPath (Join-Path $RepoRoot 'src\shadowvox\__init__.py') -Raw
if ($initText -notmatch '__version__\s*=\s*["'']([^"'']+)["'']') {
    throw '无法从 src/shadowvox/__init__.py 解析 __version__'
}
$Version = if (-not [string]::IsNullOrWhiteSpace($OverrideVersion)) { $OverrideVersion.Trim() } else { $Matches[1] }

if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $RepoRoot "dist-release\v$Version"
} else {
    $OutDir = [System.IO.Path]::GetFullPath($OutDir)
}

$StandaloneOut = Join-Path $OutDir 'standalone'
$ManagerOut = Join-Path $OutDir 'manager'

if ([string]::IsNullOrWhiteSpace($ShadowPackExe)) {
    $candidates = @(
        $env:SHADOW_PACK_EXE,
        (Join-Path (Split-Path -Parent $RepoRoot) 'shadowstarter\src-tauri\target\release\shadow-pack.exe'),
        'C:\_MY_WORK\shadowstarter\src-tauri\target\release\shadow-pack.exe'
    ) | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
    $ShadowPackExe = ($candidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1)
}

function Find-PythonExe {
    $candidates = @(
        $env:SHADOWVOX_PYTHON,
        (Join-Path $RepoRoot '.venv\Scripts\python.exe'),
        (Get-Command python -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -ErrorAction SilentlyContinue)
    ) | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
    return ($candidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1)
}

function Write-Sha256Sums([string]$Directory) {
    $files = Get-ChildItem -LiteralPath $Directory -File | Where-Object { $_.Name -ne 'SHA256SUMS.txt' } | Sort-Object Name
    $lines = foreach ($f in $files) {
        $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $f.FullName).Hash.ToLowerInvariant()
        "$hash *$($f.Name)"
    }
    [System.IO.File]::WriteAllLines(
        (Join-Path $Directory 'SHA256SUMS.txt'),
        [string[]]$lines,
        [System.Text.UTF8Encoding]::new($false)
    )
}

Write-Host "=== ShadowVox v$Version 双轨发布 ===" -ForegroundColor Cyan
Write-Host "  Target        : $Target"
Write-Host "  OutDir        : $OutDir"
if ($ManagerOutDir) { Write-Host "  ManagerOutDir : $ManagerOutDir" }
if ($PrebuiltExe) { Write-Host "  PrebuiltExe   : $PrebuiltExe" }

if ($DryRun) {
    Write-Host '[DryRun] 计划产出:' -ForegroundColor Yellow
    if ($Target -in @('standalone', 'all')) {
        Write-Host "  - standalone: $StandaloneOut\ShadowVox-$Version.exe + SHA256SUMS.txt"
    }
    if ($Target -in @('manager', 'all')) {
        Write-Host "  - manager   : $ManagerOut\shadowvox-$Version-windows-x64-app.zip(.partNofM) + .report.json"
    }
    exit 0
}

$exePath = $null
if (-not [string]::IsNullOrWhiteSpace($PrebuiltExe)) {
    $exePath = [System.IO.Path]::GetFullPath($PrebuiltExe)
    if (-not (Test-Path -LiteralPath $exePath -PathType Leaf)) {
        throw "找不到指定的 PrebuiltExe: $exePath"
    }
} else {
    $defaultDistExe = if ($Candidate) {
        Join-Path $RepoRoot "out\releases\$Version\candidate\ShadowVox-$Version.exe"
    } else {
        Join-Path $RepoRoot "dist\ShadowVox-$Version.exe"
    }

    if (-not $SkipBuild) {
        $py = Find-PythonExe
        if (-not $py) { throw '找不到 Python 构建环境，请激活 .venv 或设置 SHADOWVOX_PYTHON' }
        $buildArgs = @((Join-Path $RepoRoot 'tools\build_release.py'))
        if ($Candidate) { $buildArgs += '--candidate' }
        & $py @buildArgs
        if ($LASTEXITCODE -ne 0) { throw "tools/build_release.py 失败 (exit=$LASTEXITCODE)" }
    }

    if (-not (Test-Path -LiteralPath $defaultDistExe -PathType Leaf)) {
        throw "未找到 ShadowVox 可执行产物: $defaultDistExe（可用 -PrebuiltExe 指定成品）"
    }
    $exePath = $defaultDistExe
}

if ($Target -in @('standalone', 'all')) {
    New-Item -ItemType Directory -Force -Path $StandaloneOut | Out-Null
    Copy-Item -LiteralPath $exePath -Destination (Join-Path $StandaloneOut "ShadowVox-$Version.exe") -Force
    foreach ($sidecar in @('.release.json', '.sha256')) {
        $cand = [System.IO.Path]::ChangeExtension($exePath, $sidecar)
        if (Test-Path -LiteralPath $cand -PathType Leaf) {
            Copy-Item -LiteralPath $cand -Destination $StandaloneOut -Force
        }
    }
    Write-Sha256Sums $StandaloneOut
    Write-Host "[standalone] 完成: $StandaloneOut" -ForegroundColor Green
}

if ($Target -in @('manager', 'all')) {
    if (-not $ShadowPackExe -or -not (Test-Path -LiteralPath $ShadowPackExe -PathType Leaf)) {
        throw '找不到 shadow-pack.exe，请先在 shadowstarter 运行: pwsh -File scripts/release.ps1 -Target tools'
    }
    New-Item -ItemType Directory -Force -Path $ManagerOut | Out-Null

    $gitCommit = (git -C $RepoRoot rev-parse HEAD 2>$null)
    if ([string]::IsNullOrWhiteSpace($gitCommit)) { $gitCommit = 'local' }

    $stageRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("shadowvox-stage-" + [Guid]::NewGuid().ToString('N'))
    try {
        $appDir = Join-Path $stageRoot 'app'
        New-Item -ItemType Directory -Force -Path $appDir | Out-Null
        Copy-Item -LiteralPath $exePath -Destination (Join-Path $appDir 'ShadowVox.exe') -Force
        Copy-Item -LiteralPath (Join-Path $RepoRoot 'LICENSE') -Destination (Join-Path $appDir 'LICENSE') -Force
        if (Test-Path -LiteralPath (Join-Path $RepoRoot 'THIRD_PARTY.txt') -PathType Leaf) {
            Copy-Item -LiteralPath (Join-Path $RepoRoot 'THIRD_PARTY.txt') -Destination (Join-Path $appDir 'THIRD_PARTY.txt') -Force
        }

        if (-not $SkipProbe) {
            $probeFile = Join-Path $stageRoot 'shadowvox-probe.json'
            $env:SHADOW_PROBE_REPORT_FILE = $probeFile
            $proc = Start-Process -FilePath (Join-Path $appDir 'ShadowVox.exe') -ArgumentList @('--shadow-self-test', '--json') -WorkingDirectory $appDir -NoNewWindow -Wait -PassThru
            Remove-Item Env:SHADOW_PROBE_REPORT_FILE -ErrorAction SilentlyContinue
            if ($proc.ExitCode -ne 0) {
                throw "ShadowVox --shadow-self-test 探针失败 (exit=$($proc.ExitCode))"
            }
            if (-not (Test-Path -LiteralPath $probeFile -PathType Leaf)) {
                throw 'ShadowVox --shadow-self-test 未写出探针报告'
            }
            $probeJson = Get-Content -LiteralPath $probeFile -Raw | ConvertFrom-Json
            if (-not $probeJson.ok) {
                throw "ShadowVox 自检探针未通过: $(Get-Content -LiteralPath $probeFile -Raw)"
            }
            Write-Host "[manager] probe OK: shadowvox v$($probeJson.version)" -ForegroundColor Green
        } else {
            Write-Host '[manager] 已按 -SkipProbe 跳过旧版成品探针校验（便携封装模式）' -ForegroundColor Yellow
        }

        & $ShadowPackExe pack `
            --product shadowvox `
            --version $Version `
            --package app `
            --label '主程序与内置修音模型' `
            --input $stageRoot `
            --license 'app/LICENSE' `
            --commit $gitCommit `
            --split-mb 1400 `
            --out $ManagerOut
        if ($LASTEXITCODE -ne 0) { throw "shadow-pack failed (exit=$LASTEXITCODE)" }

        if (-not [string]::IsNullOrWhiteSpace($ManagerOutDir)) {
            $syncDir = [System.IO.Path]::GetFullPath($ManagerOutDir)
            New-Item -ItemType Directory -Force -Path $syncDir | Out-Null
            Get-ChildItem -LiteralPath $ManagerOut -File | Copy-Item -Destination $syncDir -Force
            Write-Host "[manager] 已同步到: $syncDir" -ForegroundColor Green
        }
    } finally {
        if (Test-Path -LiteralPath $stageRoot) {
            Remove-Item -Recurse -Force $stageRoot
        }
    }
    Write-Host "[manager] 完成: $ManagerOut" -ForegroundColor Green
}

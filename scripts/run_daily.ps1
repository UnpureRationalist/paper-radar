# Paper Radar 每日运行脚本（Windows）
# 用法：.\scripts\run_daily.ps1
#      .\scripts\run_daily.ps1 -Lag 2 --no-fulltext
# 可选：在项目根目录放 .env，写入 DEEPSEEK_API_KEY=sk-xxx，本脚本会自动加载。

param(
    [switch]$NoLlm,
    [switch]$NoFulltext,
    [int]$Lag = 0
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONIOENCODING = "utf-8"

# 轻量 .env 加载（不覆盖已存在的环境变量）
$envFile = Join-Path $root ".env"
if (Test-Path $envFile) {
    Get-Content $envFile -Encoding utf8 | ForEach-Object {
        if ($_ -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$') {
            $key = $Matches[1]
            $value = $Matches[2].Trim('"').Trim("'")
            if (-not (Test-Path "env:$key")) {
                Set-Item -Path "env:$key" -Value $value
            }
        }
    }
}

$logDir = Join-Path $root "data\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$logFile = Join-Path $logDir "daily-$stamp.log"

$arguments = @("-m", "paper_radar", "digest", "--lag", "$Lag")
if ($NoLlm) { $arguments += "--no-llm" }
if ($NoFulltext) { $arguments += "--no-fulltext" }

Write-Host "[paper-radar] running: python $($arguments -join ' ')"
& python @arguments 2>&1 | Tee-Object -FilePath $logFile
$code = $LASTEXITCODE
Write-Host "[paper-radar] exit=$code log=$logFile"
exit $code

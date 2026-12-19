# 注册 Windows 每日定时任务
# 用法（当前用户即可，无需管理员）：
#   .\scripts\register_task.ps1
#   .\scripts\register_task.ps1 -Time 08:30 -Name "PaperRadarDaily"
# 取消：Unregister-ScheduledTask -TaskName "PaperRadarDaily" -Confirm:$false

param(
    [string]$Time = "08:30",
    [string]$Name = "PaperRadarDaily",
    [int]$Lag = 0
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$runner = Join-Path $root "scripts\run_daily.ps1"
if (-not (Test-Path $runner)) { throw "找不到 $runner" }

$action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$runner`"" `
    -WorkingDirectory $root

$trigger = New-ScheduledTaskTrigger -Daily -At $Time

$settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -DontStopIfGoingOnBatteries `
    -AllowStartIfOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 1)

Register-ScheduledTask `
    -TaskName $Name `
    -Action $action `
    -Trigger $trigger `
    -Settings $settings `
    -Description "Paper Radar: 每日 arXiv AI Infra 论文雷达（T+$Lag）" `
    -Force | Out-Null

Write-Host "已注册计划任务：$Name，每天 $Time 运行"
Write-Host "手动触发：Start-ScheduledTask -TaskName $Name"
Write-Host "查看状态：Get-ScheduledTask -TaskName $Name | Get-ScheduledTaskInfo"

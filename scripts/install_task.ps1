# Registers a Windows scheduled task that starts the recorder every weekday at 09:00.
# The recorder records the option chain every minute until 15:30, then saves the day's candles.
# Usage (PowerShell, from anywhere):  powershell -ExecutionPolicy Bypass -File scripts\install_task.ps1
# Remove it with:                     Unregister-ScheduledTask -TaskName OptionsAgentRecorder -Confirm:$false
param([string]$At = "09:00")

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$uv = (Get-Command uv).Source

$action = New-ScheduledTaskAction -Execute $uv -Argument "run --project `"$repo`" optagent record" -WorkingDirectory $repo
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday -At $At
$settings = New-ScheduledTaskSettingsSet -WakeToRun -StartWhenAvailable -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 8)
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive

Register-ScheduledTask -TaskName "OptionsAgentRecorder" -Action $action -Trigger $trigger -Settings $settings `
    -Principal $principal -Description "Options agent: record NIFTY/BANKNIFTY/SENSEX option chains" -Force | Out-Null

Get-ScheduledTask -TaskName "OptionsAgentRecorder" | Select-Object TaskName, State

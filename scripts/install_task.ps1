# Registers the Windows scheduled task that runs the recorder on trading days.
#  - Starts at 09:00 Mon-Fri and re-checks every 10 minutes until 15:45, so a crash or reboot mid-day
#    is recovered within 10 minutes (a running recorder is never started twice: IgnoreNew).
#  - Also runs at logon, so if the PC was off at close the day's candles are fetched when you log in.
#  - Wakes the PC from sleep; the recorder then keeps it awake until it finishes.
# Usage (PowerShell):  powershell -ExecutionPolicy Bypass -File scripts\install_task.ps1
# Remove:              Unregister-ScheduledTask -TaskName OptionsAgentRecorder -Confirm:$false
param([string]$At = "09:00")

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$uv = (Get-Command uv).Source

$action = New-ScheduledTaskAction -Execute $uv -Argument "run --project `"$repo`" optagent record" -WorkingDirectory $repo

$daily = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday -At $At
$repeat = New-ScheduledTaskTrigger -Once -At $At -RepetitionInterval (New-TimeSpan -Minutes 10) `
    -RepetitionDuration (New-TimeSpan -Hours 6 -Minutes 45)
$daily.Repetition = $repeat.Repetition
$logon = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME

$settings = New-ScheduledTaskSettingsSet -WakeToRun -StartWhenAvailable -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 8)
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive

Register-ScheduledTask -TaskName "OptionsAgentRecorder" -Action $action -Trigger @($daily, $logon) `
    -Settings $settings -Principal $principal `
    -Description "Options agent: record NIFTY/BANKNIFTY/SENSEX option chains" -Force | Out-Null

Get-ScheduledTask -TaskName "OptionsAgentRecorder" | Select-Object TaskName, State

<#
.SYNOPSIS
  Keep the computer from going to sleep while long jobs run, then let it sleep again.

.DESCRIPTION
  While any PowerShell process whose command line contains one of -Scripts is running, this asks
  Windows not to idle-sleep (SetThreadExecutionState, the call video players use). It changes no
  setting: the request ends when this script exits, i.e. once none of those jobs is left, or when it
  is stopped. The display may still turn off. A closed laptop lid, choosing Sleep, or a Windows Update
  restart are not prevented.

.EXAMPLE
  .\keep_awake_while.ps1 -Scripts track_social.ps1, run_workbook.ps1
#>
param([Parameter(Mandatory)] [string[]]$Scripts, [int]$CheckSeconds = 60)
# pwsh -File passes "a,b" as one string: split it
$Scripts = @($Scripts | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
Add-Type -Namespace Win32 -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
$ES_CONTINUOUS = [uint32]"0x80000000"; $ES_SYSTEM_REQUIRED = [uint32]"0x00000001"
function Test-Running {
    $me = $PID
    @(Get-CimInstance Win32_Process -Filter "Name='pwsh.exe' OR Name='powershell.exe'" | Where-Object {
        $p = $_
        # not this script or the shell that started it (their command lines name the scripts too)
        $p.ProcessId -ne $me -and $p.CommandLine -notlike "*keep_awake_while*" -and
            ($Scripts | Where-Object { $p.CommandLine -like "*$_*" })
    }).Count -gt 0
}
"keeping awake while: $($Scripts -join ', ') ($(Get-Date -Format s))"
try {
    while (Test-Running) {
        [void][Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)
        Start-Sleep -Seconds $CheckSeconds
    }
} finally {
    [void][Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS)
    "none left; sleep allowed again ($(Get-Date -Format s))"
}

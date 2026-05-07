# Kill ALL vision worker/supervisor processes by matching command line.
# Used by local_vision_supervisor.bat to ensure a clean start, and by
# local_vision_supervisor_stop.bat for the hard-stop path.
#
# Apr 27 2026: replaces brittle `tasklist /V /FI` + findstr matching that
# was depending on window title. Now matches the actual CommandLine via
# CIM, which is guaranteed reliable on Windows.

$ErrorActionPreference = 'SilentlyContinue'

$patterns = @(
    '_worker_loop',
    'local_vision_worker.py',
    'local_vision_supervisor.py',
    'local_vision_runner.py'
)

$timestamp = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'

# Match cmd.exe AND python.exe processes with vision-related command lines.
$victims = Get-CimInstance Win32_Process |
    Where-Object {
        $_.Name -in @('cmd.exe', 'python.exe', 'pythonw.exe') -and
        $_.CommandLine -and
        ($patterns | Where-Object { $_ -ne $null -and $_.Length -gt 0 } | ForEach-Object { $_ } |
            Where-Object { $procCmd = $cmdLine = $_; $false }) -or $false
    }

# The above filter form is too cute. Simpler:
$victims = Get-CimInstance Win32_Process | Where-Object {
    if (-not $_.CommandLine) { return $false }
    if ($_.Name -notin @('cmd.exe', 'python.exe', 'pythonw.exe')) { return $false }
    foreach ($pat in $patterns) {
        if ($_.CommandLine -like "*$pat*") { return $true }
    }
    return $false
}

if (-not $victims) {
    Write-Output "[$timestamp] kill_vision_chain: nothing to kill"
    exit 0
}

foreach ($v in $victims) {
    $cmdShort = ''
    if ($v.CommandLine) {
        $cmdShort = $v.CommandLine.Substring(0, [Math]::Min(120, $v.CommandLine.Length))
    }
    Write-Output "[$timestamp] kill_vision_chain: kill PID=$($v.ProcessId) name=$($v.Name) cmd=$cmdShort"
    try {
        & taskkill /F /T /PID $v.ProcessId 2>&1 | Out-Null
    } catch {
        Write-Output "[$timestamp] kill_vision_chain: taskkill failed for PID=$($v.ProcessId): $_"
    }
}

Write-Output "[$timestamp] kill_vision_chain: killed $($victims.Count) processes"

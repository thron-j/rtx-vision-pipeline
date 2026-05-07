# External watchdog for the vision worker fleet.
#
# Runs every 2 minutes via Scheduled Task "JEHVisionWatchdog" -- independent
# of the supervisor BAT, so it survives any failure in the supervisor chain.
#
# Detects two failure modes:
#
#   1. Stuck worker python: a local_vision_worker.py process exists for a
#      role (A or B) but its log file hasn't been written to in
#      STALE_THRESHOLD_SEC (default 240s = 4 min). Worker normally writes a
#      log line per asset and per claim poll, so a 4-min silence means
#      it's wedged. Kill the python; supervisor BAT respawn loop catches
#      the exit and restarts cleanly.
#
#   2. Supervisor dead: no _worker_loop.bat for role A or role B is alive.
#      Trigger JEHVisionSupervisor to bring the workers back.
#
# Idempotent. Logs every action to logs/watchdog.log.

$ErrorActionPreference = 'Stop'

$BACKEND_DIR = 'E:\auton dropshipper\backend'
$LOG_DIR     = Join-Path $BACKEND_DIR 'logs'
$WATCHDOG_LOG = Join-Path $LOG_DIR 'watchdog.log'
$PAUSE_FILE = Join-Path $BACKEND_DIR 'tmp\local_vision_paused'

$STALE_THRESHOLD_SEC = 240
if ($env:JEH_VISION_WATCHDOG_STALE_SEC) {
    $STALE_THRESHOLD_SEC = [int]$env:JEH_VISION_WATCHDOG_STALE_SEC
}

# Cold-start grace: workers take 3-5 min to download/load BiRefNet + AuraSR
# (and sometimes FLUX) on first spawn. Don't kill anything younger than this.
$MIN_PROCESS_AGE_SEC = 360
if ($env:JEH_VISION_WATCHDOG_MIN_AGE_SEC) {
    $MIN_PROCESS_AGE_SEC = [int]$env:JEH_VISION_WATCHDOG_MIN_AGE_SEC
}

if (-not (Test-Path $LOG_DIR)) { New-Item -ItemType Directory -Path $LOG_DIR | Out-Null }

function Write-WatchdogLog {
    param([string]$msg)
    $ts = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
    "[$ts] $msg" | Add-Content -Path $WATCHDOG_LOG -Encoding utf8
}

if (Test-Path $PAUSE_FILE) {
    Write-WatchdogLog "paused marker present at $PAUSE_FILE -- skipping worker supervision"
    exit 0
}

function Get-LatestWorkerLog {
    param([string]$role)
    $pattern = "worker_${role}_*.log"
    Get-ChildItem -Path $LOG_DIR -Filter $pattern -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
}

function Get-WorkerProcesses {
    $procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue
    $out = @()
    foreach ($p in $procs) {
        if ($p.CommandLine -and ($p.CommandLine -like '*local_vision_worker.py*')) {
            $out += $p
        }
    }
    return $out
}

function Get-WorkerLoopBat {
    param([string]$role)
    $procs = Get-CimInstance Win32_Process -Filter "Name='cmd.exe'" -ErrorAction SilentlyContinue
    foreach ($p in $procs) {
        if (-not $p.CommandLine) { continue }
        if ($p.CommandLine -notlike '*_worker_loop.bat*') { continue }
        if ($p.CommandLine -match "_worker_loop\.bat['""]?\s+$role\b") {
            return $p
        }
    }
    return $null
}

function Find-RoleByParentChain {
    param([uint32]$startPid)
    $cursor = $startPid
    $hops = 0
    while ($cursor -and $hops -lt 6) {
        $parent = Get-CimInstance Win32_Process -Filter "ProcessId=$cursor" -ErrorAction SilentlyContinue
        if (-not $parent) { return $null }
        if ($parent.CommandLine -and ($parent.CommandLine -like '*_worker_loop.bat*')) {
            if ($parent.CommandLine -match '_worker_loop\.bat[''"]?\s+([AB])') {
                return $matches[1].ToUpper()
            }
            return $null
        }
        $cursor = $parent.ParentProcessId
        $hops++
    }
    return $null
}

# ---------------------------------------------------------------------------
# Main check
# ---------------------------------------------------------------------------

$now = Get-Date
$workerProcs = Get-WorkerProcesses
$killCount = 0

foreach ($proc in $workerProcs) {
    $procAgeSec = [int]($now - $proc.CreationDate).TotalSeconds

    # Cold-start grace: skip everything younger than the grace window. Model
    # load (BiRefNet + AuraSR + FLUX bnb-q4) takes 3-5 min on first spawn,
    # during which the parent chain may flicker as singleton helpers swap.
    if ($procAgeSec -lt $MIN_PROCESS_AGE_SEC) {
        continue
    }

    $role = Find-RoleByParentChain -startPid $proc.ParentProcessId

    if (-not $role) {
        # Orphan: parent _worker_loop.bat is gone. This is the wedge case --
        # the BAT loop died but the python kept running, holding CUDA.
        Write-WatchdogLog "orphan_worker pid=$($proc.ProcessId) age_sec=$procAgeSec -- killing (no parent _worker_loop.bat in chain)"
        try {
            taskkill /F /PID $proc.ProcessId 2>&1 | Out-Null
            $killCount++
        } catch {
            Write-WatchdogLog "  taskkill_failed pid=$($proc.ProcessId): $_"
        }
        continue
    }

    $log = Get-LatestWorkerLog -role $role
    if (-not $log) {
        Write-WatchdogLog "worker_no_log role=$role pid=$($proc.ProcessId) age_sec=$procAgeSec -- log missing, leaving alone"
        continue
    }

    $idleSec = [int]($now - $log.LastWriteTime).TotalSeconds
    if ($idleSec -gt $STALE_THRESHOLD_SEC) {
        Write-WatchdogLog "stuck_worker role=$role pid=$($proc.ProcessId) age_sec=$procAgeSec idle=${idleSec}s threshold=${STALE_THRESHOLD_SEC}s log=$($log.Name) -- killing"
        try {
            taskkill /F /PID $proc.ProcessId 2>&1 | Out-Null
            $killCount++
        } catch {
            Write-WatchdogLog "  taskkill_failed pid=$($proc.ProcessId): $_"
        }
    }
}

# ---------------------------------------------------------------------------
# Supervisor presence check
# ---------------------------------------------------------------------------

$loopA = Get-WorkerLoopBat -role 'A'
$loopB = Get-WorkerLoopBat -role 'B'

$missing = @()
if (-not $loopA) { $missing += 'A' }
if (-not $loopB) { $missing += 'B' }

if ($missing.Count -gt 0) {
    Write-WatchdogLog ("supervisor_missing roles=" + ($missing -join ',') + " -- triggering JEHVisionSupervisor")
    try {
        schtasks /Run /TN JEHVisionSupervisor 2>&1 | Out-Null
        Write-WatchdogLog "supervisor_triggered"
    } catch {
        Write-WatchdogLog "supervisor_trigger_failed: $_"
    }
}

# Heartbeat line so we can see the watchdog is alive even when there's nothing to do.
$loopApid = if ($loopA) { $loopA.ProcessId } else { 'none' }
$loopBpid = if ($loopB) { $loopB.ProcessId } else { 'none' }
Write-WatchdogLog ("tick workers=" + $workerProcs.Count + " killed=$killCount loopA=$loopApid loopB=$loopBpid")

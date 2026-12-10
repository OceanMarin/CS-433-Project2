param(
    [Parameter(Mandatory)][string]$Session,
    [Parameter(Mandatory)][string]$Task,
    [Parameter(Mandatory)][string]$Dispatch,
    [Parameter(Mandatory)][string]$StateDirectory,
    [string]$Scratch = '/scratch/bche/cs433-s123-push-3cd6f2e-w50b'
)

$ErrorActionPreference = 'Stop'
$orcaCommand = (Get-Command orca -CommandType Application | Select-Object -First 1).Source
$sshCommand = (Get-Command ssh -CommandType Application | Select-Object -First 1).Source
$sentPath = Join-Path $StateDirectory 'sent.txt'
$sent = @{}
if (Test-Path -LiteralPath $sentPath) {
    Get-Content -LiteralPath $sentPath | ForEach-Object { $sent[$_] = $true }
}

function Send-Wake([string]$WakeEvent) {
    if ($sent.ContainsKey($WakeEvent)) { return }
    $message = "W50b detached Slurm watcher event: $WakeEvent. Resume task $Task / dispatch $Dispatch. Collect finished groups, diagnose failures, and send worker_done only after all requested arrays and the report are complete. If any groups remain, end this turn and let the detached watcher wake you again."
    $mailArgs = @('agent', 'send', '--environment', 'local', $Session, $message, '--json')
    & $orcaCommand @mailArgs
    if ($LASTEXITCODE -ne 0) { throw "Orca did not confirm the wake for $WakeEvent" }
    Add-Content -LiteralPath $sentPath -Value $WakeEvent
    $sent[$WakeEvent] = $true
}

# Accounting queries are read-only. The same completion may appear after reconnect.
$sshArgs = @('-o', 'BatchMode=yes', '-o', 'ConnectTimeout=25', '-o', 'ServerAliveInterval=30',
    '-o', 'ServerAliveCountMax=3', 'kuma', "bash '$Scratch/runner/watch.sh'")
do {
    & $sshCommand @sshArgs | ForEach-Object {
        $_
        if ($_ -match ' (FINISHED .+)$') { Send-Wake $Matches[1] }
        if ($_ -match ' (\d+_\d+) (FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|BOOT_FAIL|DEADLINE|PREEMPTED|REVOKED)\S* (\d+:\d+) ') {
            Send-Wake ('FAILURE {0} {1} {2}' -f $Matches[1], $Matches[2], $Matches[3])
        }
    }
    $watchExit = $LASTEXITCODE
    if ($watchExit -eq 255) { Start-Sleep -Seconds 30 }
} while ($watchExit -eq 255)

if ($watchExit -ne 0) { Send-Wake "WATCHER exited with status $watchExit" }
exit $watchExit

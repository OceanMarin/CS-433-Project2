$ErrorActionPreference = 'Stop'
$remote = '/scratch/bche/cs433-w36c-parent-boundary-1deecac'
ssh -o BatchMode=yes kuma "umask 077; mkdir -p '$remote/runner'"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$files = Get-ChildItem -LiteralPath $PSScriptRoot -File | Where-Object { $_.Extension -in '.py', '.sh' }
scp -o BatchMode=yes $files.FullName "kuma:$remote/runner/"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
scp -o BatchMode=yes "$PSScriptRoot/../setup.sh" "kuma:$remote/runner/w36-setup.sh"
exit $LASTEXITCODE

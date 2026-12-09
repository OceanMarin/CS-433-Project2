$ErrorActionPreference = 'Stop'
$remote = '/scratch/bche/cs433-train-infer-consistency-5c6511b'
ssh -o BatchMode=yes kuma "umask 077; mkdir -p '$remote/runner'"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$files = Get-ChildItem -LiteralPath $PSScriptRoot -File | Where-Object { $_.Extension -in '.py', '.sh', '.json' }
scp -o BatchMode=yes $files.FullName "kuma:$remote/runner/"
exit $LASTEXITCODE

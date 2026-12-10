$ErrorActionPreference = 'Stop'
$runner = '/scratch/bche/cs433-arith-trace-ctx5420e483/runner'
ssh kuma "bash $runner/stage-traces.sh"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
ssh -J kuma bche@jed.hpc.epfl.ch "bash $runner/submit-collect.sh"
exit $LASTEXITCODE

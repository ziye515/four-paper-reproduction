param(
    [string]$Distro = 'Ubuntu-22.04',
    [string]$ExperimentRoot = '/home/ziye/four-trace-reproduction/reproduction-v2',
    [string]$Python = '/home/ziye/diffgen-reproduction/env/bin/python'
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath $PSScriptRoot).Path -replace '^([a-zA-Z]):', '/mnt/$1'
$repo = $repo.Substring(0, 6).ToLowerInvariant() + $repo.Substring(6).Replace('\', '/')
$OutputEncoding = [Text.UTF8Encoding]::new($false)
$script = @'
set -euo pipefail
repo=$1
base=$2
python=$3
run="$base/ppgan-attribution-20261207"
prior="$base/ppgan-parallel-20261206"
test -x "$python"
test -f "$prior/inputs/wdev_0-first-16384MB.npz"
mkdir -p "$run/code/src"
cp "$repo"/{serve_ppgan_attribution.py,ppgan_attribution.html,summarize_ppgan_attribution.py} "$run/code/"
if ! tmux list-windows -t ppgan-attribution -F '#{window_name}' 2>/dev/null | grep -qx scheduler; then
    cp "$repo"/{run_ppgan_attribution.py,ppgan_attribution.py,run_ppgan_parallel.py} "$run/code/"
    cp "$repo"/src/*.py "$run/code/src/"
    printf -v command 'exec %q -u %q --root %q --prior %q --source %q >> %q 2>&1' +        "$python" "$run/code/run_ppgan_attribution.py" "$run" "$prior" "$run/code/src" "$run/scheduler.log"
    if tmux has-session -t ppgan-attribution 2>/dev/null; then
        tmux new-window -d -t ppgan-attribution -n scheduler "$command"
    else
        tmux new-session -d -s ppgan-attribution -n scheduler "$command"
    fi
fi
if ! tmux list-windows -t ppgan-attribution -F '#{window_name}' | grep -qx monitor; then
    printf -v command 'exec python3 %q %q --port 8777 >> %q 2>&1' +        "$run/code/serve_ppgan_attribution.py" "$run" "$run/monitor.log"
    tmux new-window -d -t ppgan-attribution -n monitor "$command"
fi
tmux list-windows -t ppgan-attribution
'@
$env:PPGAN_ATTRIBUTION_REPO = $repo
$env:PPGAN_ATTRIBUTION_ROOT = $ExperimentRoot
$env:PPGAN_ATTRIBUTION_PYTHON = $Python
$previousWslEnv = $env:WSLENV
try {
    $env:WSLENV = (@($previousWslEnv, 'PPGAN_ATTRIBUTION_REPO', 'PPGAN_ATTRIBUTION_ROOT',
        'PPGAN_ATTRIBUTION_PYTHON') | Where-Object { $_ }) -join ':'
    $script | wsl -d $Distro --cd / -- bash -c 'tr -d "\r" | bash -s -- "$PPGAN_ATTRIBUTION_REPO" "$PPGAN_ATTRIBUTION_ROOT" "$PPGAN_ATTRIBUTION_PYTHON"'
} finally {
    $env:WSLENV = $previousWslEnv
    Remove-Item Env:PPGAN_ATTRIBUTION_REPO,Env:PPGAN_ATTRIBUTION_ROOT,Env:PPGAN_ATTRIBUTION_PYTHON
}
if ($LASTEXITCODE -ne 0) { throw 'WSL 实验启动失败，检查终端输出和 scheduler.log。' }
Write-Output 'http://127.0.0.1:8777/'

$ErrorActionPreference = 'Stop'
$root = 'D:/Codex/llgan-cuda-20261207'
$project = Join-Path $PSScriptRoot 'src'
$source = Join-Path $root 'inputs/financial-period-sample/development-60000.csv.gz'
$raw = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../data/spc/Financial1.spc.bz2')).Path
$windowsPython = 'C:/Users/13656/AppData/Local/Programs/Python/Python311/python.exe'
$replayRoot = '\\wsl.localhost\LLGAN-Replay-22.04\var\lib\llgan\validation\full-length-btreplay'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
function Invoke-CheckedPython {
    param([string]$File, [string[]]$Options)
    & $windowsPython -Bu (Join-Path $project $File) @Options
    if ($LASTEXITCODE) { throw "$File failed with exit code $LASTEXITCODE" }
}
foreach ($seed in @(1729,2191,3727)) {
    $key = "Financial1-period-mix-confirm-$seed"
    $base = "$root/training/$key"
    $deadline = (Get-Date).AddHours(12)
    while (!(Test-Path -LiteralPath "$root/scores/$key.json")) {
        if ((Get-Date) -ge $deadline) { throw "Training result missing for $key after 12 hours" }
        $status = Get-Content -LiteralPath "$root/status.json" -Raw | ConvertFrom-Json
        $row = $status.cases | Where-Object id -eq $key
        if ($row.state -in 'failed','missing-input') { throw "$key failed during training: $($row.error)" }
        Start-Sleep -Seconds 15
    }
    $out = "$root/financial-seed-confirmation/$seed"
    $hot = "$out/hot"
    $mix = "$out/mix"
    $joint = "$out/mix-hot"
    if (!(Test-Path -LiteralPath "$hot/result.json")) {
        Invoke-CheckedPython 'accurate_calibrate.py' @('--input',$source,'--run',$base,'--hot-offsets-only','2','--output',$hot)
    }
    if (!(Test-Path -LiteralPath "$mix/result.json")) {
        Invoke-CheckedPython 'accurate_calibrate.py' @('--input',$source,'--run',$base,'--volume-mix','--calibration-block-records','60000','--output',$mix)
    }
    if (!(Test-Path -LiteralPath "$joint/result.json")) {
        Invoke-CheckedPython 'accurate_calibrate.py' @('--input',$source,'--run',$mix,'--hot-offsets-only','2','--output',$joint)
    }
    foreach ($name in @('hot','mix-hot')) {
        if (!(Test-Path -LiteralPath "$out/$name-suffix-mmd.json")) {
            Invoke-CheckedPython 'accurate_evaluate.py' @('--input',$raw,'--run',"$out/$name",'--arrival-intervals','--common-fields','timestamp','opcode','offset','size','--reference-start-record','600000','--reference-records','1000000','--output',"$out/$name-suffix-mmd.json")
        }
    }
    foreach ($scope in @('full','suffix')) {
        $name = "$key-$scope"
        if (Test-Path -LiteralPath "$replayRoot/$name/result.json") { continue }
        $baseLinux = "/mnt/d/Codex/llgan-cuda-20261207/financial-seed-confirmation/$seed"
        $replayArgs = @('--input', '/mnt/f/trace模拟/data/spc/Financial1.spc.bz2',
            '--run', "$baseLinux/hot", '--compare-run', "mix-hot=$baseLinux/mix-hot",
            '--output', "/var/lib/llgan/validation/full-length-btreplay/$name",
            '--file-mib','1024','--repetitions','4','--timeout','180','--real-control',
            '--drop-empty-real','--instrumented','--executable','/opt/llgan/src/btreplay')
        if ($scope -eq 'suffix') {
            $replayArgs += @('--records','400000','--real-start-record','600000','--generated-start-record','600000')
        } else {
            $replayArgs += @('--records','1000000')
        }
        wsl.exe -d LLGAN-Replay-22.04 --cd / -- /usr/bin/python3 -Bu /opt/llgan/src/accurate_btreplay.py @replayArgs
        if ($LASTEXITCODE -or !(Test-Path -LiteralPath "$replayRoot/$name/result.json")) {
            throw "Replay report unavailable for $name"
        }
    }
}
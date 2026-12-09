#!/usr/bin/env bash
set -euo pipefail

run=${1:?Pass the experiment directory as seen by the replay guest}
input=${2:?Pass the WebSearch1 source trace}
out=${3:?Pass the device-replay output directory}
engine=/opt/llgan/src

for scope in suffix full; do
    target="$out/WebSearch1-short-jumps-$scope"
    if [[ -f "$target/result.json" ]]; then
        continue
    fi
    range=(--records 1000000)
    if [[ "$scope" == suffix ]]; then
        range=(--records 400000 --real-start-record 600000 --generated-start-record 600000)
    fi
    python3 -Bu "$engine/accurate_btreplay.py" --input "$input" --run "$run/rotated" \
        --compare-run "short-jumps=$run/rotated-short-jumps" --output "$target" \
        --file-mib 1024 --repetitions 4 --timeout 180 --real-control --drop-empty-real \
        --instrumented --executable "$engine/btreplay" "${range[@]}"
done

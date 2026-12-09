#!/usr/bin/env bash
set -euo pipefail

run=${1:?Pass the experiment directory as seen by the replay guest}
input=${2:?Pass the original K5 volume-zero source}
out=${3:?Pass the device-replay output directory}
engine=/opt/llgan/src

for scope in suffix full; do
    target="$out/K5Cloud-v0-phase-sector-$scope"
    if [[ -f "$target/result.json" ]]; then
        continue
    fi
    range=(--records 800000)
    if [[ "$scope" == suffix ]]; then
        range=(--records 200000 --real-start-record 600000 --generated-start-record 600000)
    fi
    python3 -Bu "$engine/accurate_btreplay.py" --input "$input" --run "$run/log-iat" \
        --compare-run "phase-sector=$run/calibrated/phase-sector" --output "$target" \
        --file-mib 1024 --repetitions 4 --timeout 180 --real-control --drop-empty-real \
        --instrumented --executable "$engine/btreplay" "${range[@]}"
done

target="$out/K5Cloud-v0-phase-address-only-suffix"
if [[ ! -f "$target/result.json" ]]; then
    python3 -Bu "$engine/accurate_btreplay.py" --input "$input" --run "$run/calibrated/phase" \
        --compare-run "phase-sector=$run/calibrated/phase-sector" --output "$target" \
        --file-mib 1024 --repetitions 8 --timeout 180 --real-control --drop-empty-real \
        --instrumented --executable "$engine/btreplay" --records 200000 \
        --real-start-record 600000 --generated-start-record 600000
fi

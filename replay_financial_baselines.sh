#!/usr/bin/env bash
set -euo pipefail

training=${1:?Pass the training artifact directory as seen by the replay guest}
input=${2:?Pass the Financial1 source trace}
out=${3:?Pass the device-replay output directory}
engine=/opt/llgan/src

for model in LLGAN OGAN LCGAN; do
    key="Financial1-$model"
    target="$out/$key"
    if [[ -f "$target/result.json" ]]; then
        continue
    fi
    python3 -Bu "$engine/accurate_btreplay.py" --input "$input" --run "$training/$key" \
        --output "$target" --records 1000000 --file-mib 1024 --repetitions 6 --timeout 180 \
        --real-control --drop-empty-real --instrumented --executable "$engine/btreplay"
done

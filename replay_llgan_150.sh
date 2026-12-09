#!/usr/bin/env bash
# Run in the replay WSL guest; one private loop at a time under the existing shared lock.
set -eu
project=${1:?project directory}
models=${2:?training root}
study=${3:?audit output directory}
evidence=${4:?new replay output directory on ext4}
budget=${5:-85}
mode=${6:-existing}
if ! [[ "$budget" =~ ^[0-9]+$ ]] || (( budget < 1 || budget > 150 )); then exit 2; fi
case "$mode" in existing|cpu100|kernel) ;; *) exit 2 ;; esac
mkdir "$evidence"
deadline=$((SECONDS + 60 * budget))
for dataset in Financial1 K5Cloud-v0 Systor-LUN0 WebSearch1; do
    case "$dataset" in
        Financial1) input="$project/../data/spc/Financial1.spc.bz2"; n=1000000 ;;
        K5Cloud-v0) input="$project/data/k5cloud-part001-volume0-full.csv.gz"; n=800000 ;;
        Systor-LUN0) input="$project/data/systor-official-single-file.csv.gz"; n=1000000 ;;
        WebSearch1) input="$project/../data/spc/WebSearch1.spc.bz2"; n=1000000 ;;
    esac
    # result.json is written only after the NPZ completes.
    run="$models/training/$dataset-paper-confirm-s1729"
    comparison=conditional
    result=replay.json
    repetitions=4
    if [[ "$mode" == cpu100 ]]; then
        run="$study/$dataset/cpu100"
        comparison=cpu100-smoothed
        result=candidate-replay.json
    fi
    extra=(--compare-run "$comparison=$study/$dataset/$comparison")
    ready="$study/$dataset/$comparison/result.json"
    if [[ "$mode" == kernel ]]; then
        run="$study/$dataset/cpu100-kernel"
        extra=()
        result=kernel-replay.json
        ready="$run/result.json"
        repetitions=3
    fi
    until [[ -f "$ready" ]]; do
        (( SECONDS < deadline - 30 )) || exit 124
        sleep 3
    done
    remaining=$((deadline - SECONDS - 25))
    (( remaining > 30 )) || exit 124
    printf '%s %s begin\n' "$(date -Is)" "$dataset"
    timeout --signal=INT --kill-after=20s "${remaining}s" python3 -Bu "$project/src/accurate_btreplay.py" \
        --executable /opt/llgan/src/btreplay --input "$input" \
        --run "$run" "${extra[@]}" \
        --real-control --instrumented --drop-empty-real --file-mib 1024 --repetitions "$repetitions" \
        --timeout 180 --records "$n" --output "$evidence/$dataset" > "$evidence/$dataset.log" 2>&1 || exit $?
    cp "$evidence/$dataset/result.json" "$study/$dataset/$result"
    printf '%s %s completed\n' "$(date -Is)" "$dataset"
done

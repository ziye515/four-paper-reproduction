# Reproduce from released weights

Use Bash on Ubuntu or WSL2. The [release](https://github.com/ziye515/four-paper-reproduction/releases/tag/weights-v1) contains four independently downloadable archives. Each contains final inference weights and the metadata needed to load them. See the [input guide](DATA_SOURCES.md) for source access and the [experiment report](四篇论文复现说明.md) for the historical measurements.

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
REPO="$PWD"
RUN="$HOME/four-paper-rerun"
W="$RUN/weights"
mkdir -p "$W" ../data/msr ../data/spc
```

Run the following with the method names you need. Set a fresh absolute `RUN` path for each rerun. The downloader verifies each archive using [WEIGHTS_MANIFEST.json](WEIGHTS_MANIFEST.json).

```bash
for method in llgan ppgan tracediff diffgen; do
  asset="$method-weights.tar.gz"
  curl -fL -C - --retry 3 "https://github.com/ziye515/four-paper-reproduction/releases/download/weights-v1/$asset" -o "$W/$asset" || break
  hash=$(python -c 'import json,sys; print(json.load(open("WEIGHTS_MANIFEST.json"))[sys.argv[1]]["sha256"])' "$asset")
  (cd "$W" && printf '%s  %s\n' "$hash" "$asset" | sha256sum -c - && tar -xzf "$asset") || break
done
```

## LLGAN

Follow [the input steps](REPRODUCTION.md#2-obtain-and-verify-inputs) for SPC, K5Cloud and Systor. For K5Cloud, extract the full member with `python src/prepare_k5cloud.py "$archive" data/k5cloud-part001-volume0-full.csv.gz --records 0` using the authorized part 001 archive. For Systor, run `python src/fetch_systor.py data/systor-official-single-file.csv.gz --min-rows 1000000 --max-mib 32`.

```bash
for case in Financial1 WebSearch1 K5Cloud-v0 Systor-LUN0; do
  case "$case" in
    Financial1|WebSearch1) input="../data/spc/$case.spc.bz2" ;;
    K5Cloud-v0) input="data/k5cloud-part001-volume0-full.csv.gz" ;;
    Systor-LUN0) input="data/systor-official-single-file.csv.gz" ;;
  esac
  for seed in 1729 2191 3727; do
    python llgan_sample_checkpoint.py "$W/llgan/$case/$seed" "$input" "$RUN/llgan/$case/$seed"
  done
done
```

Each run rebuilds and verifies the training prefix, samples the saved generator on CPU and applies the conditional decoder. It writes `trace.npz` and `result.json`. The default command starts a fresh draw from the same weights. For the archived draw, install `torch==2.13.0` from the PyTorch CPU index on Windows and append `--replay-original`. The loader reconstructs the RNG position by advancing the training loop's random draws without optimizing the model. All 12 archived trajectories matched request for request on the original Windows CPU environment. Run system replay separately on Linux. The exact IOPS are hardware- and backend-dependent.

For example, from the repository root in PowerShell with the Windows CPU environment active:

```powershell
python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python llgan_sample_checkpoint.py "$env:USERPROFILE/four-paper-rerun/weights/llgan/Financial1/1729" ../data/spc/Financial1.spc.bz2 "$env:USERPROFILE/four-paper-rerun/llgan-original/Financial1/1729" --replay-original
```

Score the decoded trace on the same held-out split and cache protocol as the confirmation run:

```bash
python llgan_study_metrics.py confirmation --case Financial1 \
  --run "$RUN/llgan/Financial1/1729" --out "$RUN/llgan/financial-score.json"
```

For the timed replay, extract the [blktrace 1.2.0 source](https://archive.ubuntu.com/ubuntu/pool/universe/b/blktrace/blktrace_1.2.0.orig.tar.bz2) and install GCC and `libaio-dev`. Build the timing binary with `python src/instrument_btreplay.py "$source_tree" "$RUN/btreplay" --reclaim-shutdown-fix --completion-histogram`. Run each workload on a Linux host with loop-device access using its seed-1729 trace. Pass `--records 800000` for K5Cloud and `1000000` for the other three workloads. For example:

```bash
sudo "$REPO/.venv/bin/python" src/accurate_btreplay.py \
  --input ../data/spc/Financial1.spc.bz2 --run "$RUN/llgan/Financial1/1729" \
  --executable "$RUN/btreplay/btreplay" --instrumented --file-mib 1024 --records 1000000 \
  --real-control --drop-empty-real --timeout 180 --repetitions 3 --output "$RUN/llgan/replay-financial"
```

The replay uses an isolated temporary backing file. System-level timings and IOPS depend on the host and storage backend.

## PPGAN

Prepare the four MSR volumes using [the input steps](REPRODUCTION.md#msr). Prepare both Tencent CBS substitute volumes with the archived LCS v2 metadata:

```bash
for v in 10029 10039; do
  python src/prepare_tencent_lcs.py data/tencent-lcs.provenance.json "$v" "$RUN/tencent"
done
for v in hm_0 usr_0 proj_0 wdev_0 10029 10039; do
  case "$v" in
    10029|10039) input="$RUN/tencent/tencent-$v.npz" ;;
    *) input="../data/msr/$v.csv.gz" ;;
  esac
  python src/ppgan_sample_checkpoint.py "$W/ppgan/$v" "$RUN/ppgan/$v" \
    --input "$input" --workload "$v" --replay-original
  python src/ppgan_calibrate.py --input "$input" --run "$RUN/ppgan/$v" --output "$RUN/ppgan-calibrated/$v"
done
```

The sample loader verifies the input grid hash. `--replay-original` restores CUDA and NumPy sampling states. The CPU sampler uses a fresh seed when that flag is omitted. Recompute grid metrics with `python src/ppgan_evaluate.py "$RUN/ppgan-calibrated" "$RUN/ppgan-grid-metrics.json"`. For the main 64 GiB MQSim runs, [build MQSim](REPRODUCTION.md#4-ppgan), then use `--samples 2 --max-events 100000 --address-profile train-bursts --capacity-gib 64 --initial-occupancy 80 --seed 20261204` with the calibrated run for each volume. For example, after setting `MQSIM` to the built simulator directory, replay `hm_0` as follows.

```bash
python src/ppgan_mqsim.py --input ../data/msr/hm_0.csv.gz --run "$RUN/ppgan-calibrated/hm_0" \
  --mqsim "$MQSIM" --output "$RUN/ppgan-replay/hm_0" --samples 2 --max-events 100000 \
  --address-profile train-bursts --capacity-gib 64 --initial-occupancy 80 --seed 20261204
```

## TraceDiff

Prepare the three MSR volumes using [the input steps](REPRODUCTION.md#msr). The vendored TraceDiff source already has the inference patch applied.

```bash
for v in hm_0 src1_2 prxy_0; do
  data="$RUN/tracediff/$v/data"
  gen="$RUN/tracediff/$v/generate"
  python src/prepare_tracediff.py --input "../data/msr/$v.csv.gz" \
    --upstream "$REPO/external/TraceDiff" --output "$data"
  (cd external/TraceDiff && python -m Trace.DiffusionModels.generate_structured_diffusion \
    --resume "$W/tracediff/$v/final_model.pth" --data_root "$data" --test_idx val_idx.txt \
    --save_dir "$gen" --context_len 1500 --gen_length 1000 --sampler ddim --sample_steps 50 \
    --use_all_test_cases 0 --case_select_mode random --num_test_cases 6 --skip_plots 1 --random_seed 3407)
  python src/tracediff_sequential_address.py "$data" "$gen" "$RUN/tracediff/$v/scored"
done
```

Read `scored/paper-metrics-seconds-sectors.json` for each volume. The archive contains the 220-epoch, 3,072-windows-per-epoch models and historical input fingerprints.

## DiffGen

```bash
cd "$REPO/diffgen_upstream"
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
python scripts/prepare_data.py baleen
python scripts/prepare_data.py rocksdb
# After obtaining the authorized Systor download script:
python scripts/fetch_systor.py --download-script "$SYSTOR_DOWNLOAD_SCRIPT"
python scripts/prepare_data.py systor --source data/raw/systor-first10000.csv
for dataset in baleen rocksdb systor; do
  for method in DiffGen Transformer LSTM RNN; do
    for field in ID Size Timestamp; do
      python -m diffgen.experiment field --dataset "$dataset" --method "$method" --field "$field" --weights "$W/diffgen"
    done
  done
done
python -m diffgen.experiment collect
```

Each neural field loads its final saved state. The DiffGen classifier restores its saved random forest. Statistical and categorical routes are fitted from the supplied source field. Results go to `results/main/` and `results/fidelity.csv`. Follow [the DiffGen baseline and cache guide](diffgen_upstream/README.md) to check the full 63-field table and the 720-case cache grid. The two native-unit checkpoint sets in the archive are for those dataset variants, not the main `data/processed` files.

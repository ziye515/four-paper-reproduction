# Reproduction guide

This guide documents the saved experiment settings, inputs, execution commands, and result locations. Start from the repository root unless a command changes directories.

## 1. Validated environment

The consolidated runs were performed on Ubuntu 22.04 in WSL2 with Python 3.10.21, PyTorch 2.9.1+cu128, NVIDIA driver 592.19, and an RTX 5060 Laptop GPU with 8,151 MiB reported VRAM. The package versions are recorded in [`environment.txt`](environment.txt). Other GPUs and CPU execution may require different memory budgets and have not all been checked against the reported runs.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD:$PWD/diffgen_upstream/src"
```

Several historical configs resolve inputs from a sibling directory. Prepare it before running those configs.

```bash
mkdir -p ../data/msr ../data/spc ../data/systor
```

## 2. Obtain and verify inputs

The repository contains source manifests and small licenses/provenance records. It excludes raw trace archives. Download sources from their providers and keep the original source file alongside the generated provenance record.

### MSR

The helper selects the requested volume from the Microsoft Research trace archive and writes a gzip file plus provenance JSON.

```bash
for volume in hm_0 src1_2 prxy_0 usr_0 proj_0 wdev_0; do
  python src/fetch_msr_volume.py "$volume" "../data/msr/$volume.csv.gz"
done
```

The downloaded archive URL is set in `src/fetch_msr_volume.py`. The selected volume, member checksum, and compressed output checksum are written to the sidecar JSON. Recheck those hashes when moving the data to another machine.

### SPC workloads

LLGAN uses the full compressed SPC input path in its configuration. Obtain the original SPC files from the UMass trace archive, then place `Financial1.spc.bz2` and `WebSearch1.spc.bz2` under `../data/spc/`.

```bash
curl -L 'https://skulddata.cs.umass.edu/traces/storage/Financial1.spc.bz2' \
  -o ../data/spc/Financial1.spc.bz2
curl -L 'https://skulddata.cs.umass.edu/traces/storage/WebSearch1.spc.bz2' \
  -o ../data/spc/WebSearch1.spc.bz2
```

### Systor

The Systor tar archive is available through the source URL in `src/fetch_systor.py`. That helper chooses the first LUN0 member with at least 60,000 rows. The full-length LLGAN experiment used the separate official single-file input recorded in `data/source-data.provenance.json`. Preserve the archive member name and SHA-256 when obtaining that input.

### K5Cloud

K5Cloud is distributed through SNIA/IOTTA access controls. Read `data/K5CLOUD-LICENSE.txt`, obtain access and any required license script from the data provider, then pass the license script to `src/fetch_k5cloud.py`. The archive parser in `src/prepare_k5cloud.py` records the selected volume member, input size, and hash. This repository contains no K5Cloud raw archive.

### Tencent substitute workloads

The archived PPGAN campaign includes Tencent CBS substitute workloads 10029 and 10039. They are not the paper's original TC1/TC2 volumes. The release preserves their measured metrics and summarizes source hashes, row counts, and transformations in `evidence/reproduction-audit-current.json` and `evidence/ppgan-tencent-source.json`. It does not include the per-volume probe JSON or full source-to-input conversion record needed to reconstruct those exact inputs. Consequently, the Tencent measurements are auditable as archived results, but this release does not provide an end-to-end rerun command for those two workloads.

`src/prepare_tencent_lcs.py` is a separate LCS v2 parser that requires a per-volume probe JSON. No matching probe is included in this release, and it must not be treated as the preparation command for the archived CBS substitute runs.

## 3. LLGAN

The main confirmation config is `configs/llgan_stochastic_rank.json`. It trains three workloads. K5Cloud and other focused experiments have separate configs under `configs/llgan_*.json`.

```bash
RUN="$HOME/runs/llgan-confirmation"
python run_matrix.py configs/llgan_stochastic_rank.json "$RUN"
```

`run_matrix.py` creates the run directory, copies the configuration, saves each command and source checksum, and writes per-case logs and status JSON. Use a fresh output path for every new run.

The final four-workload confirmation used three seeds, generation lengths of 999,977 or 1,000,000 requests, and three full-length replay rounds. The saved replay progress records contain per-round commands, AIO completion times, wall time, IOPS, and device counter deltas.

System replay requires Linux `btreplay`, a dedicated loop-file or comparable backend, and a compatible block-device setup. `src/instrument_btreplay.py` applies the timing instrumentation to an upstream btreplay checkout. The WSL2 NVMe loop backend and the temporary 1 GiB replay file were part of the original measured setup. Inspect the per-run replay commands and output paths before replaying a large trace.

Recompute model metrics from an existing output with `src/accurate_evaluate.py`. Run `src/accurate_btreplay.py --help` to inspect backend, iteration, and replay options. The final campaign summary and the individual run records are in `evidence/llgan-final-campaign/`.

## 4. PPGAN

The main four-volume training matrix uses BF16, the sparse head, batch size 4, 192 updates per level, 64 fade updates, and 16 output samples. Exact settings are in `configs/ppgan_sparse.json`.

```bash
RUN="$HOME/runs/ppgan-main"
python run_matrix.py configs/ppgan_sparse.json "$RUN" --keep-going
python src/ppgan_evaluate.py "$RUN" "$RUN/evaluation.json" --cdf-figure "$RUN/write-cdf.png"
```

Calibrate a trained result using training-day quantiles.

```bash
python src/ppgan_calibrate.py \
  --input ../data/msr/hm_0.csv.gz \
  --run "$RUN/hm_0" \
  --output "$RUN/calibrated/hm_0"
```

The MQSim experiment used CMU-SAFARI/MQSim commit `51f0f2d3fed92d88ef4a0fa61a38024b07bf9d16`. Apply the instrumentation and build it before simulation.

```bash
git clone https://github.com/CMU-SAFARI/MQSim.git "$RUN/deps/MQSim"
git -C "$RUN/deps/MQSim" checkout 51f0f2d3fed92d88ef4a0fa61a38024b07bf9d16
python src/instrument_mqsim.py "$RUN/deps/MQSim"
make -C "$RUN/deps/MQSim" -j2

python src/ppgan_mqsim.py \
  --input ../data/msr/hm_0.csv.gz \
  --run "$RUN/calibrated/hm_0" \
  --mqsim "$RUN/deps/MQSim" \
  --output "$RUN/mqsim/hm_0" \
  --capacity-gib 64 \
  --initial-occupancy 80 \
  --minimum-completion-fraction 0.999
```

This command replays the generated sample and a paired real workload. Results contain request completion counts, write-page hit counts, and latency percentiles. The archive includes the per-window result JSON files in `evidence/ppgan-mqsim/`.

## 5. TraceDiff

TraceDiff is pinned to upstream commit `809ca24c6bb203f8b53663cc8d479613277fc7b3`. The repository contains a source snapshot in `external/TraceDiff`. Move that snapshot if you want to preserve it before creating a Git checkout at the runner's expected path.

```bash
mv external/TraceDiff external/TraceDiff-source-snapshot
git clone https://github.com/Auguuust/TraceDiff.git external/TraceDiff
git -C external/TraceDiff checkout 809ca24c6bb203f8b53663cc8d479613277fc7b3
git -C external/TraceDiff apply "$PWD/configs/tracediff-author.patch"
```

Prepare the three MSR traces with the saved split and normalization protocol.

```bash
DATA="$HOME/runs/tracediff-data"
BASE="$HOME/runs/tracediff-author-longer"
for volume in hm_0 src1_2 prxy_0; do
  python src/prepare_tracediff.py \
    --input "../data/msr/$volume.csv.gz" \
    --upstream "$PWD/external/TraceDiff" \
    --output "$DATA/$volume/data"
done
```

Run the author implementation, then the progressive schedule and 220-epoch continuation.

```bash
python run_tracediff.py "$DATA" --config configs/tracediff_author_longer.json
python run_tracediff_progressive.py "$DATA" "$BASE"
python run_tracediff_retraining.py \
  "$BASE" "$DATA" "$HOME/runs/tracediff-retraining" \
  --workload hm_0 --workload src1_2 --workload prxy_0
```

Each generated rollout can be rescored independently with `src/tracediff_evaluate.py`. The saved run configuration uses 1,500 context events, 1,000 generated events, 50-step DDIM, six validation cases, and seed 3407. The main result table is in `四篇论文复现说明.md`, with archived rollout CSVs, metric JSON, and logs under `evidence/tracediff-author-r2/`.

## 6. DiffGen

The repository includes a copy of the DiffGen source modules and its run scripts under `diffgen_upstream/`. It also records the exact commits of the required third-party projects in `diffgen_upstream/evidence/third-party-commits.json`. Clone each dependency at its recorded commit before running the upstream campaign.

```bash
cd diffgen_upstream
python3 -m venv env
source env/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Download the official 10,000-record Baleen and RocksDB prefixes with the project's data stage. Obtain the Systor source from its provider and convert it with `scripts/prepare_data.py`. Then run the data and main phases using the exact `configs/paper.json` settings.

```bash
python3 scripts/launch.py data --datasets baleen rocksdb
python3 scripts/prepare_data.py systor --source data/raw/systor-first10000.csv
python3 scripts/launch.py main --datasets baleen rocksdb systor
```

The current comparison tables and their denominators are included in `../evidence/DiffGen/results/scale-adapted/`. Recompute the comparison count from the repository root.

```bash
cd ..
python src/diffgen_comparison_audit.py \
  evidence/DiffGen/results/scale-adapted \
  "$HOME/runs/diffgen-comparison-audit.json"
```

The local scale-adapted metrics use the documented input mappings and reference-normalized comparisons. The archived source records unavailable or incompatible cells explicitly. Systor and RocksDB native-unit probes are separate run records in `evidence/DiffGen/`.

## 7. Result files and rerun checks

Every archived evidence file is listed in `PUBLICATION_MANIFEST.json`, with its path, byte count, and SHA-256. The evidence tree includes the archived run results from the compact December 4, 2026 release, additional December 7 PPGAN diagnostics, and the final December 7 LLGAN campaign. Generated trace CSVs are retained when present in those archives.

Check one file's hash with:

```bash
sha256sum path/to/result.json
```

The original trace archives, all training checkpoints, and intermediate GPU tensor caches are excluded. Re-running the experiments requires obtaining the source inputs and regenerating model weights on the target system.

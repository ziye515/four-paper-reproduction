# Storage I/O Trace Reproduction

Code, run configurations, evaluation records, generated traces, and reproduction notes for four storage I/O workload-generation papers. Read the Chinese guide in [README.zh-CN.md](README.zh-CN.md) or the run guide in [REPRODUCTION.md](REPRODUCTION.md).

## Papers covered

| Method | Paper | Main reproduction datasets |
|---|---|---|
| PPGAN | Lu Pang and Krishna Kant, “Synthetic Data Generation for Storage Trace Augmentation,” ACM Transactions on Storage, DOI [10.1145/3767317](https://doi.org/10.1145/3767317). | MSR `usr_0`, `proj_0`, `hm_0`, `wdev_0`, plus Tencent CBS substitute workloads 10029 and 10039, which are not the paper's original volumes |
| LLGAN | Heyu Zhang et al., “Accurate Generation of I/O Workloads Using Generative Adversarial Networks,” IEEE NAS 2024, DOI [10.1109/NAS63802.2024.10781347](https://doi.org/10.1109/NAS63802.2024.10781347). | Financial1, K5Cloud, Systor, WebSearch1 |
| TraceDiff | Tianren Zhou et al., “TraceDiff: Autoregressive Latent Diffusion for High-Fidelity Storage I/O Trace Synthesis,” IEEE NVMSA 2026. | MSR `hm_0`, `src1_2`, `prxy_0` |
| DiffGen | Jian Liu et al., “DiffGen: Optimizing I/O Trace Generation with Differentiated Modeling Techniques,” ICA3PP 2025, DOI [10.1007/978-981-95-8414-7_25](https://doi.org/10.1007/978-981-95-8414-7_25). | Baleen, RocksDB, Systor |

TraceDiff upstream source and citation details are preserved in [`external/TraceDiff`](external/TraceDiff). Its author-reported code is MIT licensed. DiffGen upstream dependency commits are listed in [`diffgen_upstream/evidence/third-party-commits.json`](diffgen_upstream/evidence/third-party-commits.json).

## Results from our runs

These are local reproduction measurements. Each row links to the result summaries and the full run records included in this repository.

| Paper | Result snapshot |
|---|---|
| LLGAN | Full-length replay IOPS relative errors were 84.06% for Financial1, 30.38% for K5Cloud volume 0, 57.03% for Systor LUN0, and 3.94% for WebSearch1. Each workload used three replay rounds. See [`四篇论文复现说明.md`](四篇论文复现说明.md) and [`evidence/llgan-final-campaign`](evidence/llgan-final-campaign). |
| PPGAN | Across four MSR volumes, the calibrated generated write-fraction absolute error averaged 4.78 percentage points and positive-write-count CDF KS averaged 0.0430. Across six workloads and two windows each, generated write-page hit rate averaged 29.92%. See the PPGAN section in the reproduction report and [`evidence/ppgan-mqsim`](evidence/ppgan-mqsim). |
| TraceDiff | The common 220-epoch continuation scored 12 of 24 paper-defined metric checks on the fixed validation segments. Mean read/write accuracy was 73.84%, and request-size accuracy was 49.61%. See the TraceDiff section and [`evidence/tracediff-author-r2`](evidence/tracediff-author-r2). |
| DiffGen | In the scale-adapted comparison, fidelity results were 122 wins, 1 tie, and 89 losses across 212 valid comparisons. Baleen cache results were 150 wins and 138 losses across 288 valid comparisons. See [`evidence/DiffGen`](evidence/DiffGen). |

The full result inventory includes JSON metrics, CSV result tables and generated traces, logs, evaluation plots, and run summaries. [`PUBLICATION_MANIFEST.json`](PUBLICATION_MANIFEST.json) records byte sizes and SHA-256 checksums. The archive excludes raw source traces and model checkpoints. Tencent CBS volumes 10029 and 10039 are substitute workloads. The published files do not include a complete probe and field-by-field conversion record for rebuilding those Tencent inputs, so their archived measurements cannot currently be reproduced from raw source data using this repository alone. See [`DATA_SOURCES.md`](DATA_SOURCES.md) for input requirements and per-dataset limitations.

## Reproduce

The validated environment was Ubuntu 22.04 under WSL2, Python 3.10.21, PyTorch 2.9.1+cu128, and an RTX 5060 Laptop GPU with 8 GiB VRAM. CPU execution is available for some stages but has not been validated against every saved run.

```bash
git clone https://github.com/ziye515/four-paper-reproduction.git
cd four-paper-reproduction
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

For scripts that use the historical sibling data paths, create `../data` with `msr/`, `spc/`, and `systor/` subfolders. The `src/fetch_*.py` scripts download supported inputs and write provenance JSON. K5Cloud access requires the dataset provider’s license/access process. Source URLs, file names, checksums, and known selection rules are documented in [`DATA_SOURCES.md`](DATA_SOURCES.md) and `data/*.provenance.json`.

### LLGAN

```bash
python run_matrix.py configs/llgan_stochastic_rank.json "$HOME/runs/llgan-confirmation"
```

The configuration trains and scores Financial1, WebSearch1, and Systor. K5Cloud is configured separately in `configs/llgan_k5_official.json`. System replay also requires a Linux `btreplay` build, a configured block-device backend, and the permissions described in [`REPRODUCTION.md`](REPRODUCTION.md).

### PPGAN

```bash
python run_matrix.py configs/ppgan_sparse.json "$HOME/runs/ppgan" --keep-going
```

Calibrate the generated grids using `src/ppgan_calibrate.py`, then run `src/ppgan_mqsim.py` against the pinned and patched MQSim build. The commands and the tested simulator settings are in [`REPRODUCTION.md`](REPRODUCTION.md).

### TraceDiff

```bash
git clone https://github.com/Auguuust/TraceDiff.git external/TraceDiff
git -C external/TraceDiff checkout 809ca24c6bb203f8b53663cc8d479613277fc7b3
git -C external/TraceDiff apply configs/tracediff-author.patch
```

Prepare the three MSR traces with `src/prepare_tracediff.py`, run the base training with `run_tracediff.py`, and continue training with `run_tracediff_progressive.py` and `run_tracediff_retraining.py`. The full command sequence is in [`REPRODUCTION.md`](REPRODUCTION.md).

### DiffGen

The repository includes the reproduction wrapper code, upstream DiffGen source modules, pinned dependency commits, and saved evaluation outputs. Follow the staged workflow in [`REPRODUCTION.md`](REPRODUCTION.md) to prepare the public dataset prefixes, run the upstream methods, and regenerate the comparison tables.

## Repository map

- `src/` contains preparation, training, scoring, and replay scripts.
- `configs/` contains experiment settings and upstream patches.
- `evidence/` contains archived run results and generated outputs.
- `diffgen_upstream/` contains the archived DiffGen source and run scripts.
- `diffgen_original_reproduction/` contains the earlier standalone reimplementation and its result summaries.
- `四篇论文复现说明.md` and `REPRODUCTION.md` describe the measured setup and commands.

## License and data use

Original project code and documentation are licensed under MIT. Third-party source files retain their own license notices. Datasets remain subject to their original provider terms. The repository does not redistribute the original licensed trace archives.

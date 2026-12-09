# TraceDiff

Reference implementation for [TraceDiff: Autoregressive Latent Diffusion for High-Fidelity Storage I/O Trace Synthesis](https://scholar.google.com/citations?view_op=view_citation&hl=en&user=XsQ7SycAAAAJ&citation_for_view=XsQ7SycAAAAJ:eQOLeE2rZwMC), presented at [IEEE NVMSA 2026](https://nvmsa2026.github.io/). TraceDiff uses a causal Transformer to encode recent I/O events and a conditional diffusion Transformer to generate the next event in latent space. Autoregressive rollout repeats this process to synthesize a trace.

## Installation

Use Python 3.8–3.11 in a virtual environment. The scripts use CUDA when available and otherwise run on CPU.

```bash
python -m pip install -r requirements.txt
```

## Prepare a trace

All commands below run from the repository root. Use a local, headerless CSV with five columns in this order: timestamp, operation, start address, request size, and end address. Keep rows in timestamp order and use consistent timestamp, address, and size units. Operation is `R`/`0` for reads and `W`/`1` for writes. The preprocessor writes segment files, split indexes, and normalization statistics under `data/prepared`. Supply enough full segments to populate all three splits.

```bash
python scripts/prepare_trace.py \
  --input "$PWD/data/raw.csv" \
  --output_dir "$PWD/data/prepared/segments" \
  --segment_size 2500
```

## Train

```bash
python -m Trace.DiffusionModels.train_structured_diffusion \
  --data_root "$PWD/data/prepared" \
  --save_dir "$PWD/runs/train" \
  --segment_size 2500 \
  --context_len 1500
```

Training saves the checkpoint with the lowest validation loss as `runs/train/best_model.pth`. Use `--help` for model, optimizer, and training options.

## Generate a trace

```bash
python -m Trace.DiffusionModels.generate_structured_diffusion \
  --data_root "$PWD/data/prepared" \
  --resume "$PWD/runs/train/best_model.pth" \
  --save_dir "$PWD/runs/generate" \
  --context_len 1500 \
  --gen_length 1000 \
  --sampler ddim \
  --sample_steps 50
```

Generation uses the first `context_len` events of a held-out segment as history. Each selected segment must contain at least `context_len + gen_length` events. The script writes new events to `runs/generate/case_*/generated_*.csv` and saves the associated evaluation outputs alongside them. Use the same prepared data root and context length for training and generation.

## Citation

Tianren Zhou, Ruoxuan Cao, Qian Wei, Haopu Lv, Qiang Li, Xianwei Meng, and Xiaojun Cai. “TraceDiff: Autoregressive Latent Diffusion for High-Fidelity Storage I/O Trace Synthesis.” 2026 IEEE 15th Non-Volatile Memory Systems and Applications Symposium (NVMSA), pp. 1–6. [IEEE Xplore proceedings](https://ieeexplore.ieee.org/xpl/conhome/11658862/proceeding)

## License

TraceDiff is released under the [MIT License](LICENSE).

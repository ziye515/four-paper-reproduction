# DiffGen 复跑

从仓库根目录按[权重指南](../WEIGHTS.md#diffgen)准备三份 10,000 条输入并生成 DiffGen、Transformer、LSTM、RNN。命令使用 Linux 或 WSL2 Bash 和已激活的 Python 环境。

## 复算公开缓存表

从仓库根目录执行。原始测量表记录了 720 个配置的容量、命中率和时延。复算使用这些已测数值。

```bash
OUT="$(mktemp -d)"
python diffgen_upstream/scripts/profile_tables.py \
  --field-audit evidence/DiffGen/results/scale-adapted/output-audit.json \
  --cache-summary evidence/DiffGen/results/physical/scale-adapted/full-summary.csv \
  --output "$OUT"
cp evidence/DiffGen/results/scale-adapted/fidelity.csv "$OUT/"
python src/diffgen_comparison_audit.py "$OUT" "$OUT/comparisons.json"
```

## 重新生成三种外部基线

安装 `g++`、`make` 和 `libaio-dev`。以下从 `diffgen_upstream/` 执行，沿用已生成的 `data/processed/`。

```bash
cd diffgen_upstream
export PYTHONPATH="$PWD/src"
python -m pip install -r requirements.txt
python - <<'PY'
import json
from pathlib import Path
import subprocess

for item in json.loads(Path("evidence/third-party-commits.json").read_text()):
    if item["name"] not in {"TraceRAR", "Tragen", "Jedi", "CacheSim"}:
        continue
    dest = Path("third_party") / item["name"]
    if not dest.exists():
        dest.parent.mkdir(exist_ok=True)
        subprocess.run(["git", "clone", item["url"], str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "--detach", item["commit"]], check=True)
PY
python scripts/build_tracerar.py
for ds in baleen rocksdb systor; do
  python scripts/original_baselines.py --dataset "$ds" --method TraceRAR --analysis-compat
  for method in TRAGEN JEDI; do
    python scripts/original_baselines.py --dataset "$ds" --method "$method" --scale-adapted --python-executable "$(command -v python)"
    if [ "$method" = JEDI ]; then
      python scripts/stage_original_generation.py --dataset "$ds" --method "$method" --scale-adapted --clock-rate 1
      python scripts/run_staged_original.py --dataset "$ds" --method "$method" --scale-adapted --cpu-seconds 3600 --max-presampled-objects 20000000
    else
      python scripts/stage_original_generation.py --dataset "$ds" --method "$method" --scale-adapted
      python scripts/run_staged_original.py --dataset "$ds" --method "$method" --scale-adapted --cpu-seconds 1800 --max-presampled-objects 70000000
    fi
  done
done
python scripts/audit_profile.py
```

坐标规则和资源参数见 [scale-adapted-plan.json](configs/scale-adapted-plan.json)。归档的九份外部基线轨迹可用于检查生成和评分结果。[最终轨迹与保真度表](../evidence/DiffGen/results/scale-adapted)

## 重新测量缓存

下列命令沿用已生成的各方法轨迹。将 `DIFFGEN_CACHE_DIR` 和 `DIFFGEN_BACKEND_DIR` 设为待测的两个可写目录，回放会在其中创建临时文件。按照 `plan` 输出检查配置数，然后执行回放。时延依赖这两个目录所处的存储设备。

```bash
mkdir -p build
cachesim=third_party/CacheSim/CacheSim/src
g++ -std=c++17 -O2 -I"$cachesim" scripts/cache_replay.cpp -o build/cache_replay
g++ -std=c++17 -O2 -I"$cachesim" scripts/cache_replay_io.cpp -o build/cache_replay_io
export DIFFGEN_CACHE_DIR="$HOME/diffgen-cache-drive"
export DIFFGEN_BACKEND_DIR="$HOME/diffgen-backend-drive"
mkdir -p "$DIFFGEN_CACHE_DIR" "$DIFFGEN_BACKEND_DIR"
python scripts/full_cache_campaign.py plan --profile scale-adapted
python scripts/full_cache_campaign.py run --profile scale-adapted
python scripts/profile_tables.py
```

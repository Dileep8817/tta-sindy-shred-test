#!/usr/bin/env bash
# Lambda run of scripts/realworld_joint_training.py: cylinder + controlled cylinder (u field), seeds 0 1 2,
# 6 jobs in parallel on one GPU. Run from the repo root inside tmux:
#   bash scripts/lambda_realworld.sh time   # setup + data + 3-epoch timing probe, then stops
#   bash scripts/lambda_realworld.sh        # full run: train, adapt, merge, push results
set -euo pipefail
cd "$(dirname "$0")/.."

SYSTEMS=(cylinder controlled_cylinder)
SEEDS=(0 1 2)
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4   # 6 jobs share the CPU cores during adaptation
mkdir -p logs/realworld

# environment: PyTorch comes with Lambda Stack; numpy pinned for the system matplotlib
python3 -m pip install -q --user "numpy<1.25" "pysindy==1.7.5" scikit-learn pyyaml pandas matplotlib datasets huggingface_hub "brotli>=1.2"   # old system brotli breaks the HF download
python3 -c "import torch; assert torch.cuda.is_available(), 'no GPU visible'; print('GPU:', torch.cuda.get_device_name(0))"

# u fields from RealPDEBench, extracted once (skipped if Data/ already holds them)
for s in "${SYSTEMS[@]}"; do python3 scripts/realworld_joint_training.py --system "$s" --extract; done

if [[ "${1:-}" == "time" ]]; then
  for s in "${SYSTEMS[@]}"; do python3 scripts/realworld_joint_training.py --system "$s" --time-epochs 3; done
  exit 0
fi

# one background job per (system, seed); each writes its own part file and log
pids=()
for s in "${SYSTEMS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    python3 scripts/realworld_joint_training.py --system "$s" --seed "$seed" > "logs/realworld/${s}_s${seed}.log" 2>&1 &
    pids+=("$!")
    echo "started $s seed $seed (pid $!)"
  done
done

failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=$((failed + 1)); done
echo "jobs finished, $failed failed (see logs/realworld/)"

for s in "${SYSTEMS[@]}"; do
  python3 scripts/realworld_joint_training.py --system "$s" --merge || echo "merge $s failed: parts are in results/$s/joint_parts"
done

git add results figures logs
git add -f checkpoints/cylinder checkpoints/controlled_cylinder || true
git commit -m "real-world joint training run: cylinder + controlled cylinder, seeds ${SEEDS[*]}" || true
git push || echo "push failed: results are still in results/ and figures/"

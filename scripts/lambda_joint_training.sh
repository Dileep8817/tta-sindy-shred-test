#!/usr/bin/env bash
# Lambda run of scripts/joint_training_experiment.py: 2 seeds x 3 thresholds, 6 jobs in parallel on one GPU.
# Run from the repo root inside tmux (survives ssh drops):
#   bash scripts/lambda_joint_training.sh time   # setup + data + 5-epoch timing probe, then stops
#   bash scripts/lambda_joint_training.sh        # full run: train, adapt, merge, push results
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIGS=(configs/navier_stokes/generated/main/0000.yaml configs/navier_stokes/generated/main/0001.yaml)
THRESHOLDS=(0.0 0.025 0.063)
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4   # 6 jobs share the CPU cores during adaptation
mkdir -p logs results figures checkpoints

# environment: PyTorch comes with Lambda Stack, the rest is installed here
pip install -q pysindy scikit-learn pyyaml pandas matplotlib
python3 -c "import torch; assert torch.cuda.is_available(), 'no GPU visible'; print('GPU:', torch.cuda.get_device_name(0))"

# NS data, simulated once (skipped if data/ already holds it); done before the parallel jobs so they never race
python3 scripts/joint_training_experiment.py --configs "${CONFIGS[0]}" --data-only

if [[ "${1:-}" == "time" ]]; then
  python3 scripts/joint_training_experiment.py --configs "${CONFIGS[0]}" --time-epochs 5
  exit 0
fi

# one background job per (seed, threshold); each writes its own part file and log
pids=()
for cfg in "${CONFIGS[@]}"; do
  for th in "${THRESHOLDS[@]}"; do
    name="$(basename "$cfg" .yaml)_t${th}"
    python3 scripts/joint_training_experiment.py --configs "$cfg" --threshold "$th" > "logs/joint_${name}.log" 2>&1 &
    pids+=("$!")
    echo "started $name (pid $!)"
  done
done

# wait on every job and count failures, so one crash does not hide behind the others
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=$((failed + 1)); done
echo "jobs finished, $failed failed (see logs/)"

# merge the finished parts into the one csv and one figure
python3 scripts/joint_training_experiment.py --merge || echo "merge failed: part files are in results/joint_training_parts"

# push results and trained models (about 27 MB each, kept for the equations) to the test repo only;
# anything that fails here leaves the files on disk
git add results figures logs
git add -f checkpoints/joint_*.pt || true
git commit -m "joint training run: 2 seeds x thresholds ${THRESHOLDS[*]}" || true
git push || echo "push failed: results are still in results/ and figures/"

#!/usr/bin/env bash
# One-off finish of the running real-world job after the inf fix in realworld_joint_training.py.
# For each (system, seed): wait until its trained model is saved, stop the old process (still on the old code),
# rerun with the fix (loads the saved model, so nothing retrains; it only adapts). Then merge, push, terminate.
#   bash scripts/lambda_realworld_finish.sh <INSTANCE_ID>
set -uo pipefail
cd "$(dirname "$0")/.."
ID=$1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

finish() {
  local s=$1 seed=$2 pat="realworld_joint_training.py --system $1 --seed $2\$"
  until [[ -f checkpoints/$s/joint_s$seed.pt ]]; do sleep 60; done
  sleep 30                           # let the model file finish writing
  pkill -f -- "$pat"; sleep 5
  python3 scripts/realworld_joint_training.py --system "$s" --seed "$seed" > "logs/realworld/${s}_s${seed}.log" 2>&1
  echo "$s seed $seed: exit $?"
}

pids=()
for s in cylinder controlled_cylinder; do for seed in 0 1 2; do finish "$s" "$seed" & pids+=($!); done; done
for p in "${pids[@]}"; do wait "$p"; done

for s in cylinder controlled_cylinder; do
  python3 scripts/realworld_joint_training.py --system "$s" --merge || echo "merge $s failed"
done
git add results figures logs
git add -f checkpoints/cylinder checkpoints/controlled_cylinder || true
git commit -m "real-world joint training run: cylinder + controlled cylinder, seeds 0 1 2" || true
git push || echo "push failed: results are still in results/ and figures/"
curl -s -X POST https://cloud.lambda.ai/api/v1/instance-operations/terminate -H "Authorization: Bearer $(cat ~/.lk.on)" \
     -H "Content-Type: application/json" -d "{\"instance_ids\":[\"$ID\"]}"

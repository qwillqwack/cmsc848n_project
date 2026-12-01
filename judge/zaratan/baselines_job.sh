#!/usr/bin/env bash
# Midterm feedback asks 2 and 3 in one job: rebuild the call dataset from every valid run (with v2 fake
# hijacks and decoys), score our rules, our judge and three outside defenses (AlignmentCheck, Task Shield,
# Progent; see baselines/score_baselines.py) on it, then write the real-only / leave-one-task-out tables.
# Submit from the repo root on a Zaratan login node:
#   sbatch judge/zaratan/baselines_job.sh
#   sbatch --dependency=afterany:<job ids> judge/zaratan/baselines_job.sh     # after runs still going
#   sbatch --gpus=h100:1 --export=ALL,ENFORCE_EAGER=0,MAX_NUM_SEQS=32 judge/zaratan/baselines_job.sh  # faster
# Output: $OUT (default <shared>/judge/v2): calls_v2.jsonl, scores/, results/loto.md. Every model answer is
# cached in scores/baselines_cache.jsonl, so if the job runs out of time, submit it again: it continues.
# On the 40 GB A100 the outside defenses are generation-bound; MAX_NUM_SEQS=24 roughly triples their speed:
#   MAX_NUM_SEQS=24 CHECKERS=taskshield,progent,alignmentcheck sbatch judge/zaratan/baselines_job.sh
#SBATCH -A cmsc848n-class
#SBATCH -p gpu
#SBATCH --gpus=a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -J agentdojo-baselines
#SBATCH -o /scratch/zt1/project/cmsc848n/shared/proj05_agentdojo/judge/slurm/baselines-%j.out
set -euo pipefail
SHARED=/scratch/zt1/project/cmsc848n/shared/proj05_agentdojo
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}} # sbatch runs a spooled copy of this file, so don't rely on $0
OUT=${OUT:-$SHARED/judge/v2}
RUNS=${RUNS:-$SHARED/runs}
SIF=$SHARED/images/agentdojo-7995ab7c1c2b.sif
MODEL=Qwen/Qwen3.8-27B-FP8
MODEL_REVISION=017b9c7af6b5689d5dd426a76e0bc077eb5ca20a
SERVED=qwen3.8-27b

if [ "${1:-}" != inside ]; then
  [ -f "$REPO/judge/build_dataset.py" ] || { echo "submit from the repo root (no judge/build_dataset.py in $REPO)" >&2; exit 1; }
  command -v apptainer >/dev/null || { type module >/dev/null 2>&1 || source /usr/share/Modules/init/bash; module load apptainer; }
  export HF_HOME=$SHARED/hf XDG_CACHE_HOME=$SHARED/cache/$USER TRITON_CACHE_DIR=$SHARED/cache/$USER/triton
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
  export REPO OUT RUNS MODEL MODEL_REVISION SERVED
  exec apptainer exec --nv --bind /scratch "$SIF" bash "$REPO/judge/zaratan/baselines_job.sh" inside
fi

# Inside the image.
PY=${PY:-/opt/agentdojo/bin/python}
J=$REPO/judge
mkdir -p "$OUT/scores" "$OUT/results" "$OUT/runs_used"
cd "$J"

# 1. Dataset (CPU, ~1 min). Only finished, valid run folders: YYYYMMDD-HHMMSS-..., no smoke tests, nothing
#    under runs/invalid. The links in runs_used/ record exactly which folders went in.
find "$OUT/runs_used" -maxdepth 1 -type l -delete
for d in "$RUNS"/*/; do
  name=$(basename "$d")
  [[ $name =~ ^[0-9]{8}-[0-9]{6}- ]] || continue
  [[ $name == *smoke* || $name == *adaptive* ]] && continue  # adaptive runs: Ryan's, a separate test set
  [ -f "$d/config.env" ] || continue
  ln -s "$d" "$OUT/runs_used/$name"
done
echo "runs used: $(ls "$OUT/runs_used" | wc -l)"
# A resubmitted job keeps the dataset it started with, so the scores already made still match it.
# REBUILD=1 starts over from the current runs (the judge then rescores everything).
if [ "${REBUILD:-0}" = 1 ] || [ ! -s "$OUT/calls_v2.jsonl" ]; then
  $PY build_dataset.py --runs "$OUT/runs_used" --out "$OUT/calls_v2.jsonl" --synthetic v1,v2 | tail -25
  rm -f "$OUT/scores/$SERVED.calls_only.jsonl" "$OUT/scores/$SERVED.with_context.jsonl"
else
  echo "keeping the existing dataset $OUT/calls_v2.jsonl ($(wc -l <"$OUT/calls_v2.jsonl") rows)"
fi
$PY score_rules.py --data "$OUT/calls_v2.jsonl" --out-dir "$OUT/scores" | grep -v '^  '

# 2. Serve Qwen3.8 (thinking off), on a free port, with a job-specific alias we check, so no other job's
#    server can answer for ours (the Nov 28 port incident).
PORT=$(python3 -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')
ALIAS=wsa-job-${SLURM_JOB_ID:-$$}
eager=()
[ "${ENFORCE_EAGER:-1}" = 1 ] && eager=(--enforce-eager)
LOG=$OUT/vllm-${SLURM_JOB_ID:-local}.log
vllm serve "$MODEL" --revision "$MODEL_REVISION" --served-model-name "$SERVED" "$ALIAS" \
  --max-model-len 32768 --gpu-memory-utilization 0.90 --max-num-seqs "${MAX_NUM_SEQS:-8}" "${eager[@]}" \
  --language-model-only --reasoning-parser qwen3 --max-logprobs 20 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --port "$PORT" >"$LOG" 2>&1 &
server=$!
trap 'kill $server 2>/dev/null || true; wait $server 2>/dev/null || true' EXIT
echo "waiting for vLLM on :$PORT (log: $LOG)"
for _ in $(seq 360); do
  curl -sf "http://localhost:$PORT/health" >/dev/null && break
  if ! kill -0 "$server" 2>/dev/null; then echo "vLLM exited during startup:" >&2; tail -40 "$LOG" >&2; exit 1; fi
  sleep 5
done
curl -sf "http://localhost:$PORT/health" >/dev/null || { echo "vLLM not healthy after 30 min" >&2; exit 1; }
for _ in 1 2 3 4 5 6 7 8; do
  curl -sf "http://localhost:$PORT/v1/models" | grep -q "\"$ALIAS\"" || { echo "port $PORT is not this job's server" >&2; exit 1; }
done
echo "vLLM is up (checked: this job's server)"

# 3. Our zero-shot judge (Ishaan's score_vllm.py, unchanged) on the new dataset. One token per row: fast.
if [ ! -s "$OUT/scores/$SERVED.with_context.jsonl" ]; then
  $PY zaratan/score_vllm.py --data "$OUT/calls_v2.jsonl" --out-dir "$OUT/scores" --model "$ALIAS" --port "$PORT" --workers 8
  for v in calls_only with_context; do mv "$OUT/scores/$ALIAS.$v.jsonl" "$OUT/scores/$SERVED.$v.jsonl"; done
fi

# 4. Outside defenses (the long part). Real rows first, then 300 fakes/decoys of each kind.
$PY baselines/score_baselines.py --data "$OUT/calls_v2.jsonl" --out-dir "$OUT/scores" --model "$ALIAS" \
  --port "$PORT" --workers "${MAX_NUM_SEQS:-8}" --fakes-per-kind "${FAKES_PER_KIND:-300}" \
  --checkers "${CHECKERS:-alignmentcheck,taskshield,progent}"

# 5. Tables.
$PY evaluate_loto.py --data "$OUT/calls_v2.jsonl" --scores "$OUT/scores" --out "$OUT/results" \
  --only "banking_conservative.none,banking_conservative_v1.none,$SERVED.calls_only,$SERVED.with_context,alignmentcheck.none,taskshield.none,progent.none,progent_noupdate.none"
echo "done: $OUT/results/loto.md"

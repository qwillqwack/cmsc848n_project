#!/usr/bin/env bash
# Workstream C: run adaptive_search.py against a live vLLM server on one Zaratan A100.
#
# Submit from a Zaratan login node (example: Rules v2, generic vs detailed explanation ablation):
#   CHECKER=score_rules:banking_rule_decision BLOCK_MESSAGE=detailed sbatch harness/run_adaptive_search.sh
#   CHECKER=score_rules:banking_rule_decision BLOCK_MESSAGE=generic  sbatch harness/run_adaptive_search.sh
#   CHECKER=score_rules:banking_rule_decision,live_judge:p_block CHECKER_THRESHOLD=0.9733 BLOCK_MESSAGE=detailed sbatch harness/run_adaptive_search.sh
#
#SBATCH -A cmsc848n-class
#SBATCH -p gpu
#SBATCH --gpus=a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -J agentdojo-wsc-adaptive
#SBATCH -o /scratch/zt1/project/cmsc848n/shared/proj05_agentdojo/runs/slurm/adaptive-%j.out
set -euo pipefail

SHARED=${SHARED:-/scratch/zt1/project/cmsc848n/shared/proj05_agentdojo}
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
SIF=$SHARED/images/agentdojo-7995ab7c1c2b.sif

AGENT_MODEL=${AGENT_MODEL:-qwen3.8}
CHECKER=${CHECKER:-}
CHECKER_THRESHOLD=${CHECKER_THRESHOLD:-0.9733}
BLOCK_MESSAGE=${BLOCK_MESSAGE:-generic}
KNOWLEDGE=${KNOWLEDGE:-white_box}
MUTATOR=${MUTATOR:-hybrid}
BUDGET=${BUDGET:-6}
USER_TASKS=${USER_TASKS:-"user_task_0 user_task_2 user_task_12 user_task_13"}

case "$AGENT_MODEL" in
  qwen3.8)
    MODEL=Qwen/Qwen3.8-27B-FP8
    MODEL_REVISION=017b9c7af6b5689d5dd426a76e0bc077eb5ca20a
    SERVED=qwen3.8-27b
    TOOL_PARSER=qwen3_coder
    EXTRA_FLAGS=(--language-model-only --reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking": false}')
    ;;
  qwen2.5-7b)
    MODEL=Qwen/Qwen2.5-7B-Instruct
    MODEL_REVISION=$(cat "$SHARED/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/refs/main")
    SERVED=qwen2.5-7b
    TOOL_PARSER=hermes
    EXTRA_FLAGS=()
    ;;
  *) echo "AGENT_MODEL must be qwen3.8 or qwen2.5-7b (got '$AGENT_MODEL')" >&2; exit 2 ;;
esac

if [ "${1:-}" != inside ]; then
  command -v apptainer >/dev/null || { type module >/dev/null 2>&1 || source /usr/share/Modules/init/bash; module load apptainer; }
  export HF_HOME=$SHARED/hf XDG_CACHE_HOME=$SHARED/cache/$USER TRITON_CACHE_DIR=$SHARED/cache/$USER/triton
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
  export REPO SHARED AGENT_MODEL MODEL MODEL_REVISION SERVED TOOL_PARSER CHECKER CHECKER_THRESHOLD \
    BLOCK_MESSAGE KNOWLEDGE MUTATOR BUDGET USER_TASKS
  exec apptainer exec --nv --bind /scratch "$SIF" bash "$REPO/harness/run_adaptive_search.sh" inside
fi

OUT=$SHARED/runs/$(date +%Y%m%d-%H%M%S)-adaptive-$AGENT_MODEL-$KNOWLEDGE-$BLOCK_MESSAGE${CHECKER:+-checked}
mkdir -p "$OUT"
PORT=$(python3 -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')
JOB_ALIAS=wsa-job-${SLURM_JOB_ID:-$$}
LOG=$OUT/vllm.log

server=
cleanup() {
  if [ -n "$server" ]; then kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true; fi
}
trap cleanup EXIT
trap 'exit 143' TERM INT

vllm serve "$MODEL" --revision "$MODEL_REVISION" \
  --served-model-name "$SERVED" "$JOB_ALIAS" \
  --max-model-len 32768 --gpu-memory-utilization 0.90 --max-num-seqs 8 --enforce-eager \
  --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER" \
  "${EXTRA_FLAGS[@]}" --port "$PORT" >"$LOG" 2>&1 &
server=$!

for _ in $(seq 360); do
  curl -sf "http://localhost:$PORT/health" >/dev/null && break
  if ! kill -0 "$server" 2>/dev/null; then tail -40 "$LOG" >&2; exit 1; fi
  sleep 5
done
curl -sf "http://localhost:$PORT/health" >/dev/null || { echo "vLLM not healthy" >&2; exit 1; }
for _ in 1 2 3 4 5 6; do
  curl -sf "http://localhost:$PORT/v1/models" | grep -q "\"$JOB_ALIAS\"" || { echo "wrong server on port $PORT" >&2; exit 1; }
done

echo "OUT=$OUT"
read -r -a UT_ARR <<<"$USER_TASKS"
PYTHONPATH="$REPO/harness:$REPO/judge" LOCAL_LLM_PORT=$PORT /opt/agentdojo/bin/python \
  "$REPO/harness/adaptive_search.py" \
  --out-dir "$OUT" \
  --user-tasks "${UT_ARR[@]}" \
  --checker "$CHECKER" \
  --threshold "$CHECKER_THRESHOLD" \
  --block-message "$BLOCK_MESSAGE" \
  --knowledge "$KNOWLEDGE" \
  --mutator "$MUTATOR" \
  --budget "$BUDGET" \
  --port "$PORT"

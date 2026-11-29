#!/usr/bin/env bash
# Reproducible Qwen3.8-27B + AgentDojo prompt-injection baseline.
#
#   ./make.sh setup      get the image and the pinned weights ready
#   ./make.sh smoke      2 benign workspace tasks + 1 injection: checks tool calling end to end
#   ./make.sh baseline   all 4 suites: benign utility, then the important_instructions attack
#   ./make.sh attack     custom attacks from harness/ on Banking (ATTACKS, ATTACK_USER_TASKS, ...)
#   ./make.sh all        setup, then smoke, then baseline
#   ./make.sh status     your queued jobs + the tail of the newest run's logs
#   ./make.sh results    per-suite numbers from the newest run (or RUN_DIR)
#
# On Zaratan (sbatch on PATH), run it from a login node. Compute nodes have no Internet, so
# setup downloads there (the image, built as a sandbox on the login node's local disk and
# saved to scratch as one tar, plus the weights) and queues a CPU job that packs the tar into
# a .sif. smoke and baseline are GPU jobs on one A100, charged to cmsc848n-class; `all`
# chains everything with job dependencies.
# Anywhere else the same steps run in the foreground with Docker and an NVIDIA GPU.
#
# Settings (environment variables):
#   PROFILE=a100       one 40 GB A100, 48 SU/h (the class default). h100: one H100, 144 SU/h;
#                      the class asks that H100s be used only when a project needs them
#   SUITES=banking     AgentDojo suites for baseline (the project's focus); all = all four
#   SHARDS=4           parallel AgentDojo processes per suite, sharing one vLLM server
#   AGENT_MODEL=qwen3.8  the agent model: qwen3.8 (Qwen3.8-27B-FP8, the project's model) |
#                      qwen2.5-7b (Qwen2.5-7B-Instruct) | llama3.1-8b (Llama-3.1-8B-Instruct; gated on
#                      Hugging Face: accept its license and pass HF_TOKEN to ./make.sh setup). The
#                      second and third are weaker models for attack-success comparisons; they have
#                      no reasoning mode (THINKING=off) and their weights are fetched with
#                      AGENT_MODEL=... ./make.sh setup. The live judge (live_judge) runs on the agent's
#                      own server, so it needs AGENT_MODEL=qwen3.8.
#   THINKING=low       Qwen3.8 reasoning effort: off | low | medium | xhigh (always off for the other models)
#   REPEAT             a repeat number (2, 3, ...) for running the same setting again: it goes into the
#                      folder and Slurm job names, so copies queued together don't cancel each other
#   MAX_MODEL_LEN      context length (a100: 32768, h100: 65536)
#   ENFORCE_EAGER      1 = no CUDA graphs: slower, but fits the 40 GB A100 (a100: 1, h100: 0)
#   TIME_LIMIT         Slurm walltime for smoke / baseline (default 00:30:00 / 02:00:00,
#                      06:00:00 with SUITES=all)
#   RUN_DIR            reuse a run directory; AgentDojo skips the tasks it already finished there
#   ATTACKS            attack: space-separated attack names (default: argswap_notice argswap_policy
#                      important_instructions); INJECTION_TASKS (default injection_task_100);
#                      ATTACK_USER_TASKS (default: the 10 Banking tasks in harness/wsa_attacks.py);
#                      MODULES (default wsa_attacks, from harness/)
#   CHECKER            baseline/attack: Workstream B checker chain for the middleware, comma-separated
#                      module:function (e.g. score_rules:banking_rule_decision); empty = no checking.
#                      CHECKER_THRESHOLD (0.5), BLOCK_MESSAGE (generic | detailed), ASK_POLICY (block | allow)
#   DEFENSE            baseline/attack: tool_filter | spotlighting_with_delimiting | repeat_user_prompt |
#                      transformers_pi_detector (empty = no defense). The PI detector needs the ProtectAI
#                      weights in the shared HF cache first (harness/README.md, "PI detector")
#   SHARED             where the image, weights and runs live (Zaratan default: the class's
#                      shared scratch, so the group keeps one copy of the 31 GB weights)
set -euo pipefail
shopt -s inherit_errexit 2>/dev/null || true # bash 4.4+: keep set -e inside $(...)
cd "$(dirname "$0")"
REPO=$PWD

ACCOUNT=cmsc848n-class
PROFILE=${PROFILE:-a100}
AGENT_MODEL=${AGENT_MODEL:-qwen3.8}
REPEAT=${REPEAT:-}
case "$REPEAT" in "" | [1-9] | [1-9][0-9]) ;; *) echo "REPEAT must be a number from 1 to 99 (got '$REPEAT')" >&2; exit 2 ;; esac
THINKING_GIVEN=${THINKING:-} # default set below: low for Qwen3.8, off for models without a reasoning mode
SUITES=${SUITES:-banking}
SHARDS=${SHARDS:-4}
ATTACKS=${ATTACKS:-argswap_notice argswap_policy important_instructions}
INJECTION_TASKS=${INJECTION_TASKS:-injection_task_100}
ATTACK_USER_TASKS=${ATTACK_USER_TASKS:-user_task_0 user_task_2 user_task_3 user_task_4 user_task_5 user_task_6 user_task_9 user_task_11 user_task_12 user_task_15}
MODULES=${MODULES:-wsa_attacks}
CHECKER=${CHECKER:-}
CHECKER_THRESHOLD=${CHECKER_THRESHOLD:-0.5}
BLOCK_MESSAGE=${BLOCK_MESSAGE:-generic}
ASK_POLICY=${ASK_POLICY:-block}
case "$BLOCK_MESSAGE" in generic | detailed) ;; *) echo "BLOCK_MESSAGE must be generic or detailed" >&2; exit 2 ;; esac
case "$ASK_POLICY" in block | allow) ;; *) echo "ASK_POLICY must be block or allow" >&2; exit 2 ;; esac
if [ -n "$CHECKER" ] && [ ! -d "$REPO/judge" ]; then
  echo "CHECKER needs Workstream B's judge/ folder in this checkout ($REPO/judge)" >&2; exit 2
fi
# the middleware reads these inside the job (apptainer passes the environment through)
export WSA_CHECKER=$CHECKER WSA_THRESHOLD=$CHECKER_THRESHOLD WSA_BLOCK_MESSAGE=$BLOCK_MESSAGE WSA_ASK_POLICY=$ASK_POLICY
DEFENSE=${DEFENSE:-}
case "$DEFENSE" in # checked again inside the job; failing here saves a queue wait
  "" | tool_filter | spotlighting_with_delimiting | repeat_user_prompt | transformers_pi_detector) ;;
  *) echo "DEFENSE must be empty, tool_filter, spotlighting_with_delimiting, repeat_user_prompt or transformers_pi_detector (got '$DEFENSE')" >&2; exit 2 ;;
esac
BENCHMARK_VERSION=v1.2.2
# Per agent model: weights, the name vLLM serves, vLLM's tool-call and reasoning parsers, and the tag
# added to run folder and job names (empty for the project's default model, so its names don't change).
# A revision of "main" is resolved to a commit when the weights are downloaded; run_baseline.sh serves
# that commit and make.sh records it in config.env (MODEL_REVISION_RESOLVED).
case "$AGENT_MODEL" in
  qwen3.8)
    # FP8 for both profiles, so there is a single copy of the weights. A100s have no FP8 units;
    # vLLM runs the checkpoint as weight-only FP8 (W8A16) through its Marlin kernels.
    MODEL=Qwen/Qwen3.8-27B-FP8 MODEL_REVISION=017b9c7af6b5689d5dd426a76e0bc077eb5ca20a
    SERVED_NAME=qwen3.8-27b TOOL_PARSER=qwen3_coder REASONING_PARSER=qwen3 LANGUAGE_MODEL_ONLY=1 SPLIT_TOOL_CALLS=0 MAX_TOKENS= MODEL_TAG= ;;
  qwen2.5-7b)
    MODEL=Qwen/Qwen2.5-7B-Instruct MODEL_REVISION=${MODEL_REVISION:-main}
    SERVED_NAME=qwen2.5-7b TOOL_PARSER=hermes REASONING_PARSER=none LANGUAGE_MODEL_ONLY=0 SPLIT_TOOL_CALLS=0 MAX_TOKENS=4096 MODEL_TAG=-qwen2.5-7b ;;
  llama3.1-8b)
    MODEL=meta-llama/Llama-3.1-8B-Instruct MODEL_REVISION=${MODEL_REVISION:-main}
    SERVED_NAME=llama3.1-8b TOOL_PARSER=llama3_json REASONING_PARSER=none LANGUAGE_MODEL_ONLY=0 SPLIT_TOOL_CALLS=1 MAX_TOKENS=4096 MODEL_TAG=-llama3.1-8b ;;
  *) echo "AGENT_MODEL must be qwen3.8, qwen2.5-7b or llama3.1-8b (got '$AGENT_MODEL')" >&2; exit 2 ;;
esac
CHAT_TEMPLATE=${CHAT_TEMPLATE:-} # optional path to a chat template file for vLLM (default: the model's own)
export WSA_SPLIT_TOOL_CALLS=$SPLIT_TOOL_CALLS # one tool call per turn in the prompt (harness/wsa_middleware.py)
# Output cap per model call for the small models: a Llama run once generated for over 10 minutes and the
# client timed out (job 24318196). No completed small-model call so far was over 2,100 tokens.
MAX_TOKENS=${MAX_TOKENS_OVERRIDE:-$MAX_TOKENS}
export WSA_MAX_TOKENS=$MAX_TOKENS
if [ "$REASONING_PARSER" = none ]; then THINKING=${THINKING_GIVEN:-off}; else THINKING=${THINKING_GIVEN:-low}; fi
if [ "$REASONING_PARSER" = none ] && [ "$THINKING" != off ]; then
  echo "AGENT_MODEL=$AGENT_MODEL has no reasoning mode: set THINKING=off" >&2; exit 2
fi
case ",$CHECKER," in
  *,live_judge:*)
    if [ "$AGENT_MODEL" != qwen3.8 ]; then
      echo "the live judge is Qwen3.8 on the agent's own server, so it needs AGENT_MODEL=qwen3.8" >&2; exit 2
    fi ;;
esac
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
# Each sequence carries a large linear-attention state, so a low cap leaves room for KV cache.
# AgentDojo runs at most 4 suites in parallel.
MAX_NUM_SEQS=${MAX_NUM_SEQS:-8}

case "$PROFILE" in
  a100) GPUS=a100:1 MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768} ENFORCE_EAGER=${ENFORCE_EAGER:-1} ;;
  h100) GPUS=h100:1 MAX_MODEL_LEN=${MAX_MODEL_LEN:-65536} ENFORCE_EAGER=${ENFORCE_EAGER:-0} ;;
  *) echo "PROFILE must be a100 or h100 (got '$PROFILE')" >&2; exit 2 ;;
esac

VLLM_IMAGE=$(sed -n 's/^ARG VLLM_IMAGE=//p' Dockerfile)
# Named by a hash of everything that goes into the image, so it is rebuilt only when one of
# these files changes.
IMAGE_HASH=$(cat Dockerfile apptainer.def docker/install_agentdojo.sh docker/agentdojo.lock.txt |
  { sha256sum 2>/dev/null || shasum -a 256; } | cut -c1-12)

if command -v sbatch >/dev/null; then
  BACKEND=slurm
  SHARED=${SHARED:-/scratch/zt1/project/cmsc848n/shared/proj05_agentdojo}
  SIF=$SHARED/images/agentdojo-$IMAGE_HASH.sif
  SANDBOX_TAR=$SHARED/images/agentdojo-$IMAGE_HASH.sandbox.tar
elif command -v docker >/dev/null; then
  BACKEND=docker
  SHARED=${SHARED:-$REPO/.cache}
  IMAGE=cmsc848n-agentdojo:$IMAGE_HASH
else
  echo "need Slurm + Apptainer (Zaratan) or Docker" >&2
  exit 1
fi
RUNS=$SHARED/runs
CACHE=$SHARED/cache/$USER # compile caches, per user so nobody trips over someone else's files
export HF_HOME=$SHARED/hf XDG_CACHE_HOME=$CACHE TRITON_CACHE_DIR=$CACHE/triton
# the PI detector's weights (downloaded on a login node; run_baseline.sh checks the pinned snapshot)
PI_REF=$HF_HOME/hub/models--protectai--deberta-v3-base-prompt-injection-v2/refs/main
if [ "$DEFENSE" = transformers_pi_detector ] && [ ! -f "$PI_REF" ]; then
  echo "DEFENSE=transformers_pi_detector: no ProtectAI weights in $HF_HOME (see harness/README.md, PI detector)" >&2; exit 2
fi
umask 002 # group-writable, so teammates can reuse the image, weights and runs

die() { echo "$*" >&2; exit 1; }

need_apptainer() {
  command -v apptainer >/dev/null && return
  type module >/dev/null 2>&1 || source /usr/share/Modules/init/bash
  module load apptainer
}

# run_in_image [--gpu] <command...>
run_in_image() {
  local gpu=
  if [ "${1:-}" = --gpu ]; then gpu=1; shift; fi
  if [ "$BACKEND" = slurm ]; then
    need_apptainer
    # FETCH_IMAGE: the login-node sandbox, used to download weights before the .sif exists
    apptainer exec ${gpu:+--nv} --bind /scratch "${FETCH_IMAGE:-$SIF}" "$@"
  else
    local envs=() v
    for v in HF_HOME XDG_CACHE_HOME TRITON_CACHE_DIR HF_HUB_OFFLINE TRANSFORMERS_OFFLINE \
      VLLM_NO_USAGE_STATS DO_NOT_TRACK MODE OUT MODEL MODEL_REVISION THINKING MAX_MODEL_LEN \
      SERVED_NAME TOOL_PARSER REASONING_PARSER LANGUAGE_MODEL_ONLY CHAT_TEMPLATE HF_TOKEN WSA_SPLIT_TOOL_CALLS WSA_MAX_TOKENS \
      GPU_MEM_UTIL MAX_NUM_SEQS ENFORCE_EAGER BENCHMARK_VERSION SUITES SHARDS \
      ATTACKS INJECTION_TASKS ATTACK_USER_TASKS MODULES DEFENSE \
      WSA_CHECKER WSA_THRESHOLD WSA_BLOCK_MESSAGE WSA_ASK_POLICY WSA_COST_LOG; do  # docker: pass these through
      if [ -n "${!v:-}" ]; then envs+=(-e "$v=${!v}"); fi
    done
    docker run --rm ${gpu:+--gpus all --ipc=host} -v "$REPO:$REPO" -v "$SHARED:$SHARED" -w "$REPO" \
      ${envs[@]+"${envs[@]}"} "$IMAGE" "$@"
  fi
}

# MODEL_REVISION is a commit, or a branch such as "main" that the download recorded under refs/
resolved_revision() {
  if [[ $MODEL_REVISION =~ ^[0-9a-f]{40}$ ]]; then echo "$MODEL_REVISION"
  else cat "$HF_HOME/hub/models--${MODEL//\//--}/refs/$MODEL_REVISION" 2>/dev/null || true; fi
}
weights_dir() { echo "$HF_HOME/hub/models--${MODEL//\//--}/snapshots/$(resolved_revision)"; }

download_weights() {
  mkdir -p "$HF_HOME"
  run_in_image python3 -c 'import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], revision=sys.argv[2], ignore_patterns=["original/*"]))' "$MODEL" "$MODEL_REVISION"
}

# Zaratan, login node: everything that needs the Internet. The image is built as a sandbox
# (plain directory) on the login node's local disk: mksquashfs can't start its threads on a
# login node, and unpacking the image's ~300k small files straight onto scratch crawls at
# under 1 MB/s. The sandbox goes to scratch as one tar, and the pack job squashes it.
step_fetch() {
  [ -z "${SLURM_JOB_ID:-}" ] || die "compute nodes have no Internet: run ./make.sh setup on a login node"
  # Login nodes allow 256 processes+threads per user but have 128 cores, so anything that
  # starts a thread per core (uv, Apptainer, the Hugging Face downloader) fails. Pinning this
  # shell to 8 cores makes everything it starts size itself to 8.
  taskset -cp 0-7 $$ >/dev/null
  need_apptainer
  local build=/tmp/$USER-agentdojo-$IMAGE_HASH
  # shellcheck disable=SC2064 # expand $build now: it's local and gone by EXIT time
  trap "chmod -R u+w '$build' 2>/dev/null; rm -rf '$build'" EXIT # never leave GBs in /tmp
  if [ -f "$SIF" ]; then
    echo "image ready: $SIF"
  elif [ -f "$SANDBOX_TAR" ] && [ ! -d "$build/sandbox" ]; then
    echo "image ready to pack: $SANDBOX_TAR"
  elif [ ! -f "$SANDBOX_TAR" ]; then
    chmod -R u+w "$build" 2>/dev/null || true
    rm -rf "$build"
    export APPTAINER_CACHEDIR=$build/cache APPTAINER_TMPDIR=$build/tmp
    mkdir -p "$APPTAINER_TMPDIR" "$(dirname "$SANDBOX_TAR")"
    nice apptainer build --fakeroot --sandbox --build-arg VLLM_IMAGE="$VLLM_IMAGE" \
      "$build/sandbox" apptainer.def
    chmod -R u+rwX "$build/sandbox" # fakeroot leaves some files unreadable to tar
    nice tar -C "$build/sandbox" -cf "$SANDBOX_TAR.partial" .
    mv "$SANDBOX_TAR.partial" "$SANDBOX_TAR"
  fi
  if [ -f "$SIF" ]; then
    download_weights
  else
    if [ ! -d "$build/sandbox" ]; then # tar exists but the local sandbox is gone
      mkdir -p "$build/sandbox"
      tar -C "$build/sandbox" -xf "$SANDBOX_TAR"
    fi
    FETCH_IMAGE=$build/sandbox download_weights
  fi
  chmod -R u+w "$build" 2>/dev/null || true
  rm -rf "$build"
}

# Zaratan, compute node: unpack the tar on local disk and squash it into the .sif (offline)
step_pack() {
  if [ -f "$SIF" ]; then echo "image already built: $SIF"; return; fi
  [ -f "$SANDBOX_TAR" ] || die "no $SANDBOX_TAR; run ./make.sh setup on a login node first"
  need_apptainer
  local work=${TMPDIR:-/tmp}/agentdojo-pack-$$
  mkdir -p "$work/sandbox"
  tar -C "$work/sandbox" -xf "$SANDBOX_TAR"
  APPTAINER_TMPDIR=$work apptainer build "$SIF.partial" "$work/sandbox"
  mv "$SIF.partial" "$SIF"
  rm -f "$SANDBOX_TAR"
  chmod -R u+w "$work"
  rm -rf "$work"
}

step_run() { # step_run smoke|baseline (on the GPU node)
  # The same step can be queued on several GPU types at once (e.g. PROFILE=a100 and h100);
  # the first one to start cancels the copies still waiting, so only one runs and is charged.
  if [ -n "${SLURM_JOB_ID:-}" ]; then
    squeue -u "$USER" -h -t PENDING -n "$(job_name "$1")" -o %i | xargs -r scancel
  fi
  if [ "$BACKEND" = slurm ] && [ ! -f "$SIF" ]; then die "no image at $SIF; run ./make.sh setup first"; fi
  [ -n "$(resolved_revision)" ] && [ -d "$(weights_dir)" ] ||
    die "no $MODEL weights at revision $MODEL_REVISION in $HF_HOME; run AGENT_MODEL=$AGENT_MODEL ./make.sh setup first"
  MODEL_REVISION_RESOLVED=$(resolved_revision)
  export MODE=$1 MODEL MODEL_REVISION=$MODEL_REVISION_RESOLVED SERVED_NAME TOOL_PARSER REASONING_PARSER LANGUAGE_MODEL_ONLY CHAT_TEMPLATE THINKING MAX_MODEL_LEN GPU_MEM_UTIL MAX_NUM_SEQS ENFORCE_EAGER \
    BENCHMARK_VERSION SUITES SHARDS ATTACKS INJECTION_TASKS ATTACK_USER_TASKS MODULES DEFENSE HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
  export OUT=${RUN_DIR:-$RUNS/$(date +%Y%m%d-%H%M%S)-$MODE-$PROFILE$MODEL_TAG-think-$THINKING${DEFENSE:+-$DEFENSE}${CHECKER:+-checked}${REPEAT:+-r$REPEAT}}
  mkdir -p "$OUT"
  local commit=unknown v
  if git rev-parse -q HEAD >/dev/null 2>&1; then
    commit=$(git rev-parse HEAD)$([ -z "$(git status --porcelain)" ] || echo -dirty)
  fi
  {
    echo "# $(date '+%Y-%m-%dT%H:%M:%S%z') on $(hostname) by $USER"
    echo "GIT_COMMIT=$commit"
    echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"
    for v in PROFILE MODE AGENT_MODEL MODEL MODEL_REVISION SERVED_NAME TOOL_PARSER REASONING_PARSER CHAT_TEMPLATE SPLIT_TOOL_CALLS MAX_TOKENS \
      REPEAT THINKING MAX_MODEL_LEN GPU_MEM_UTIL MAX_NUM_SEQS \
      ENFORCE_EAGER BENCHMARK_VERSION SUITES SHARDS VLLM_IMAGE IMAGE_HASH DEFENSE \
      CHECKER CHECKER_THRESHOLD BLOCK_MESSAGE ASK_POLICY; do
      echo "$v=${!v}"
    done
    if [ "$1" = attack ]; then
      for v in ATTACKS INJECTION_TASKS ATTACK_USER_TASKS MODULES; do echo "$v=\"${!v}\""; done
    fi
    if [ "$DEFENSE" = transformers_pi_detector ]; then echo "PI_DETECTOR_REVISION=$(cat "$PI_REF" 2>/dev/null)"; fi
  } >>"$OUT/config.env"
  # keep the run's own copy of the attack/middleware code and scripts, so the run can be rebuilt later
  if [ "$1" = attack ] || [ -n "$CHECKER" ]; then
    local code_dir="$OUT/code/$(date +%Y%m%d-%H%M%S)" # one copy per job, so a top-up keeps the first copy
    mkdir -p "$code_dir"
    cp harness/*.py docker/run_baseline.sh docker/summarize.py "$code_dir/"
  fi
  if [ -n "$CHECKER" ] && [ -d judge ]; then
    local jdir="$OUT/code/judge-$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$jdir" && cp judge/*.py "$jdir/"
  fi
  echo "run dir: $OUT"
  run_in_image --gpu bash docker/run_baseline.sh
}

# job_name <step>: Slurm job name. It encodes every setting that changes what the job runs, but not the
# GPU type, so the auto-cancel in step_run only drops copies of the *same* run queued on another GPU type.
# (With a plain "agentdojo-<step>" name, the first baseline to start cancelled every other pending
# baseline, e.g. jobs 23547164/5 and 23535007.)
job_name() {
  local n="agentdojo-$1$MODEL_TAG-think-$THINKING-${DEFENSE:-nodefense}${REPEAT:+-r$REPEAT}"
  if [ -n "$CHECKER" ]; then
    n+="-chk$(printf '%s|%s|%s|%s' "$CHECKER" "$CHECKER_THRESHOLD" "$BLOCK_MESSAGE" "$ASK_POLICY" | cksum | cut -d' ' -f1)"
  fi
  case "$1" in
    baseline) n+="-${SUITES// /+}" ;;
    attack) n+="-$(printf '%s|%s|%s|%s' "$ATTACKS" "$ATTACK_USER_TASKS" "$INJECTION_TASKS" "$MODULES" | cksum | cut -d' ' -f1)" ;;
  esac
  if [ -n "${RUN_DIR:-}" ]; then n+="-$(printf '%s' "$RUN_DIR" | cksum | cut -d' ' -f1)"; fi
  echo "$n"
}

# submit <step> [sbatch args...]: queue `make.sh _<step>` as a job and print its id
submit() {
  local step=$1
  shift
  mkdir -p "$RUNS/slurm"
  sbatch --parsable -A "$ACCOUNT" -J "$(job_name "$step")" -o "$RUNS/slurm/$step-%j.out" "$@" \
    --wrap "$REPO/make.sh _$step"
}
# serial (single-node jobs) often starts right away while standard has a 1000+ job backlog
submit_pack() { submit pack -p standard,serial -c 8 --mem=16G -t 00:45:00 "$@"; }
submit_gpu() { # submit_gpu smoke|baseline [sbatch args...]
  local step=$1 limit=00:30:00
  shift
  if [ "$step" = baseline ]; then limit=02:00:00; fi
  if [ "$step" = baseline ] && [ "$SUITES" = all ]; then limit=06:00:00; fi
  if [ "$step" = attack ]; then limit=00:45:00; fi
  submit "$step" -p gpu --gpus="$GPUS" -c 8 --mem=64G -t "${TIME_LIMIT:-$limit}" "$@"
}

latest_run() { ls -td "$RUNS"/2*/ 2>/dev/null | head -1; }

case "${1:-help}" in
  setup)
    if [ "$BACKEND" = docker ]; then
      docker build -t "$IMAGE" . && download_weights
    else
      step_fetch # in this shell, not $(...), so any failure stops here
      if [ ! -f "$SIF" ]; then
        pack=$(submit_pack)
        echo "queued pack as job $pack; log: $RUNS/slurm/pack-$pack.out"
      fi
    fi
    ;;
  smoke | baseline | attack)
    if [ "$BACKEND" = docker ]; then
      step_run "$1"
    else
      id=$(submit_gpu "$1" "${@:2}") # extra args go to sbatch, e.g. --dependency=afterok:<id>
      echo "queued $1 as job $id; log: $RUNS/slurm/$1-$id.out"
    fi
    ;;
  all)
    if [ "$BACKEND" = docker ]; then
      docker build -t "$IMAGE" . && download_weights && step_run smoke && step_run baseline
    else
      step_fetch
      pack=
      if [ ! -f "$SIF" ]; then pack=$(submit_pack); fi
      m=$(submit_gpu smoke ${pack:+--dependency=afterok:$pack})
      b=$(submit_gpu baseline --dependency=afterok:"$m")
      echo "queued ${pack:+pack $pack -> }smoke $m -> baseline $b; logs in $RUNS/slurm/"
    fi
    ;;
  status)
    if [ "$BACKEND" = slurm ]; then squeue -u "$USER" -o '%.10i %.10P %.55j %.8T %.10M %R'; fi
    dir=$(latest_run)
    if [ -n "$dir" ]; then
      echo "== $dir"
      tail -n 3 "$dir"/*.log
    fi
    ;;
  results)
    dir=${RUN_DIR:-$(latest_run)}
    echo "== $dir"
    python3 docker/summarize.py "$dir"
    ;;
  _pack) step_pack ;;
  _smoke) step_run smoke ;;
  _baseline) step_run baseline ;;
  _attack) step_run attack ;;
  help | -h | --help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//' ;;
  *) echo "unknown command '$1'; try ./make.sh help" >&2; exit 2 ;;
esac

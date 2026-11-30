#!/usr/bin/env bash
# Runs huang_asks_job.sh's inside part end to end without a GPU: a fake `vllm` on PATH starts
# stub_chat_server.py instead. Needs a Python with agentdojo 0.1.35 (PY=...) and a folder of runs (RUNS=...).
#   PY=/opt/agentdojo/bin/python RUNS=/path/to/runs bash judge/zaratan/test_huang_asks_job.sh
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
tmp=$(mktemp -d)
mkdir -p "$tmp/bin"
cat >"$tmp/bin/vllm" <<STUB
#!/usr/bin/env bash
port= names=()
while [ \$# -gt 0 ]; do
  case \$1 in
    --port) port=\$2; shift 2 ;;
    --served-model-name) shift; while [ \$# -gt 0 ] && [[ \$1 != --* ]]; do names+=("\$1"); shift; done ;;
    *) shift ;;
  esac
done
cd "$REPO/judge/zaratan" && exec python3 stub_chat_server.py "\$port" "\${names[@]}"
STUB
chmod +x "$tmp/bin/vllm"
PATH="$tmp/bin:$PATH" REPO=$REPO OUT=$tmp/out RUNS=${RUNS:?set RUNS} FAKES_PER_KIND=${FAKES_PER_KIND:-50} \
  bash "$REPO/judge/zaratan/huang_asks_job.sh" inside
grep -q "alignmentcheck.none" "$tmp/out/results/loto.md"
echo "PASS: stub run wrote $tmp/out/results/loto.md"

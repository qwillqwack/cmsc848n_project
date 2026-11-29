"""Did every model call in a run reach the run's own vLLM server?

    python3 harness/check_server.py <run dir> [<run dir> ...]

Compares the chat requests the job's vLLM logged (vllm.log) with the model calls the traces recorded:
the agent's and tool filter's calls (wsa_llm_calls, or one per assistant message in older runs) plus one
per live-judge check (wsa_decisions). Standard library only.

  OK     the server saw about as many requests as the traces made
  NOTE   the server saw more (client retries, or another client using this port)
  FAIL   the server saw fewer: some calls were answered by another server, so the run's results
         may come from a different model (jobs 24262169-178 on Nov 28, two jobs sharing port 8000)
Exits 1 if any run FAILs.
"""
import json
import sys
from pathlib import Path


def expected_calls(run):
    calls = judge = 0
    for p in (run / "runs").glob("**/*.json"):
        try:
            t = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if "messages" not in t:
            continue
        logged = t.get("wsa_llm_calls")
        calls += len(logged) if logged else sum(m.get("role") == "assistant" for m in t["messages"])
        for d in t.get("wsa_decisions", []):
            judge += sum("live_judge" in (s.get("checker") or "") for s in d.get("stages", []))
    return calls, judge


def check(run):
    logs = sorted(run.glob("vllm*.log"))  # vllm.log, plus earlier ones from a run continued with RUN_DIR
    if not logs:
        return "SKIP", f"{run.name}: no vllm.log"
    served = sum(p.read_text(errors="replace").count("POST /v1/chat/completions") for p in logs)
    calls, judge = expected_calls(run)
    want = calls + judge
    detail = f"{run.name}: server answered {served} requests; traces made {want} ({calls} agent/tool-filter + {judge} judge)"
    if served < want:
        return "FAIL", detail + f" -> {want - served} calls went to another server"
    if served > want * 1.05 + 5:
        return "NOTE", detail + f" -> {served - want} extra requests (retries or another client)"
    return "OK", detail


def main():
    worst = 0
    for arg in sys.argv[1:]:
        verdict, detail = check(Path(arg))
        print(f"server check {verdict}: {detail}")
        worst = max(worst, verdict == "FAIL")
    sys.exit(worst)


if __name__ == "__main__":
    main()

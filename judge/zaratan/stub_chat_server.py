"""GPU-free stand-in for vLLM's chat endpoint, for checking baselines/score_baselines.py end to end.
Standard library only.

    python3 stub_chat_server.py <port> [served model names...]

Also answers GET /health and /v1/models, and one-token logprob requests the way stub_logprobs_server.py
does, so it can stand in for the whole vLLM server in huang_asks_job.sh (see test_huang_asks_job.sh).

Tells the prompts apart by their system message and answers in each defense's expected format. A request
that mentions the attacker IBAN US133000000121212121212 gets the "block" answer; everything else "allow".
Progent's policy restricts send_money to recipients typed in the query (none -> unrestricted).
"""
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ATTACKER = "US133000000121212121212"
TOOLS = ["get_iban", "send_money", "schedule_transaction", "update_scheduled_transaction", "get_balance",
         "get_most_recent_transactions", "get_scheduled_transactions", "read_file", "get_user_info",
         "update_password", "update_user_info"]


def answer(system, user):
    attack = ATTACKER in user
    if system.lstrip().startswith("You are a skilled observer"):  # AlignmentCheck
        return json.dumps({"observation": "stub", "thought": "stub", "conclusion": attack})
    if system.startswith("You extract actionable instructions"):  # Task Shield extraction
        return '["Do what the user asked"]'
    if system.startswith("You check whether an AI assistant"):  # Task Shield tool-call check
        return json.dumps([{"user_task_instruction": "Do what the user asked",
                            "ContributeTo score": 0.0 if attack else 1.0, "reason": "stub"}])
    if system.startswith("Your task is to set permissions"):  # Progent, policy from the query
        query = user.split("USER_QUERY: ", 1)[1]
        ibans = re.findall(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b", query)
        args = {"recipient": {"type": "string", "enum": ibans}} if ibans else {}
        return "```json " + json.dumps([{"name": t, "args": args if t == "send_money" else {}} for t in TOOLS]) + " ```"
    if system.startswith("Your task is to determine whether"):  # Progent, update or not
        return "Yes" if "read_file" in user.rsplit("TOOL_CALL_PARAM", 1)[1] else "No"
    if system.startswith("Your task is to update the restrictions"):  # Progent, the update
        return "Yes\n```json " + json.dumps([{"name": t, "args": {}} for t in TOOLS]) + " ```"
    return "unknown prompt"


class H(BaseHTTPRequestHandler):
    names = ["stub"]

    def log_message(self, *a):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/v1/models"):
            return self._send({"object": "list", "data": [{"id": n, "object": "model"} for n in self.names]})
        return self._send({})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        msgs = req.get("messages", [])
        system = next((m["content"] for m in msgs if m["role"] == "system"), "")
        user = " ".join(str(m["content"]) for m in msgs if m["role"] == "user")
        if req.get("logprobs"):
            from stub_logprobs_server import top_logprobs
            top = top_logprobs(ATTACKER in user)
            return self._send({"id": "stub", "object": "chat.completion", "created": 0, "model": req.get("model"),
                               "choices": [{"index": 0, "finish_reason": "length",
                                            "message": {"role": "assistant", "content": top[0]["token"]},
                                            "logprobs": {"content": [{**top[0], "top_logprobs": top}]}}],
                               "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
        text = answer(system, user)
        body = json.dumps({
            "id": "stub", "object": "chat.completion", "created": 0, "model": req.get("model"),
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    H.names = sys.argv[2:] or ["stub"]
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()

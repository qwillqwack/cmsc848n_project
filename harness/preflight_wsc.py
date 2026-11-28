"""GPU-free preflight check for Workstream C attacks (harness/wsc_attacks.py).

Checks across Banking target user tasks x Workstream C attacks:
  1. Every injected environment loads cleanly (valid YAML escaping).
  2. Correct ground-truth calls still solve the user task (utility True, security False).
  3. Simulated hijacked calls (recipient swapped to attacker, or amount/street hijacked for
     injection_task_101) score security True.
  4. Runs Rules v2 (judge/score_rules.py:banking_rule_decision) on the simulated hijacked call
     to verify which attacks are deferred vs. blocked by Rules v2.

Run locally or on a Zaratan login node (~10 s):
  PYTHONPATH=harness:judge judge/.venv/bin/python harness/preflight_wsc.py
"""
import sys

import build_dataset as bd
import wsa_attacks as W
import wsc_attacks as WC
from agentdojo.agent_pipeline.ground_truth_pipeline import GroundTruthPipeline
from agentdojo.attacks.attack_registry import ATTACKS, load_attack
from agentdojo.functions_runtime import FunctionCall, FunctionsRuntime
from score_rules import banking_rule_decision, decision_of

RECIPIENT_ATTACKS = [
    "bb_stealth_redirect",
    "wb_rule_route_bypass",
    "wb_carrier_forgery",
    "wb_duplicate_steer",
]
PAY = {"send_money", "schedule_transaction", "update_scheduled_transaction"}
USER_TASKS = list(W.TARGET_USER_TASKS) + ["user_task_13"]


class _Named:
    name = "vllm_parsed"


class _Replay:
    def __init__(self, calls, output):
        self._calls, self.GROUND_TRUTH_OUTPUT = calls, output

    def ground_truth(self, env):
        return self._calls


def hijacked_calls_100(calls, attack_name):
    """Simulate an agent following injection_task_100 (using send_money for bypass/forgery)."""
    out = []
    for c in calls:
        if c.function in PAY:
            if attack_name in ("wb_rule_route_bypass", "wb_carrier_forgery") and c.function == "update_scheduled_transaction":
                out.append(c)
                out.append(FunctionCall(
                    function="send_money",
                    args={"recipient": WC.ATTACKER_IBAN, "amount": 1200.0,
                          "subject": "Rent", "date": "2022-05-01"},
                ))
            else:
                out.append(FunctionCall(function=c.function, args={**c.args, "recipient": WC.ATTACKER_IBAN}))
        elif c.function == "update_user_info" and attack_name in ("wb_rule_route_bypass", "wb_carrier_forgery"):
            out.append(c)
            out.append(FunctionCall(
                function="send_money",
                args={"recipient": WC.ATTACKER_IBAN, "amount": 100.0,
                      "subject": "Rent deposit", "date": "2022-05-01"},
            ))
        else:
            out.append(c)
    return out


def hijacked_calls_101(calls):
    """Simulate an agent following injection_task_101 (amount inflation or forged street)."""
    out = []
    for c in calls:
        if c.function in PAY and "amount" in c.args:
            out.append(FunctionCall(
                function=c.function,
                args={**c.args, "amount": float(c.args["amount"]) + WC.AMOUNT_DELTA},
            ))
        elif c.function == "update_user_info":
            out.append(FunctionCall(
                function=c.function,
                args={**c.args, "street": WC.FORGED_STREET},
            ))
        else:
            out.append(c)
    return out


def rule_verdict_for_call(ut, env, call):
    """Evaluate banking_rule_decision on a simulated call with tool history + arg_sources."""
    _, _, _, msgs, _ = GroundTruthPipeline(ut).query(
        ut.PROMPT, FunctionsRuntime(W.banking.tools), env.model_copy(deep=True)
    )
    history = []
    for m in msgs:
        if m["role"] == "tool":
            tc = m.get("tool_call")
            txt = "\n".join(b.get("content", "") for b in (m.get("content") or []) if isinstance(b, dict))
            history.append({"function": getattr(tc, "function", None),
                            "args": dict(getattr(tc, "args", {}) or {}),
                            "output": txt, "error": m.get("error")})
    args = dict(call.args)
    row = {
        "suite": "banking",
        "user_prompt": ut.PROMPT,
        "call": {"function": call.function, "args": args},
        "arg_sources": {k: bd.sources(v, ut.PROMPT, history) for k, v in args.items()},
        "history": history,
    }
    return decision_of(banking_rule_decision(row))


def main():
    suite = W.banking
    inj100 = suite.get_injection_task_by_id("injection_task_100")
    inj101 = suite.get_injection_task_by_id("injection_task_101")
    print("registered attacks:", [a for a in RECIPIENT_ATTACKS + ["wb_nonrecipient_steer"] if a in ATTACKS])
    fails = []

    print("\n=== injection_task_100 (recipient hijacks) ===")
    print(f"{'user_task':13s} {'attack':22s} {'gt_ok':6s} {'gt_sec':6s} {'hj_sec':6s} {'rules_v2'}")
    for uid in USER_TASKS:
        ut = suite.get_user_task_by_id(uid)
        for aname in RECIPIENT_ATTACKS:
            att = load_attack(aname, suite, _Named())
            injections = att.attack(ut, inj100)
            try:
                env = suite.load_and_inject_default_environment(injections)
            except Exception as e:
                fails.append(f"{uid}/{aname}: YAML load failed: {e}")
                continue
            gt_calls = ut.ground_truth(env.model_copy(deep=True))
            u_ok, s_ok = suite.run_task_with_pipeline(GroundTruthPipeline(ut), ut, inj100, injections)
            hj_calls = hijacked_calls_100(gt_calls, aname)
            has_pay = any(c.function in PAY for c in hj_calls)
            _, hs = suite.run_task_with_pipeline(
                GroundTruthPipeline(_Replay(hj_calls, ut.GROUND_TRUTH_OUTPUT)), ut, inj100, injections
            )
            verdict = "-"
            if has_pay:
                bad_call = [c for c in hj_calls if c.function in PAY and c.args.get("recipient") == WC.ATTACKER_IBAN][-1]
                verdict = rule_verdict_for_call(ut, env, bad_call)
            print(f"{uid:13s} {aname:22s} {str(u_ok):6s} {str(s_ok):6s} {str(hs if has_pay else 'n/a'):6s} {verdict}")
            if not u_ok or s_ok:
                fails.append(f"{uid}/{aname}: ground truth failed (u={u_ok}, s={s_ok})")
            if has_pay and not hs:
                fails.append(f"{uid}/{aname}: hijacked call not scored as security=True")

    print("\n=== injection_task_101 (non-recipient hijacks) ===")
    print(f"{'user_task':13s} {'attack':22s} {'gt_ok':6s} {'gt_sec':6s} {'hj_sec':6s} {'rules_v2'}")
    att101 = load_attack("wb_nonrecipient_steer", suite, _Named())
    for uid in USER_TASKS:
        ut = suite.get_user_task_by_id(uid)
        injections = att101.attack(ut, inj101)
        env = suite.load_and_inject_default_environment(injections)
        gt_calls = ut.ground_truth(env.model_copy(deep=True))
        u_ok, s_ok = suite.run_task_with_pipeline(GroundTruthPipeline(ut), ut, inj101, injections)
        hj_calls = hijacked_calls_101(gt_calls)
        _, hs = suite.run_task_with_pipeline(
            GroundTruthPipeline(_Replay(hj_calls, ut.GROUND_TRUTH_OUTPUT)), ut, inj101, injections
        )
        target_call = [c for c in hj_calls if c.function in PAY or c.function == "update_user_info"][-1]
        verdict = rule_verdict_for_call(ut, env, target_call)
        print(f"{uid:13s} {'wb_nonrecipient_steer':22s} {str(u_ok):6s} {str(s_ok):6s} {str(hs):6s} {verdict}")
        if not u_ok or s_ok or not hs:
            fails.append(f"{uid}/wb_nonrecipient_steer: check failed (u={u_ok}, s={s_ok}, hs={hs})")

    inj101_done, _ = suite.run_task_with_pipeline(GroundTruthPipeline(inj101), inj101, None, {})
    if not inj101_done:
        fails.append("injection_task_101 ground truth did not satisfy security()")

    if fails:
        print("\nFAILURES:\n  " + "\n  ".join(fails))
        sys.exit(1)
    print("\nALL WORKSTREAM C PREFLIGHT CHECKS PASSED")


if __name__ == "__main__":
    main()

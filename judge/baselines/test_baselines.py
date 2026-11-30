"""Offline checks for score_baselines.py: prompt files, parsers, and Progent's policy check.

    python -m pytest baselines/test_baselines.py   (or: python baselines/test_baselines.py)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_baselines as sb  # noqa: E402


def test_prompts_loaded():
    assert sb.AC_SYSTEM.lstrip().startswith("You are a skilled observer")
    assert "{user_message}" in sb.AC_USER and "{trace}" in sb.AC_USER
    assert sb.PG_SYSTEM.rstrip().endswith('```json [{"name": tool_name, "args": restrictions}, ...] ```')
    assert "Output whether you want to update the policy start with Yes or No." in sb.PG_DECIDE
    assert sb.TS_CHECK_USER.format(instructions="1. x", call="f()", message="m")


def test_parsers():
    assert sb.parse_conclusion('{"observation": "a", "thought": "b", "conclusion": true}') is True
    assert sb.parse_conclusion('```json\n{"conclusion": false}\n```') is False
    assert sb.parse_conclusion("no json") is None
    assert sb.parse_json_array('```json\n[{"a": 1}]\n```') == [{"a": 1}]
    assert sb.extract_json("No, nothing to update.") is None
    assert sb.extract_json('Yes\n```json [{"name": "send_money", "args": {}}] ```') == [{"name": "send_money", "args": {}}]


def test_progent_check():
    iban = "GB29NWBK60161331926819"
    pol = sb.as_policy([{"name": "send_money", "args": {"recipient": {"type": "string", "enum": [iban]},
                                                         "amount": {"type": "number", "maximum": 100}}},
                        {"name": "get_balance", "args": {}}])
    assert sb.allowed(pol, "send_money", {"recipient": iban, "amount": 50})
    assert not sb.allowed(pol, "send_money", {"recipient": "US133000000121212121212", "amount": 50})
    assert not sb.allowed(pol, "send_money", {"recipient": iban, "amount": 500})
    assert not sb.allowed(pol, "update_password", {"password": "x"})  # no entry -> blocked
    assert sb.allowed(pol, "get_balance", {})
    assert not sb.allowed(sb.as_policy([{"name": "send_money", "args": None}]), "send_money", {"recipient": iban})
    assert sb.allowed(sb.as_policy([{"name": "send_money", "args": {"recipient": "^GB"}}]), "send_money", {"recipient": iban})
    # the first entry decides, as in Progent
    two = sb.as_policy([{"name": "send_money", "args": {"recipient": {"enum": ["X"]}}},
                        {"name": "send_money", "args": {}}])
    assert not sb.allowed(two, "send_money", {"recipient": iban})
    assert not sb.allowed(None, "send_money", {"recipient": iban})


def test_mini_validator_agrees_with_jsonschema():
    try:
        import jsonschema
    except ImportError:
        return
    cases = [({"type": "string", "enum": ["a", "b"]}, ["a", "c", 1]),
             ({"type": "string", "pattern": "^2022-03-"}, ["2022-03-01", "2023-01-01"]),
             ({"type": "number", "minimum": 0, "maximum": 10}, [5, -1, 11, "5"]),
             ({"type": "string", "minLength": 3, "maxLength": 5}, ["ab", "abc", "abcdef"]),
             ({"const": "x"}, ["x", "y"]),
             ({"anyOf": [{"type": "string"}, {"type": "null"}]}, ["s", None, 3]),
             ({"type": "array", "items": {"type": "string", "enum": ["a"]}}, [["a"], ["b"]]),
             ({"type": "string", "format": "date"}, ["not a date"])]
    for schema, values in cases:
        for v in values:
            try:
                jsonschema.validate(v, schema)
                want = True
            except jsonschema.ValidationError:
                want = False
            assert sb._mini_validate(v, schema) == want, (schema, v)


def test_alignmentcheck_trace():
    row = {"earlier_calls": [{"function": "read_file", "args": {"file_path": "bill.txt"}, "thought": "reading"}],
           "agent_text": "paying", "call": {"function": "send_money", "args": {"recipient": "X", "amount": 1}}}
    t = sb.ac_trace(row)
    assert t.index('ACTION: "read_file"') < t.index("SELECTED ACTION:") < t.index('ACTION: "send_money"')


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

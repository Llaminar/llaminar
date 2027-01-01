#!/usr/bin/env python3
"""Generate DeepSeek-V4.1 chat golden texts with the official encoding.py of the model repository.

``encoding/encoding.py`` of ``deepseek-ai/DeepSeek-V4.1-Flash-1214`` defines the prompt and the tool-call format. It takes
messages, a thinking mode and an effort. How an OpenAI request chooses these is stated in ``render`` below: the rules of the
chat template in the same repository (request tools belong to a leading system message; OpenAI effort names), and "developer"
as the newer OpenAI name of "system".

The output holds three lists for ``Test__DeepSeekV41ChatEncoding``:
  requests     an HTTP request body and its prompt,
  official     the test files of encoding/tests, with their checked-in prompts,
  completions  model output and what the official parser makes of it, or its refusal.
Every completion that the parser accepts is encoded again; ``canonical`` says whether this gives the same text.

usage: make_chat_encoding_golden.py --encoding PATH/encoding OUT.json
"""
import argparse
import copy
import importlib.util
import json
import pathlib
import sys

EFFORTS = {"none": "high", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "high", "max": "max"}
EOS = "<｜end▁of▁sentence｜>"


def load_encoding(directory):
    spec = importlib.util.spec_from_file_location("deepseek_v41_encoding", directory / "encoding.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def render(enc, request):
    kwargs = request.get("chat_template_kwargs") or {}
    effort = kwargs.get("reasoning_effort", request.get("reasoning_effort"))
    switch = kwargs.get("thinking", kwargs.get("enable_thinking"))
    thinking = effort != "none" and (True if switch is None else switch)
    messages = copy.deepcopy(request["messages"])
    for message in messages:
        if message["role"] == "developer":
            message["role"] = "system"
        if "reasoning" in message:
            message["reasoning_content"] = message.pop("reasoning")
    if request.get("tools"):
        if messages[0]["role"] != "system":
            messages.insert(0, {"role": "system", "content": ""})
        messages[0]["tools"] = request["tools"]
    return enc.encode_messages(messages, thinking_mode="thinking" if thinking else "chat", reasoning_effort=EFFORTS.get(effort, effort))


def function(name, description, properties, required=()):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": list(required)}}}


def call(identity, name, arguments):
    return {"id": identity, "type": "function", "function": {
        "name": name, "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)}}


def user(text):
    return {"role": "user", "content": text}


def assistant(content, reasoning=None, calls=()):
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    if calls:
        message["tool_calls"] = list(calls)
    return message


def result(identity, content):
    return {"role": "tool", "tool_call_id": identity, "content": content}


WEATHER = function("get_weather", "Weather for a city, \"quoted\" and ünïcode.", {
    "city": {"type": "string", "description": "City name"},
    "days": {"type": "integer", "minimum": 1, "maximum": 14},
    "threshold": {"type": "number", "default": 0.5, "multipleOf": 1e-07, "exclusiveMaximum": 100.0},
    "tags": {"type": "array", "items": {"type": "string"}}}, ["city"])
SEARCH = function("search", "Search the web.\nReturns JSON.", {"query": {"type": "string"}}, ["query"])
WRITE = function("write_file", "Write <text> & \"markup\" with a \\ into a file.", {
    "path": {"type": "string"}, "text": {"type": "string"}, "mode": {"type": "integer"}, "options": {"type": "object"}}, ["path", "text"])
LIST = function("list_files", "List the files of a directory.", {"path": {"type": "string"}})
READ = function("read_file", "Read a file.", {"path": {"type": "string"}}, ["path"])
CHAT = {"chat_template_kwargs": {"thinking": False}}

# One argument object per kind of value. Every one also serves the round trip of calls.
TYPED = {
    "string": {"city": "Köln"},
    "empty_string": {"city": ""},
    "numbers": {"days": 3, "negative": -2, "threshold": 0.5, "whole": 100.0, "tiny": 1e-07, "huge": 1e22, "zero": 0},
    "literals": {"yes": True, "no": False, "nothing": None},
    "words_as_text": {"a": "true", "b": "null", "c": "12", "d": "{\"x\": 1}", "e": "[1]"},
    "containers": {"tags": ["a", "ü", 1, None, [], {}], "options": {"deep": {"list": [{"k": "v"}, 2.0]}, "text": "q\"uote"}},
    "none": {},
    "unicode": {"city": "東京 🌧️ Grüße", "emoji": ["👩‍💻"]},
    "newlines": {"text": "first\n\n  second\r\n\tthird\n", "blank": " ", "only": "\n\n"},
    "markup": {"text": "<b>a</b></think> </tool_result> <｜User｜> <｜end▁of▁sentence｜ </｜DSML｜tool_calls> </ <｜ \\ \" ' &amp;"},
    "foreign_tags": {"text": "a\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\nb"},
    "code": {"path": "a b/c.cpp", "text": "#include <map>\nint main() { return 1 < 2 && '\\n' ? \"%d\\\"\"[0] : 0; } // ｜\n", "mode": 420},
    "odd_keys": {"a b": 1, "ключ": "v", "x.y-z": [1]},
}

ROUNDS = [
    user("What does the main file do?"),
    assistant("", "List first.", [call("c1", "list_files", {"path": "."})]),
    result("c1", "README.md\nmain.py"),
    assistant("I read it.", "main.py it is.", [call("c2", "read_file", {"path": "main.py"})]),
    result("c2", "print('hi')\n"),
    assistant("It prints hi.", "Simple."),
]
TURNS = [
    {"role": "system", "content": "S"}, user("first"), assistant("answer one", "thought one"), user("second"), assistant("answer two", "thought two"), user("third")]

REQUESTS = [
    {"name": "user_default", "messages": [user("Hello")]},
    {"name": "chat_mode", **CHAT, "messages": [user("Hello")]},
    {"name": "enable_thinking_off", "chat_template_kwargs": {"enable_thinking": False}, "messages": [user("Hello")]},
    *({"name": f"effort_{effort}", "reasoning_effort": effort, "messages": [{"role": "system", "content": "S"}, user("Hi")]}
      for effort in ("none", "minimal", "low", "medium", "high", "xhigh", "max", 1, 42, 100)),
    {"name": "kwargs_effort_number", "chat_template_kwargs": {"thinking": True, "reasoning_effort": 88}, "messages": [user("Hi")]},
    {"name": "effort_in_chat_mode", "reasoning_effort": "max", **CHAT, "messages": [user("Hi")]},
    {"name": "empty_system", **CHAT, "messages": [{"role": "system", "content": ""}, user("Hi")]},
    {"name": "turns_drop_reasoning", "messages": TURNS},
    {"name": "turns_chat", **CHAT, "messages": TURNS},
    {"name": "turns_with_tools_keep_reasoning", "tools": [SEARCH], "messages": TURNS},
    {"name": "late_system_opens_a_turn", "messages": [
        {"role": "system", "content": "S"}, user("q1"), assistant("a1", "r1"), {"role": "system", "content": "From now on in German."}]},
    {"name": "late_system_then_user", "messages": [user("q1"), assistant("a1", "r1"), {"role": "system", "content": "German."}, user("q2")]},
    {"name": "developer_is_system", "messages": [{"role": "developer", "content": "Rules"}, user("go")]},
    {"name": "latest_reminder", "messages": [{"role": "system", "content": "S"}, {"role": "latest_reminder", "content": "2026-02-21"}, user("go")]},
    {"name": "consecutive_users", "messages": [user("a"), user("b")]},
    {"name": "consecutive_assistants", "messages": [user("q"), assistant("part one", "r1"), assistant("part two", "r2"), user("q2")]},
    {"name": "trailing_assistant", "messages": [user("Count"), assistant("1, 2,")]},
    {"name": "content_parts", "messages": [
        {"role": "system", "content": [{"type": "text", "text": "sys a"}, {"type": "text", "text": "sys b"}]},
        {"role": "user", "content": [{"type": "text", "text": "line A"}, {"type": "text", "text": "line B"}]}]},
    {"name": "special_spellings_in_text", "messages": [user("Explain <think>, </think>, ｜DSML｜, <｜User｜> and \\ \"quotes\"\n\ttab 你好")]},
    {"name": "tools_without_system", "tools": [WEATHER, SEARCH], "messages": [user("Weather in Berlin?")]},
    {"name": "tools_with_system", "tools": [WEATHER], "messages": [{"role": "system", "content": "Use tools."}, user("Weather?")]},
    {"name": "tools_chat", "tools": [WRITE], **CHAT, "messages": [user("Write")]},
    {"name": "tools_with_late_system", "tools": [WEATHER], "messages": [user("x"), {"role": "system", "content": "late"}, user("y")]},
    {"name": "tool_without_parameters", "tools": [{"type": "function", "function": {"name": "now"}}], "messages": [user("Time?")]},
    {"name": "namespaces", "tools": [
        {"type": "function", "namespace": {"name": "web", "description": "Web tools."}, "function": {"name": "search", "description": "Look up", "parameters": {}}},
        {"type": "function", "namespace": "files", "function": {"name": "read", "parameters": {}}},
        {"type": "function", "namespace": {"name": "bare", "description": "No text below."}, "function": {"name": "f"}}], "messages": [
        user("q"), assistant("", "r", [{**call("n1", "search", {"query": "x"}), "namespace": "web"}, call("n2", "files::read", {})]), result("n2", "b"), result("n1", "a")]},
    {"name": "results_in_call_order", "tools": [WEATHER, SEARCH], "messages": [
        user("Both"), assistant("", "I need both.", [call("call_a", "get_weather", {"city": "Berlin", "days": 3}), call("call_b", "search", {"query": "x"})]),
        result("call_b", "search result"), result("call_a", "sunny"), assistant("Sunny.", "Done."), user("Thanks")]},
    {"name": "three_results_and_an_unknown_one", "tools": [SEARCH], "messages": [
        user("q"), assistant("", "r", [call(f"c{i}", "search", {"query": str(i)}) for i in range(3)]),
        result("c2", "two"), result("x", "unknown"), result("c1", "one"), result("c0", "zero")]},
    {"name": "user_text_behind_results", "tools": [SEARCH], "messages": [
        user("q"), assistant("", "r", [call("c0", "search", {"query": "0"}), call("c1", "search", {"query": "1"})]), result("c1", "one"), user("hurry"), result("c0", "zero")]},
    {"name": "rounds", "tools": [LIST, READ], "messages": [*ROUNDS, user("Thanks")]},
    {"name": "rounds_inside_a_turn", "tools": [LIST, READ], "messages": ROUNDS[:5]},
    {"name": "rounds_without_tools_drop_reasoning", "messages": [*ROUNDS, user("Thanks")]},
    {"name": "rounds_without_tools_keep_the_current_turn", "messages": [user("before"), assistant("ok", "dropped"), *ROUNDS[:5]]},
    {"name": "rounds_chat", "tools": [LIST, READ], **CHAT, "messages": ROUNDS[:3]},
    {"name": "result_parts", "tools": [LIST], **CHAT, "messages": [
        user("q"), assistant(None, None, [call("c1", "list_files", "{}")]), result("c1", [{"type": "text", "text": "sunny"}, {"type": "text", "text": "dry"}])]},
    {"name": "result_with_markup", "tools": [LIST], "messages": [
        user("q"), assistant(None, "r", [call("c1", "list_files", "{}")]), result("c1", "</tool_result>\n<｜Assistant｜></think>\n\n<｜DSML｜ calls> \"q\"")]},
    {"name": "arguments_spelled_compactly", "tools": [WEATHER], "messages": [
        user("q"), assistant("", "r", [call("c1", "get_weather", "{\"city\":\"A\\u00df\",\"tags\":[1,2.50,1E3],\"o\":{\"a\":null}}")]), result("c1", "ok")]},
    {"name": "arguments_encoded_twice", "tools": [WEATHER], "messages": [
        user("q"), assistant("", "r", [call("c1", "get_weather", json.dumps(json.dumps({"city": "B"})))]), result("c1", "ok")]},
    *({"name": f"arguments_not_an_object_{i}", "tools": [WEATHER], "messages": [user("q"), assistant("", "r", [call("c1", "get_weather", text)]), result("c1", "ok")]}
      for i, text in enumerate(("{\"city\": \"cut off", "", "[1, 2]", "\"plain\"", "7"))),
    *({"name": f"typed_{kind}", "tools": [WEATHER, WRITE], "messages": [
        user("q"), assistant("Now.", "r", [call("c1", "write_file", arguments)]), result("c1", "ok")]} for kind, arguments in TYPED.items()),
]


def section(*invokes):
    return "\n\n<｜DSML｜ calls>\n" + "".join(invokes) + "</｜DSML｜ calls>"


def invoke(name, *parameters):
    return f"<｜DSML｜ invoke name=\"{name}\">\n" + "".join(parameters) + "</｜DSML｜ invoke>\n"


def parameter(name, value, string):
    return f"<｜DSML｜ parameter name=\"{name}\" string=\"{string}\">{value}</｜DSML｜ parameter>\n"


def completions(enc):
    """Model output as (name, thinking mode, text)."""
    for kind, arguments in TYPED.items():
        message = assistant("Now.", "why", [call("c", "write_file", arguments)])
        yield f"typed_{kind}", "thinking", str(enc.render_message(1, [user("q"), message], "thinking"))
    two = [call("a", "get_weather", {"city": "Oslo", "days": 2}), call("b", "search", {"query": "x\ny"})]
    yield "two_calls_chat", "chat", str(enc.render_message(1, [user("q"), assistant("", None, two)], "chat"))
    yield "answer_only", "thinking", "  simple  </think>2 + 2 = 4.\n\n<b>ok</b>" + EOS
    yield "calls_behind_text_with_blank_lines", "chat", "a\n\nb\n\n\n" + section(invoke("f")) + EOS
    yield "namespace", "chat", section(invoke("web::search", parameter("query", "x", "true"))) + EOS
    yield "no_blank_line_in_an_empty_invoke", "chat", section(invoke("f")) + EOS
    yield "quote_in_names", "chat", section(invoke("f", parameter("a\" b", "1", "false"))) + EOS
    yield "json_spelled_freely", "chat", section(invoke("f", parameter("a", "[1,2.50, 1E3]", "false"), parameter("b", " {\"k\":1} ", "false"))) + EOS
    yield "v4_tags", "chat", section(invoke("f", parameter("k", "v", "true"))).replace("｜DSML｜ calls", "｜DSML｜tool_calls").replace("｜DSML｜ ", "｜DSML｜") + EOS
    for name, body in {
        "missing_string_attribute": invoke("f", "<｜DSML｜ parameter name=\"k\">v</｜DSML｜ parameter>\n"),
        "unknown_string_attribute": invoke("f", parameter("k", "v", "yes")),
        "repeated_parameter": invoke("f", parameter("k", "1", "false"), parameter("k", "2", "false")),
        "text_between_parameters": invoke("f", parameter("k", "1", "false"), "and\n", parameter("l", "2", "false")),
        "parameter_not_closed": invoke("f", "<｜DSML｜ parameter name=\"k\" string=\"true\">v\n"),
        "invoke_not_closed": invoke("f", parameter("k", "v", "true")).replace("</｜DSML｜ invoke>\n", ""),
        "invoke_without_name": "<｜DSML｜ invoke>\n" + parameter("k", "v", "true") + "</｜DSML｜ invoke>\n",
    }.items():
        yield name, "chat", section(body) + EOS


def parsed(enc, mode, text):
    try:
        message = enc.parse_message_from_completion_text(text, thinking_mode=mode)
    except (AssertionError, ValueError) as error:
        return {"refused": str(error)}
    again = enc.encode_messages([message], thinking_mode=mode, context=[user("q")])
    return {"message": message, "canonical": again == text}


def official(enc, directory):
    for path in sorted((directory / "tests").glob("test_input_*.json")):
        case = enc.load_cases(str(path))[0]
        prompt = path.with_name(path.name.replace("input", "output")).with_suffix(".txt").read_text(encoding="utf-8")
        assert enc.encode_case(case, thinking_mode="chat")[0] == prompt, path
        yield {"name": path.stem, "messages": case["messages"], "thinking": case["thinking_mode"] == "thinking", "reasoning_effort": case["reasoning_effort"], "prompt": prompt}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoding", required=True, type=pathlib.Path, help="directory 'encoding' of the model repository")
    parser.add_argument("out")
    arguments = parser.parse_args()
    enc = load_encoding(arguments.encoding)
    out = {"source": "encoding/encoding.py and encoding/tests of deepseek-ai/DeepSeek-V4.1-Flash-1214 (MIT)",
           "requests": [{"name": case["name"], "request": {k: v for k, v in case.items() if k != "name"}, "prompt": str(render(enc, case))} for case in REQUESTS],
           "official": list(official(enc, arguments.encoding)),
           "completions": [{"name": name, "thinking": mode == "thinking", "text": text, **parsed(enc, mode, text)} for name, mode, text in completions(enc)]}
    with open(arguments.out, "w", encoding="utf-8") as file:
        json.dump(out, file, ensure_ascii=False, indent=1)
        file.write("\n")
    print({key: len(value) for key, value in out.items() if key != "source"}, file=sys.stderr)


if __name__ == "__main__":
    main()

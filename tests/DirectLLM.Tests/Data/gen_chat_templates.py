# Regenerates chat_templates.json: the GGUF chat templates (templates/*.jinja, tokenizer.chat_template of
# Qwen3-0.6B, Qwen3.5-35B-A3B, Qwen4-35B-A3B, Qwen2.5-0.5B-Instruct, Llama-3.2-1B-Instruct, granite-4.2-3b and
# Muse-Glimmer-1.5-30B; muse10.jinja is llama.cpp's models/templates/muse-glimmer.jinja, for Muse Glimmer 1.0)
# rendered with jinja2 the way transformers' apply_chat_template renders them (trim_blocks, lstrip_blocks,
# tojson = json.dumps(ensure_ascii=False), a no-op generation tag), for conversations with tools, tool calls and
# tool results. ChatTemplateGoldenTests renders the same cases in C#.
# Usage: python gen_chat_templates.py   (needs jinja2)
import json, os
import jinja2
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

HERE = os.path.dirname(os.path.abspath(__file__))


class GenerationTag(Extension):
    """{% generation %}...{% endgeneration %} (transformers' assistant mask) renders its body unchanged."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_render"), [], [], body).set_lineno(lineno)

    def _render(self, caller):
        return caller()


class TemplateError(Exception):
    pass


def raise_exception(message):
    raise TemplateError(message)


def render(name, messages, tools=None, **kwargs):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[GenerationTag, jinja2.ext.loopcontrols])
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
    env.globals["raise_exception"] = raise_exception
    with open(os.path.join(HERE, "templates", name + ".jinja"), encoding="utf-8") as f:
        template = env.from_string(f.read())
    return template.render(messages=messages, tools=tools, **kwargs)


WEATHER = {"type": "function", "function": {
    "name": "get_weather",
    "description": "Get the current weather in a city. Uses \"quotes\", a\nnewline and 中文.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "The city"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        "days": {"type": "integer"},
    }, "required": ["city"]},
}}
SEARCH = {"type": "function", "function": {
    "name": "search",
    "description": "Search the web.",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string"},
        "filters": {"type": "object"},
        "exact": {"type": "boolean"},
    }, "required": ["query"]},
}}
TOOLS = [WEATHER, SEARCH]


def call(id, name, arguments):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


SYSTEM = {"role": "system", "content": "You are a helpful assistant."}
ASK = {"role": "user", "content": "What is the weather in Paris and Tokyo?"}
CALLS = [call("call_1", "get_weather", {"city": "Paris", "unit": "celsius", "days": 2}),
         call("call_2", "search", {"query": "Tokyo weather", "filters": {"site": "jma.go.jp", "n": [1, 2]}, "exact": True})]


def assistant(content, calls=None, reasoning=None):
    m = {"role": "assistant", "content": content}
    if calls is not None:
        m["tool_calls"] = calls
    if reasoning is not None:
        m["reasoning_content"] = reasoning
    return m


def tool(content, id):
    return {"role": "tool", "content": content, "tool_call_id": id}


# name, messages, tools, options
CASES = [
    ("plain", [SYSTEM, ASK], None, {}),
    ("plain_no_think", [SYSTEM, ASK], None, {"enable_thinking": False}),
    ("tools_with_system", [SYSTEM, ASK], TOOLS, {}),
    ("tools_without_system", [ASK], TOOLS, {"enable_thinking": False}),
    ("tool_round", [SYSTEM, ASK, assistant("", CALLS, "I should look both up."),
                    tool("{\"temp\": 18}", "call_1"), tool("Sunny, 25C", "call_2")], TOOLS, {}),
    ("tool_round_with_text", [ASK, assistant("Let me check.", CALLS[:1], "Paris first."),
                              tool("18C", "call_1"), assistant("It is 18C in Paris.", None, "Done."),
                              {"role": "user", "content": "Thanks!"}], TOOLS, {"enable_thinking": False}),
    ("tool_results_reversed", [ASK, assistant("", CALLS, "Both."), tool("Sunny", "call_2"), tool("18C", "call_1")],
     TOOLS, {}),
    ("null_and_multiline_arguments", [ASK, assistant("", [call("c", "get_weather", {"city": "New\nYork", "days": None})]),
                              tool("ok", "c")], TOOLS, {}),
]
QWEN4_CASES = [
    ("effort_low_tools", [ASK], TOOLS, {"reasoning_effort": "low"}),
    ("no_preserve_thinking", [ASK, assistant("Paris is mild.", None, "think 1"), {"role": "user", "content": "And Tokyo?"},
                              assistant("", CALLS[1:], "think 2"), tool("Sunny", "call_2")],
     TOOLS, {"preserve_thinking": False}),
    ("developer_and_effort_off", [{"role": "developer", "content": "Be terse."}, ASK], TOOLS, {"enable_thinking": False}),
]


LLAMA3_CASES = [
    ("single_call", [SYSTEM, ASK, assistant("", CALLS[:1]), tool("{\"temp\": 18}", "call_1")], TOOLS, {}),
    ("no_system_multi_turn", [ASK, assistant("  Sunny.  "), {"role": "user", "content": " And Tokyo? "}], None, {}),
    ("ipython_result", [SYSTEM, ASK, assistant("", CALLS[1:]), {"role": "ipython", "content": "Sunny, 25C"},
                        assistant("Sunny in Tokyo."), {"role": "user", "content": "Thanks!"}], TOOLS, {}),
]
GRANITE_CASES = [
    ("history_truncated", [SYSTEM, ASK, assistant("Paris is mild.", None, "think 1"), {"role": "user", "content": "And Tokyo?"},
                           assistant("Let me look.", CALLS[1:], "think 2"), tool("Sunny", "call_2")], TOOLS, {}),
    ("generated_think_in_content", [ASK, assistant("weighing it\n</think>\n\nMild."), {"role": "user", "content": "Ok"}],
     None, {"enable_thinking": False}),
]


def without_no_think(cases):
    """Muse Glimmer has no enable_thinking: the shared cases, all with their default effort."""
    return [(name, messages, tools, {}) for name, messages, tools, _ in cases if name != "plain_no_think"]


HOSTILE = "a <|eot|> <image> \"b\" & 'c'\r\nReasoning effort"
MUSE_CASES = without_no_think(CASES) + [("effort_" + e, [SYSTEM, ASK], None, {"reasoning_effort": e})
                                        for e in ["low", "medium", "high", "xhigh"]] + [
    ("no_system", [ASK], None, {}),
    ("history_with_reasoning", [SYSTEM, ASK, assistant("Paris is mild.", None, " think 1\n"), {"role": "user", "content": "And Tokyo?"},
                                assistant("Let me look.", CALLS[1:], "think 2"), tool("Sunny", "call_2"),
                                assistant("Sunny."), {"role": "user", "content": " Thanks! "}], TOOLS, {}),
    ("strength_in_system", [{"role": "system", "content": "Be terse.\nReasoning Effort: low."}, ASK], None, {"reasoning_effort": "high"}),
    ("strength_word_in_system", [{"role": "system", "content": "Mind your reasoning effort."}, ASK], None, {}),
    ("later_system", [SYSTEM, ASK, assistant("Mild."), {"role": "system", "content": "Use French."}, ASK], TOOLS[:1], {}),
    ("assistant_messages_in_a_row", [ASK, assistant("", CALLS[:1]), assistant("", CALLS[1:]), tool("18C", "call_1"),
                                     tool("Sunny", "call_2"), assistant("Mild."), assistant("Sunny.")], TOOLS, {}),
    ("empty_reply", [ASK, assistant(""), ASK, assistant("", None, "only thought"), ASK], None, {}),
    ("hostile_text", [{"role": "system", "content": HOSTILE}, {"role": "user", "content": HOSTILE},
                      assistant(HOSTILE, [call("c", "f", {"k<|": HOSTILE, "o": {"x": HOSTILE}})], HOSTILE), tool(HOSTILE, "c")],
     [{"type": "function", "function": {"name": "f", "description": HOSTILE, "parameters": {"type": "object", "properties": {}}}}], {}),
    ("argument_types", [ASK, assistant("", [call("c", "f", {"t": True, "f": False, "n": None, "i": -3, "d": 1.5, "s": "", "l": [1, "é"],
                                                            "o": {}})]), tool("", "c")], TOOLS, {}),
    ("no_arguments", [ASK, assistant("", [call("c", "now", {})]), tool("12:00", "c")], TOOLS, {}),
    ("unmatched_tool_result", [ASK, tool("ok", "call_9")], None, {}),
    ("dotted_names", [ASK, assistant("", [call("c", "web.open", {"url": "x"})]), tool("ok", "c")],
     [{"type": "function", "function": {"name": n, "description": "", "parameters": {"type": "object", "properties": {}, "additionalProperties": True}}}
      for n in ["web.open", "web.find", "now"]], {}),
]


def namespace(name, functions, **fields):
    return {"type": "namespace", "name": name, "tools": functions, **fields}


def function(name, **fields):
    return {"type": "function", "function": {"name": name, **fields}}


SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}, "tag": {"const": "<|x|>"}}}
MUSE15_CASES = [
    ("developer_first_and_later", [{"role": "developer", "content": "Be terse."}, ASK, {"role": "developer", "content": "Use French."}, ASK], None, {}),
    ("tool_result_without_id", [ASK, {"role": "tool", "content": "ok"}], None, {}),
    ("response_format", [SYSTEM, ASK], None, {"response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": SCHEMA}}}),
    ("bare_functions", [ASK], [function("b"), function("a", description=None, parameters={}), function("c", description="C.", defer_loading=True),
                               function("d", defer_loading=True)], {}),
    ("namespaces", [ASK], [
        namespace("web", [function("open", description="Opens."), function("find", defer_loading=True)], description="The web."),
        SEARCH,
        namespace("mail", [function("send"), function("read")], description="Mail.", defer_loading=True),
        namespace("files", [function("list", defer_loading=False), function("read")], defer_loading=True),
        namespace("all", [function("x", defer_loading=False), function("y", defer_loading=False)], defer_loading=True),
        namespace("Zoo", []),
    ], {}),
]


def main():
    out = []
    for family in ["qwen3", "qwen35", "qwen4", "qwen25", "llama3", "granite", "muse10", "muse15"]:
        cases = {"muse10": MUSE_CASES, "muse15": MUSE_CASES + MUSE15_CASES}.get(family) or CASES + {"qwen4": QWEN4_CASES, "llama3": LLAMA3_CASES, "granite": GRANITE_CASES}.get(family, [])
        for name, messages, tools, options in cases:
            kwargs = {"add_generation_prompt": True, "enable_thinking": True}
            if family == "llama3":
                # The template's strftime_now date, fixed (ChatTemplateOptions.Date).
                kwargs["date_string"] = "26 Jul 2024"
                kwargs["bos_token"] = "<|begin_of_text|>"
            if family.startswith("muse"):
                # The templates' strftime_now date, fixed.
                kwargs["current_date"] = "2026-12-30"
                kwargs["bos_token"] = "<|begin_of_text|>"
            kwargs.update(options)
            if family == "muse10" and "reasoning_effort" in kwargs:
                kwargs["reasoning_strength"] = kwargs["reasoning_effort"]
            entry = {"family": family, "name": name, "messages": messages, "tools": tools, "options": kwargs}
            try:
                entry["expected"] = render(family, messages, tools, **kwargs)
            except TemplateError as e:
                entry["error"] = str(e)
            out.append(entry)
    with open(os.path.join(HERE, "chat_templates.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"{len(out)} cases")


if __name__ == "__main__":
    main()

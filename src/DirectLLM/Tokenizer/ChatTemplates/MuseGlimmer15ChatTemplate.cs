using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Runtime;

namespace DirectLLM.Tokenizer;

/// <summary>Muse Glimmer 1.5 (the GGUF's template). One system turn always comes first: the model's introduction, the
/// knowledge cutoff and today's date, the text of a leading system or developer message, the tools, the answer's JSON
/// schema, the reasoning strength as a number (unless the instructions state one) and the valid recipients. Text beside
/// calls is a message to <c>commentary</c>. Message data is defused as the template does it (<c>&lt;|</c> becomes
/// <c>&lt; |</c>). Tools may be functions or namespaces of functions, with <c>defer_loading</c>. Not rendered, because
/// <see cref="ChatMessage"/> does not carry them: user timestamps and an assistant message's explicit recipient. An
/// unknown role, which the template drops silently, throws.</summary>
internal sealed class MuseGlimmer15ChatTemplate : MuseGlimmerChatTemplate
{
    public static MuseGlimmer15ChatTemplate Instance { get; } = new();

    public override ChatTemplateKind Kind => ChatTemplateKind.MuseGlimmer15;
    public override ReasoningEffort DefaultEffort => ReasoningEffort.XHigh;

    public override bool LooksLike(string? ggufTemplate) =>
        LooksLikeMuse(ggufTemplate) && ggufTemplate!.Contains(EffortMap, StringComparison.Ordinal);

    private static int Strength(ReasoningEffort effort) => effort switch
    {
        ReasoningEffort.Low => 8, ReasoningEffort.Medium => 32, ReasoningEffort.High => 256, _ => 512,
    };

    protected override string Escape(string value) => value
        .Replace("<|", "< |", StringComparison.Ordinal)
        .Replace("<image>", "< image>", StringComparison.Ordinal)
        .Replace("<video>", "< video>", StringComparison.Ordinal);

    protected override string EscapeHeader(string value) => Escape(value).Replace('\r', ' ').Replace('\n', ' ');

    protected override string EscapeAttribute(string value) => EscapeHeader(value)
        .Replace("&", "&amp;", StringComparison.Ordinal)
        .Replace("\"", "&quot;", StringComparison.Ordinal)
        .Replace("'", "&#39;", StringComparison.Ordinal)
        .Replace("<", "&lt;", StringComparison.Ordinal)
        .Replace(">", "&gt;", StringComparison.Ordinal);

    protected override void Render(ChatTemplateWriter w, IReadOnlyList<ChatMessage> messages, ChatTemplateOptions o)
    {
        bool instructed = messages.Count > 0 && messages[0].Role is "system" or "developer";
        string instructions = instructed ? NormalizeStrength(Escape(messages[0].Content)) : "";

        w.Template("<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\n" +
            "Knowledge cutoff: 2026-02-28.\n\nCurrent date: " + Today(o) + ".\n\n");
        if (instructions.Length > 0)
        {
            w.Data(instructions);
            w.Template("\n\n");
        }
        if (o.Tools is { Count: > 0 } tools)
        {
            WriteTools(w, tools);
            w.Template("\n\n");
        }
        if (o.ResponseSchema is JsonObject schema)
        {
            w.Template("In your final response to the user's latest message the output must adhere to the following json schema: ");
            w.Data(Escape(PyJson.Dumps(schema)));
            w.Template("\n\n");
        }
        if (!instructions.Contains("reasoning strength:", StringComparison.OrdinalIgnoreCase))
        {
            w.Template($"Reasoning strength: {Strength(StatedEffort(o))}.\n\n");
        }
        WriteRecipients(w, o.Tools ?? []);
        w.Template("<|eot|>");

        for (int i = instructed ? 1 : 0; i < messages.Count; i++)
        {
            ChatMessage m = messages[i];
            switch (m.Role)
            {
                case "system" or "developer" or "user":
                    w.Template($"<|start|>{m.Role}<|message|>");
                    w.Data(Escape(m.Content));
                    w.Template("<|eot|>");
                    break;
                case "tool":
                    WriteToolOutput(w, messages, m);
                    break;
                case "assistant":
                    bool reasoned = !string.IsNullOrEmpty(m.ReasoningContent);
                    if (reasoned)
                    {
                        WriteMessage(w, "self", m.ReasoningContent!, "<|eom|>");
                    }
                    if (m.ToolCalls.Count > 0)
                    {
                        if (m.Content.Length > 0)
                        {
                            WriteMessage(w, "commentary", m.Content, "<|eom|>");
                        }
                        WriteCalls(w, m.ToolCalls, EndOf(messages, i));
                    }
                    else if (m.Content.Length > 0 || !reasoned)
                    {
                        WriteMessage(w, "user", m.Content, "<|eot|>");
                    }
                    break;
                default:
                    throw UnexpectedRole(m.Role);
            }
        }
        if (o.AddGenerationPrompt)
        {
            w.Template(GenerationPrompt(o));
        }
    }

    private static bool IsNamespace(JsonNode tool) => tool["type"] is JsonValue v && v.TryGetValue(out string? type) && type == "namespace";

    private static bool Is(JsonNode? value, JsonValueKind kind) => value?.GetValueKind() == kind;

    private static string Text(JsonObject o, string key) => o[key] is JsonValue v && v.TryGetValue(out string? s) ? s : "";

    private void WriteTools(ChatTemplateWriter w, IReadOnlyList<JsonNode> tools)
    {
        var metadata = new StringBuilder();
        var functions = new StringBuilder();
        bool loose = false;
        foreach (JsonNode tool in tools)
        {
            if (!IsNamespace(tool))
            {
                // Functions outside a namespace share one unnamed entry.
                metadata.Append(loose ? "" : "\n{\"name\": \"\", \"description\": \"\"}");
                loose = true;
                JsonObject f = Function(tool);
                AppendFunction(functions, NameOf(f), f, Is(f["defer_loading"], JsonValueKind.True));
                continue;
            }
            JsonObject ns = tool.AsObject();
            string name = NameOf(ns), description = Text(ns, "description");
            bool deferred = Is(ns["defer_loading"], JsonValueKind.True);
            if (deferred)
            {
                description += (description.Length > 0 ? " " : "") + "[deferred: use tool_search to discover functions]";
            }
            metadata.Append("\n{\"name\": ").Append(Escape(Quoted(name))).Append(", \"description\": ").Append(Escape(Quoted(description)))
                .Append(deferred ? ", \"has_deferred_functions\": true}" : "}");
            List<JsonObject> members = (ns["tools"] as JsonArray ?? []).Select(t => Function(t!)).ToList();
            // In a deferred namespace a function is deferred too, unless it says false and another does not.
            bool mixed = members.Any(f => !Is(f["defer_loading"], JsonValueKind.False));
            foreach (JsonObject f in members)
            {
                if (!deferred)
                {
                    AppendFunction(functions, name + "." + NameOf(f), f, Is(f["defer_loading"], JsonValueKind.True));
                }
                else if (mixed && Is(f["defer_loading"], JsonValueKind.False))
                {
                    AppendFunction(functions, name + "." + NameOf(f), f, deferred: false);
                }
            }
        }
        w.Template(ToolsIntro + "// Tool metadata");
        w.Data(metadata.ToString());
        w.Template("\n// Function schemas");
        w.Data(functions.ToString());
        w.Template(ToolsExamples);
    }

    /// <summary>A function's line: its schema, closed to other properties unless it says otherwise, or only its
    /// description when it is deferred.</summary>
    private void AppendFunction(StringBuilder text, string name, JsonObject function, bool deferred)
    {
        string description = Text(function, "description");
        text.Append("\n{\"name\": ").Append(Escape(Quoted(name))).Append(", \"description\": ");
        if (deferred)
        {
            text.Append(Escape(Quoted(description + " [deferred: use tool_search to load full schema]"))).Append(", \"defer_loading\": true}");
            return;
        }
        string parameters = function["parameters"] switch
        {
            null or JsonObject { Count: 0 } => "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}",
            JsonObject p when !p.ContainsKey("additionalProperties") => PyJson.Dumps(p)[..^1] + ", \"additionalProperties\": false}",
            JsonNode p => PyJson.Dumps(p),
        };
        text.Append(Escape(Quoted(description))).Append(", \"parameters\": ").Append(Escape(parameters)).Append('}');
    }

    private void WriteRecipients(ChatTemplateWriter w, IReadOnlyList<JsonNode> tools)
    {
        w.Template("Use the appropriate recipient for each message:\n\n" +
            "- \"self\": private reasoning and tool planning.\n" +
            "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
        if (tools.Count > 0)
        {
            w.Template("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
        }
        w.Template("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n" +
            "\n# Valid recipients: \"self\", \"commentary\", ");
        // Namespaces by name, and the functions outside one by the example of the first.
        IEnumerable<string> names = tools.Where(IsNamespace).Select(t => NameOf(t.AsObject()) + ".*");
        if (tools.FirstOrDefault(t => !IsNamespace(t)) is { } first)
        {
            names = names.Append("[func_name] (e.g., " + NameOf(Function(first)) + ")");
        }
        foreach (string name in names.Distinct().Order(StringComparer.Ordinal))
        {
            w.Data("\"" + EscapeHeader(name) + "\", ");
        }
        w.Template("\"user\".");
    }

    private const string ToolsExamples =
        "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n" +
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n" +
        "to=example_tool_name_1.example_function_name_1\n\n" +
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n" +
        "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n" +
        "</atem:invoke>\n</atem:function_calls>\n\n" +
        "to=example_tool_name_2.example_function_name_2\n\n" +
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n" +
        "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n" +
        "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n" +
        "</atem:invoke>\n</atem:function_calls>\n\n" +
        "Tool Use Constraints:\n" +
        "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
}

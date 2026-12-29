using System.Text.Json.Nodes;

namespace DirectLLM.Tokenizer;

/// <summary>Muse Glimmer 1.0 (llama.cpp's models/templates/muse-glimmer.jinja; the 1.0 GGUF's own template was not
/// compared). A conversation without a system message gets a default one with the date; every system message is followed
/// by the reasoning strength as a word (unless it states one), the tools and the valid recipients. The content of an
/// assistant message with calls is not rendered, as in the template. Developer messages, which the template drops
/// silently, render as system messages, and an unknown role throws.</summary>
internal sealed class MuseGlimmer10ChatTemplate : MuseGlimmerChatTemplate
{
    public static MuseGlimmer10ChatTemplate Instance { get; } = new();

    public override ChatTemplateKind Kind => ChatTemplateKind.MuseGlimmer10;
    protected override string DefaultEffort => "high";

    public override bool LooksLike(string? ggufTemplate) =>
        LooksLikeMuse(ggufTemplate) && !ggufTemplate!.Contains(EffortMap, StringComparison.Ordinal);

    protected override void Render(ChatTemplateWriter w, IReadOnlyList<ChatMessage> messages, ChatTemplateOptions o)
    {
        w.Template("<|begin_of_text|>");
        if (!messages.Any(m => m.Role is "system" or "developer"))
        {
            w.Template("<|start|>system<|message|>You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.\nCurrent date: " + Today(o) + ".");
            WriteSystemEnd(w, o, stateStrength: true);
        }
        for (int i = 0; i < messages.Count; i++)
        {
            ChatMessage m = messages[i];
            switch (m.Role)
            {
                case "system" or "developer":
                    string system = NormalizeStrength(m.Content);
                    w.Template("<|start|>system<|message|>");
                    w.Data(system);
                    WriteSystemEnd(w, o, !system.Contains("reasoning strength", StringComparison.OrdinalIgnoreCase));
                    break;
                case "user":
                    w.Template("<|start|>user<|message|>");
                    w.Data(m.Content);
                    w.Template("<|eot|>");
                    break;
                case "tool":
                    WriteToolOutput(w, messages, m);
                    break;
                case "assistant":
                    if (!string.IsNullOrEmpty(m.ReasoningContent))
                    {
                        WriteMessage(w, "self", m.ReasoningContent, "<|eom|>");
                    }
                    if (m.ToolCalls.Count > 0)
                    {
                        WriteCalls(w, m.ToolCalls, EndOf(messages, i));
                    }
                    else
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

    /// <summary>What follows the text of a system message: strength, tools, recipients.</summary>
    private void WriteSystemEnd(ChatTemplateWriter w, ChatTemplateOptions o, bool stateStrength)
    {
        if (stateStrength)
        {
            w.Template("\n\nReasoning strength: " + StatedEffort(o) + ".");
        }
        List<JsonObject> functions = (o.Tools ?? []).Select(Function).ToList();
        List<string> namespaces = functions.Select(f => NameOf(f).Split('.')[0]).Distinct().ToList();
        if (functions.Count > 0)
        {
            w.Template("\n\n" + ToolsIntro + "// Tool metadata\n");
            foreach (string ns in namespaces)
            {
                w.Data("{\"name\": " + Quoted(ns) + ", \"description\": \"\"}\n");
            }
            w.Template("// Function schemas");
            foreach (JsonObject f in functions)
            {
                // The template fails on a function without a description or parameters; here they are empty.
                string description = f.TryGetPropertyValue("description", out JsonNode? d) ? PyJson.Dumps(d) : "\"\"";
                string parameters = f.TryGetPropertyValue("parameters", out JsonNode? p) ? PyJson.Dumps(p) : "{}";
                w.Data("\n{\"name\": " + Quoted(NameOf(f)) + ", \"description\": " + description + ", \"parameters\": " + parameters + "}");
            }
            w.Template(ToolsExample);
        }
        w.Template("\n\n# Valid recipients: \"self\", ");
        foreach (string ns in namespaces)
        {
            w.Data("\"" + ns + ".*\", ");
        }
        w.Template("\"user\".<|eot|>");
    }

    private const string ToolsExample =
        "\n\nHere's an example of how to call a function in the tool set:\n" +
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name` rather than `example_tool_name.example_function_name`)\n\n" +
        "to=example_tool_name.example_function_name\n\n" +
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name.example_function_name\">\n" +
        "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n" +
        "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n" +
        "</atem:invoke>\n</atem:function_calls>";
}

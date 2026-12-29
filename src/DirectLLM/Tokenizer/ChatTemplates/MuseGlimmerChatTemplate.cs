using System.Net;
using System.Text.Json.Nodes;
using DirectLLM.Runtime;

namespace DirectLLM.Tokenizer;

/// <summary>What the Muse Glimmer templates share. A turn is one or more messages,
/// <c>&lt;|start|&gt;ROLE[ to=RECIPIENT]&lt;|message|&gt;body</c>, ended by <c>&lt;|eom|&gt;</c> when another of the same
/// turn follows and by <c>&lt;|eot|&gt;</c> at its end. The assistant addresses its reasoning to <c>self</c>, its answer to
/// <c>user</c> and each call to the tool, with the arguments in the <c>atem:</c> markup; the generation prompt is
/// <c>&lt;|start|&gt;assistant</c>, so the model writes the recipient itself.
///
/// The templates have no way to turn reasoning off. Off is the lowest strength and, without tools, a reply that starts
/// addressed to the user (<see cref="GenerationPrompt"/>).</summary>
internal abstract class MuseGlimmerChatTemplate : ChatTemplateBase
{
    protected const string AssistantOpen = "<|start|>assistant";

    private static readonly ChannelFraming s_framing = new()
    {
        MessageStart = "<|start|>",
        Role = "assistant",
        RecipientPrefix = " to=",
        BodyStart = "<|message|>",
        MessageEnds = ["<|eom|>", "<|eot|>"],
        TurnEnd = "<|eot|>",
        Recipients = new Dictionary<string, ReplyChannel>
        {
            ["self"] = ReplyChannel.Reasoning, ["user"] = ReplyChannel.Answer, ["commentary"] = ReplyChannel.Answer,
        },
    };

    /// <summary>The template of a Muse Glimmer GGUF: 1.5's source has a map of reasoning efforts.</summary>
    public static MuseGlimmerChatTemplate ForGguf(string? ggufTemplate) =>
        ggufTemplate?.Contains(EffortMap, StringComparison.Ordinal) == true ? MuseGlimmer15ChatTemplate.Instance : MuseGlimmer10ChatTemplate.Instance;

    protected const string EffortMap = "reasoning_effort_map";

    /// <summary>True for either version's source.</summary>
    protected static bool LooksLikeMuse(string? ggufTemplate) =>
        ggufTemplate?.Contains("<atem:function_calls>", StringComparison.Ordinal) == true && ggufTemplate.Contains("<|eom|>", StringComparison.Ordinal);

    public override ReplyFraming ReplyFraming => s_framing;
    public override ToolCallSyntax ToolCallSyntax => ToolCallSyntax.Atem;
    public override IReadOnlyList<string> ToolCallTags => [];
    public override IReadOnlyList<string> StopTags { get; } = ["<|eot|>"];
    public override bool SupportsReasoningEffort => true;

    /// <summary>A call after the reasoning is a message of its own.</summary>
    public override string AfterThink => AssistantOpen;

    /// <summary>The reasoning efforts, and off (see the class).</summary>
    public static IReadOnlyList<string> Efforts { get; } = ["xhigh", "high", "medium", "low", "off"];

    /// <summary>The template's effort when a request sets none.</summary>
    protected abstract string DefaultEffort { get; }

    protected override string? Level(string? effort) => effort;

    public override string SettleEffort(bool enableThinking, string? reasoningEffort)
    {
        if (reasoningEffort is not null && !Efforts.Contains(reasoningEffort))
        {
            throw new ArgumentException(
                $"Unexpected reasoning effort {reasoningEffort}. Supported efforts are xhigh, high, medium, low and off.", nameof(reasoningEffort));
        }
        if (enableThinking)
        {
            return reasoningEffort ?? DefaultEffort;
        }
        if (reasoningEffort is not null and not "off")
        {
            throw new ArgumentException(
                $"Conflicting thinking settings: enable_thinking=false with reasoning_effort={reasoningEffort}.", nameof(reasoningEffort));
        }
        return "off";
    }

    /// <summary>The effort the system turn states: off is written as low.</summary>
    protected string StatedEffort(ChatTemplateOptions o) =>
        SettleEffort(o.EnableThinking, o.ReasoningEffort) is var effort && effort == "off" ? "low" : effort;

    /// <summary>Opens the reply's first message. With reasoning off and no tools it also addresses it to the user; with
    /// tools the model must stay free to address one.</summary>
    public override string GenerationPrompt(ChatTemplateOptions o) =>
        SettleEffort(o.EnableThinking, o.ReasoningEffort) == "off" && o.Tools is not { Count: > 0 }
            ? AssistantOpen + " to=user<|message|>"
            : AssistantOpen;

    /// <summary>The rest of the header the generation prompt opened, up to the function's parameters. It always names the
    /// tool (<see cref="ReplyFraming.AddressesCalls"/>).</summary>
    public override List<ChatSegment> ForcedToolCall(string? name)
    {
        ArgumentNullException.ThrowIfNull(name);
        var w = new ChatTemplateWriter();
        w.Template(" to=");
        w.Data(EscapeHeader(name));
        w.Template("<|message|>" + AtemOpen);
        w.Data(EscapeAttribute(name));
        w.Template("\">\n");
        return w.Finish();
    }

    /// <summary>The markup of a call, which the reply parser reads.</summary>
    public const string CallsOpen = "<atem:function_calls>", CallsClose = "</atem:function_calls>", InvokeOpen = "<atem:invoke name=\"",
        InvokeClose = "</atem:invoke>", ParameterOpen = "<atem:parameter name=\"", ParameterClose = "</atem:parameter>";

    private const string AtemOpen = CallsOpen + "\n" + InvokeOpen;

    /// <summary>The name in an <c>atem:</c> attribute as the model wrote it (1.5 escapes it like XML).</summary>
    public static string UnescapeAttribute(string value) => WebUtility.HtmlDecode(value);

    /// <summary>Message data as the template writes it into a body.</summary>
    protected virtual string Escape(string value) => value;

    /// <summary>Message data as the template writes it into a header.</summary>
    protected virtual string EscapeHeader(string value) => value;

    /// <summary>Message data as the template writes it into an attribute.</summary>
    protected virtual string EscapeAttribute(string value) => value;

    /// <summary>An assistant message to <paramref name="recipient"/>.</summary>
    protected void WriteMessage(ChatTemplateWriter w, string recipient, string body, string end)
    {
        w.Template(AssistantOpen + " to=");
        w.Data(EscapeHeader(recipient));
        w.Template("<|message|>");
        w.Data(Escape(body));
        w.Template(end);
    }

    /// <summary>The calls of an assistant message, one message each; <paramref name="end"/> ends the last.</summary>
    protected void WriteCalls(ChatTemplateWriter w, IReadOnlyList<ToolCall> calls, string end)
    {
        for (int i = 0; i < calls.Count; i++)
        {
            w.Template(AssistantOpen + " to=");
            w.Data(EscapeHeader(calls[i].Name));
            w.Template("<|message|>" + AtemOpen);
            w.Data(EscapeAttribute(calls[i].Name));
            w.Template("\">\n");
            foreach ((string key, JsonNode? value) in Arguments(calls[i]))
            {
                w.Template(ParameterOpen);
                w.Data(EscapeAttribute(key));
                w.Template("\">");
                w.Data(Escape(value is JsonValue v && v.GetValueKind() == System.Text.Json.JsonValueKind.String ? v.GetValue<string>() : PyJson.Dumps(value)));
                w.Template(ParameterClose + "\n");
            }
            w.Template(InvokeClose + "\n" + CallsClose);
            w.Template(i == calls.Count - 1 ? end : "<|eom|>");
        }
    }

    /// <summary>A tool's result, named after the call it answers (the last with its id), else after the id.</summary>
    protected void WriteToolOutput(ChatTemplateWriter w, IReadOnlyList<ChatMessage> messages, ChatMessage result)
    {
        string name = result.ToolCallId ?? "";
        foreach (ToolCall call in messages.SelectMany(m => m.ToolCalls))
        {
            if (result.ToolCallId is not null && call.Id == result.ToolCallId)
            {
                name = call.Name;
            }
        }
        if (name.Length == 0)
        {
            throw new ArgumentException("tool message has no name and no matching tool_call_id", nameof(messages));
        }
        w.Template("<|start|>tool ");
        w.Data(EscapeHeader(name));
        w.Template("<|message|><tool_output name=\"");
        w.Data(EscapeAttribute(name));
        w.Template("\">\n");
        w.Data(Escape(result.Content));
        w.Template("\n</tool_output><|eot|>");
    }

    /// <summary>The end of the assistant message at <paramref name="i"/>: the turn goes on when the next message is the
    /// assistant's too.</summary>
    protected static string EndOf(IReadOnlyList<ChatMessage> messages, int i) =>
        i + 1 < messages.Count && messages[i + 1].Role == messages[i].Role ? "<|eom|>" : "<|eot|>";

    protected static ArgumentException UnexpectedRole(string role) =>
        new($"Unexpected message role {role}. Supported roles are system, developer, user, assistant and tool.", "messages");

    /// <summary>Writes "effort" as the "strength" the model knows, in the casings the templates replace.</summary>
    protected static string NormalizeStrength(string system) => system
        .Replace("Reasoning effort", "Reasoning strength", StringComparison.Ordinal)
        .Replace("Reasoning Effort", "Reasoning Strength", StringComparison.Ordinal)
        .Replace("reasoning effort", "reasoning strength", StringComparison.Ordinal)
        .Replace("REASONING EFFORT", "REASONING STRENGTH", StringComparison.Ordinal);

    protected static string Today(ChatTemplateOptions o) =>
        (o.Date ?? DateOnly.FromDateTime(DateTime.Now)).ToString("yyyy-MM-dd", System.Globalization.CultureInfo.InvariantCulture);

    protected static JsonObject Function(JsonNode tool) =>
        (tool["function"] ?? tool) as JsonObject ?? throw new ArgumentException($"Unexpected tool spec {tool.ToJsonString()}. Expected a function schema.", "tools");

    protected static string NameOf(JsonObject o) =>
        o["name"] is JsonValue v && v.TryGetValue(out string? name) ? name : throw new ArgumentException("A tool has no name.", "tools");

    protected static string Quoted(string s) => PyJson.Dumps(JsonValue.Create(s));

    /// <summary>The instructions both versions put before the tool definitions.</summary>
    protected const string ToolsIntro =
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n" +
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n" +
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n" +
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n" +
        "Here are the functions available in JSONSchema format:\n";
}

using System.Text.Json;
using System.Text.Json.Nodes;

namespace DirectLLM.Hosting.Chat;

/// <summary><see cref="Tokenizer.ToolCallSyntax.Json"/> (Qwen3): a call is emitted whole at its &lt;/tool_call&gt;.</summary>
internal sealed class JsonCallParser(ToolSchemas? schemas, bool parallel, Func<string>? newId) : TaggedCallParser(schemas, parallel, newId)
{
    private protected override bool ProcessCall(List<TextDelta> output, string all, bool final)
    {
        int close = all.IndexOf(CloseTag, StringComparison.Ordinal);
        if (close < 0)
        {
            if (final)
            {
                // Cut off: try what is there (the closing tag may be all that is missing).
                if (!TryAddCall(output, all))
                {
                    Malformed(output, all, "");
                }
                else
                {
                    Truncated = true;
                    EndTag("");
                }
                return !Done && Pending.Length > 0;
            }
            return false;
        }
        string body = all[..close];
        string rest = all[(close + CloseTag.Length)..];
        if (TryAddCall(output, body))
        {
            EndTag(rest);
        }
        else
        {
            Malformed(output, body + CloseTag, rest);
        }
        return true;
    }

    private bool TryAddCall(List<TextDelta> output, string body)
    {
        if (ParseObject(body) is not { } o || NameOf(o["name"]) is not { } name)
        {
            return false;
        }
        AddCall(output, name, ArgumentsText(o["arguments"] ?? o["parameters"]));
        return true;
    }

    /// <summary>The JSON object <paramref name="text"/> is, or null.</summary>
    internal static JsonObject? ParseObject(string text)
    {
        try
        {
            return JsonNode.Parse(text.Trim()) as JsonObject;
        }
        catch (JsonException)
        {
            return null;
        }
    }

    internal static string? NameOf(JsonNode? node) => node is JsonValue v && v.GetValueKind() == JsonValueKind.String ? v.GetValue<string>() : null;

    /// <summary>The arguments as JSON text, which a string already is.</summary>
    internal static string ArgumentsText(JsonNode? args) => args is null ? "{}" : NameOf(args) ?? args.ToJsonString(Compact);
}

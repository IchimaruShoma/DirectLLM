using System.Text.Json.Nodes;
using DirectLLM.Tokenizer;

namespace DirectLLM.Hosting.Chat;

/// <summary><see cref="ToolCallSyntax.BareJson"/> (Llama 3): a reply that starts with a JSON object (after whitespace and
/// <c>&lt;|python_tag|&gt;</c>) is held until the object closes and is a call if it has a name; a reply that starts with
/// anything else is answer text and streams right away.</summary>
internal sealed class BareJsonCallParser(ToolSchemas? schemas, bool parallel, Func<string>? newId) : ToolCallParser(schemas, parallel, newId)
{
    /// <summary>The rest of the reply is an answer.</summary>
    private bool _plain;

    private protected override void Process(List<TextDelta> output, bool final)
    {
        while (!Done)
        {
            string all = Pending.ToString();
            if (_plain)
            {
                EmitText(output, all);
                Pending.Clear();
                return;
            }
            string s = all.TrimStart();
            if (Calls.Count > 0 && s.StartsWith(';'))
            {
                // Calls may follow each other, separated by whitespace or a semicolon.
                s = s[1..].TrimStart();
            }
            bool tagged = s.StartsWith(Llama3ChatTemplate.PythonTag, StringComparison.Ordinal);
            if (tagged)
            {
                s = s[Llama3ChatTemplate.PythonTag.Length..].TrimStart();
            }
            else if (s.Length > 0 && !final && Llama3ChatTemplate.PythonTag.StartsWith(s, StringComparison.Ordinal))
            {
                return; // could still become the tag
            }
            if (s.Length == 0)
            {
                if (final)
                {
                    EmitText(output, tagged || Calls.Count > 0 ? "" : all);
                    Pending.Clear();
                }
                return;
            }
            if (s[0] != '{')
            {
                _plain = true;
                continue;
            }
            int end = JsonObjectEnd(s);
            if (end < 0)
            {
                if (!final)
                {
                    return;
                }
                if (Calls.Count > 0)
                {
                    // Another call cut off: its name and arguments are lost.
                    Truncated = true;
                    Pending.Clear();
                    return;
                }
                // Cut off before the object closed: the text is the answer.
                _plain = true;
                continue;
            }
            if (!TryAddCall(output, s[..end]))
            {
                _plain = true;
                continue;
            }
            Pending.Clear().Append(s, end, s.Length - end);
        }
    }

    private bool TryAddCall(List<TextDelta> output, string body)
    {
        if (JsonCallParser.ParseObject(body) is not { } o)
        {
            return false;
        }
        JsonNode? name = o["name"], args = o["arguments"] ?? o["parameters"];
        if (name is null)
        {
            // Small models also name the function under "function": a string, or an object with the call.
            JsonObject? f = o["function"] as JsonObject;
            name = f is null ? o["function"] : f["name"];
            args ??= f?["arguments"] ?? f?["parameters"];
        }
        if (JsonCallParser.NameOf(name) is not { } called)
        {
            return false;
        }
        AddCall(output, called, JsonCallParser.ArgumentsText(args));
        return true;
    }

    /// <summary>The length of the JSON object <paramref name="s"/> starts with (its closing brace included), or -1
    /// while it is open.</summary>
    private static int JsonObjectEnd(string s)
    {
        int depth = 0;
        bool inString = false, escaped = false;
        for (int i = 0; i < s.Length; i++)
        {
            char c = s[i];
            if (inString)
            {
                if (escaped)
                {
                    escaped = false;
                }
                else if (c == '\\')
                {
                    escaped = true;
                }
                else if (c == '"')
                {
                    inString = false;
                }
                continue;
            }
            if (c == '"')
            {
                inString = true;
            }
            else if (c is '{' or '[')
            {
                depth++;
            }
            else if (c is '}' or ']' && --depth == 0)
            {
                return i + 1;
            }
        }
        return -1;
    }
}
